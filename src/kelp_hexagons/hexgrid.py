"""Building tessellated hexagon layers over the kelp search area.

Produces layers in the shape of the ones already in ``data/``: flat-top regular
hexagons on a staggered grid in EPSG:3005, keyed by ``GRID_ID``, covering only
the parts of BC the kelp search area (``ksa_file``, ``data/ksa.fgb`` by default)
reaches.
"""

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely import STRtree

from kelp_hexagons.config import DEFAULT_HEX_DIR, DEFAULT_KSA_FILE, ZONE_FIELD
from kelp_hexagons.hexagons import write_hexagons

log = logging.getLogger(__name__)

#: Default kelp search area, whose extent the grid is built over. The CLI
#: resolves it from the config TOML instead; this is the fallback for callers
#: using the library directly.
DEFAULT_KSA = Path(DEFAULT_HEX_DIR) / DEFAULT_KSA_FILE

#: Hexagons built per batch before they are tested against the search area.
#: Bounds peak memory: BC's bounding box at a fraction of a km2 per hexagon runs
#: to millions of polygons, of which only a few percent survive the test.
BATCH_HEXAGONS = 250_000

#: Vertex offsets from a hexagon centre: x in multiples of the circumradius,
#: y in multiples of the half-height. The ring starts at the left vertex and
#: runs clockwise over the top, matching the layers already in ``data/``.
_RING_X = np.array([-1.0, -0.5, 0.5, 1.0, 0.5, -0.5, -1.0])
_RING_Y = np.array([0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0])


def circumradius(area_km2: float) -> float:
    """Centre-to-vertex distance of a regular hexagon of ``area_km2`` km²."""
    if area_km2 <= 0:
        raise ValueError(f"Hexagon area must be positive, got {area_km2}")
    return math.sqrt(2.0 * area_km2 * 1e6 / (3.0 * math.sqrt(3.0)))


def output_name(area_km2: float) -> str:
    """File name for a grid of this hexagon size, following the existing layers."""
    return f"BC_Hex_{area_km2:g}km2_PotentialKelpArea.fgb"


@dataclass(frozen=True)
class HexLayout:
    """Placement of a flat-top hexagon tessellation over a bounding box.

    Columns are spaced ``1.5 * radius`` apart and odd columns sit half a hexagon
    lower than even ones, the convention the existing layers use. The anchor is
    pushed half a radius left of and half a height above the box so the first
    column and row cover the box's own edges: the interlocking notches along
    those edges belong to hexagons whose centres lie outside it.
    """

    radius: float
    n_rows: int
    n_cols: int
    #: Centre of row 0 of column 0.
    origin_x: float
    origin_y: float

    @property
    def height(self) -> float:
        """Flat-to-flat height, which is also the row spacing."""
        return math.sqrt(3.0) * self.radius

    @property
    def col_spacing(self) -> float:
        return 1.5 * self.radius

    @classmethod
    def over(
        cls, bounds: tuple[float, float, float, float], area_km2: float
    ) -> HexLayout:
        """Lay a grid of ``area_km2`` hexagons over ``(minx, miny, maxx, maxy)``."""
        minx, miny, maxx, maxy = bounds
        if maxx <= minx or maxy <= miny:
            raise ValueError(f"Degenerate extent: {bounds}")
        radius = circumradius(area_km2)
        height = math.sqrt(3.0) * radius
        # One spare row and column: the anchor offset consumes part of the first
        # of each, and the stagger pushes odd columns half a hexagon further down.
        return cls(
            radius=radius,
            n_rows=math.ceil((maxy - miny) / height) + 2,
            n_cols=math.ceil((maxx - minx) / (1.5 * radius)) + 2,
            origin_x=minx - radius / 2.0,
            origin_y=maxy + height / 2.0,
        )

    def __len__(self) -> int:
        return self.n_rows * self.n_cols

    def batches(self, size: int = BATCH_HEXAGONS) -> Iterator[np.ndarray]:
        """Yield blocks of column indices holding at most ``size`` hexagons."""
        step = max(1, size // self.n_rows)
        for start in range(0, self.n_cols, step):
            yield np.arange(start, min(start + step, self.n_cols))

    def hexagons(self, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Polygons, row indices and column indices for whole columns of the grid."""
        rows = np.arange(self.n_rows)
        height = self.height
        centre_x = np.repeat(self.origin_x + cols * self.col_spacing, self.n_rows)
        centre_y = (
            self.origin_y
            - np.tile(rows, len(cols)) * height
            - np.repeat(cols % 2, self.n_rows) * (height / 2.0)
        )

        ring = np.stack(
            (
                centre_x[:, None] + _RING_X[None, :] * self.radius,
                centre_y[:, None] + _RING_Y[None, :] * (height / 2.0),
            ),
            axis=-1,
        )
        polygons = np.asarray(shapely.polygons(ring), dtype=object)
        return polygons, np.tile(rows, len(cols)), np.repeat(cols, self.n_rows)


def _read_search_area(path: Path) -> tuple[gpd.GeoDataFrame, np.ndarray, STRtree]:
    """Load the search area, repair it, and index it for intersection tests.

    The repair is not cosmetic: a self-intersecting ring can make GEOS reject the
    predicate outright, which would take the whole run down.
    """
    frame = gpd.read_file(path, engine="pyogrio")
    if frame.crs is None:
        raise ValueError(f"{path} has no CRS; cannot place a grid over it.")

    geometries = np.asarray(frame.geometry.values, dtype=object)
    broken = ~shapely.is_valid(geometries)
    if broken.any():
        log.info("Repairing %d invalid geometries in %s", broken.sum(), path.name)
        geometries[broken] = shapely.make_valid(geometries[broken])

    shapely.prepare(geometries)
    log.info(
        "Loaded search area: %d features from %s (%s)", len(frame), path.name, frame.crs
    )
    return frame, geometries, STRtree(geometries)


def _intersecting(
    polygons: np.ndarray, geometries: np.ndarray, tree: STRtree
) -> np.ndarray:
    """Indices of ``polygons`` that touch any of the search area's geometries.

    The tree supplies bounding-box candidates only; the exact test is run here,
    grouped by search-area feature, so each feature's *prepared* geometry is the
    left operand. That detail is the whole performance story. The search area
    holds features of over two million vertices, and GEOS only consults the
    prepared index when the prepared geometry comes first - passing it second
    rescans every vertex on every test. Same answers, ~200x apart: the full BC
    grid takes minutes this way and well over a day the other.
    """
    hexagons, features = tree.query(polygons)
    if len(hexagons) == 0:
        return np.empty(0, dtype=np.intp)

    order = np.argsort(features, kind="stable")
    hexagons, features = hexagons[order], features[order]
    starts = np.flatnonzero(np.r_[True, features[1:] != features[:-1]])

    hits = [
        candidates[
            shapely.intersects(geometries[features[start]], polygons[candidates])
        ]
        for start, stop in zip(starts, np.r_[starts[1:], len(features)], strict=True)
        if len(candidates := hexagons[start:stop])
    ]
    return np.unique(np.concatenate(hits)) if hits else np.empty(0, dtype=np.intp)


def build_grid(area_km2: float, ksa_path: Path = DEFAULT_KSA) -> gpd.GeoDataFrame:
    """Tessellate the search area's extent, keeping the hexagons that touch it."""
    ksa_path = Path(ksa_path)
    if not ksa_path.exists():
        raise FileNotFoundError(f"Kelp search area not found: {ksa_path}")

    search_area, geometries, tree = _read_search_area(ksa_path)
    minx, miny, maxx, maxy = (float(value) for value in search_area.total_bounds)
    layout = HexLayout.over((minx, miny, maxx, maxy), area_km2)
    log.info(
        "Tessellating %d x %d hexagons of %g km2 (%.1f m across) over the extent",
        layout.n_rows,
        layout.n_cols,
        area_km2,
        2 * layout.radius,
    )

    kept: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    tested = 0
    for cols in layout.batches():
        polygons, rows, columns = layout.hexagons(cols)
        tested += len(polygons)
        hits = _intersecting(polygons, geometries, tree)
        if len(hits):
            kept.append((polygons[hits], rows[hits], columns[hits]))
        log.info(
            "Tested %d/%d hexagons, kept %d so far", tested, len(layout), _total(kept)
        )

    if not kept:
        raise ValueError(
            f"No {area_km2:g} km2 hexagon intersects {ksa_path}; is it empty?"
        )

    polygons = np.concatenate([part[0] for part in kept])
    rows = np.concatenate([part[1] for part in kept])
    columns = np.concatenate([part[2] for part in kept])
    log.info(
        "Kept %d of %d hexagons intersecting the search area",
        len(polygons),
        len(layout),
    )

    # Regular hexagons come out valid, but the layer is an input to zonal
    # statistics, so guarantee it rather than assume it.
    broken = ~shapely.is_valid(polygons)
    if broken.any():
        log.info("Repairing %d invalid hexagons", broken.sum())
        polygons[broken] = shapely.make_valid(polygons[broken])

    order = np.lexsort((columns, rows))
    polygons, rows, columns = polygons[order], rows[order], columns[order]
    left, bottom, right, top = shapely.bounds(polygons).T

    return gpd.GeoDataFrame(
        {
            "id": np.arange(1, len(polygons) + 1),
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "row_index": rows,
            "col_index": columns,
            ZONE_FIELD: [
                f"{row}_{col}" for row, col in zip(rows, columns, strict=True)
            ],
        },
        geometry=polygons,
        crs=search_area.crs,
    )


def _total(kept: list[tuple[np.ndarray, ...]]) -> int:
    return sum(len(part[0]) for part in kept)


def make_grid(
    area_km2: float,
    *,
    ksa_path: Path = DEFAULT_KSA,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, gpd.GeoDataFrame]:
    """Build a hexagon layer and write it beside the search area it was cut to."""
    ksa_path = Path(ksa_path)
    path = Path(output_path or ksa_path.parent / output_name(area_km2))
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")

    frame = build_grid(area_km2, ksa_path)
    write_hexagons(frame, path)
    return path, frame
