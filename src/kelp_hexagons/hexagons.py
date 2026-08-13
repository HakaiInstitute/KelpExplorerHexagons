"""Reading, indexing and writing the Kelp Explorer hexagon layers."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from shapely import STRtree

from kelp_hexagons.config import ZONE_FIELD

log = logging.getLogger(__name__)

#: Projected CRS to measure hexagon areas in when a layer is stored in degrees.
#: BC Albers, which every layer this pipeline ships with already uses.
AREA_CRS = "EPSG:3005"

#: Vector formats we can write, keyed by file suffix.
_DRIVERS = {
    ".gpkg": "GPKG",
    ".geojson": "GeoJSON",
    ".json": "GeoJSON",
    ".fgb": "FlatGeobuf",
    ".shp": "ESRI Shapefile",
}

#: A shapefile's DBF header allows field names of at most this many characters.
DBF_FIELD_LIMIT = 10

#: A field name ending in a four-digit year, which is the part worth keeping.
_TRAILING_YEAR = re.compile(r"(?P<stem>.*?)_?(?P<year>\d{4})$")


@dataclass
class Zones:
    """Hexagon geometries indexed for repeated zonal statistics.

    Geometries are reprojected (and re-indexed) lazily per raster CRS and cached,
    since a run touches the same zones for dozens of rasters.
    """

    ids: list[str]
    geometry: gpd.GeoSeries
    id_field: str = ZONE_FIELD
    _cache: dict[str, tuple[np.ndarray, STRtree]] = field(
        default_factory=dict, repr=False
    )

    def __len__(self) -> int:
        return len(self.ids)

    def for_crs(self, crs) -> tuple[np.ndarray, STRtree]:
        """Geometry array and spatial index in the requested CRS."""
        key = crs.to_wkt() if crs is not None else "none"
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        geometry = self.geometry
        if (
            crs is not None
            and self.geometry.crs is not None
            and not self.geometry.crs.equals(crs)
        ):
            log.info("Reprojecting hexagons from %s to %s", self.geometry.crs, crs)
            geometry = self.geometry.to_crs(crs)

        geometries = np.asarray(geometry.values, dtype=object)
        entry = (geometries, STRtree(geometries))
        self._cache[key] = entry
        return entry


def read_hexagons(path: Path, id_field: str = ZONE_FIELD) -> gpd.GeoDataFrame:
    """Load a hexagon layer and validate that it can be used as zones."""
    path = Path(path)
    frame = gpd.read_file(path, engine="pyogrio")
    if id_field not in frame.columns:
        raise KeyError(f"{path} has no {id_field!r} field; found {list(frame.columns)}")
    if frame.crs is None:
        raise ValueError(f"{path} has no CRS; cannot align it with the rasters.")
    if frame[id_field].duplicated().any():
        duplicates = frame.loc[frame[id_field].duplicated(), id_field].unique()[:5]
        raise ValueError(
            f"{path} has duplicate {id_field} values (e.g. {list(duplicates)}); "
            f"zone identifiers must be unique."
        )
    log.info("Loaded %d hexagons from %s (%s)", len(frame), path.name, frame.crs)
    return frame


def hex_area_km2(frame: gpd.GeoDataFrame) -> float:
    """Typical hexagon area in km², measured from the geometries themselves.

    The median, not the mean: a layer cut to the search area keeps whole
    hexagons, but a hand-clipped one may carry slivers along its edge, and the
    median ignores them.
    """
    geometry = frame.geometry
    if geometry.crs is not None and geometry.crs.is_geographic:
        # Areas in degrees are meaningless; measure in the project's own CRS.
        geometry = geometry.to_crs(AREA_CRS)
    return float(geometry.area.median()) / 1e6


def to_zones(frame: gpd.GeoDataFrame, id_field: str = ZONE_FIELD) -> Zones:
    """Build a :class:`Zones` index from a hexagon layer."""
    return Zones(
        ids=[str(value) for value in frame[id_field]],
        geometry=frame.geometry,
        id_field=id_field,
    )


def attach(
    frame: gpd.GeoDataFrame, table: pl.DataFrame, id_field: str = ZONE_FIELD
) -> gpd.GeoDataFrame:
    """Left-join a polars table onto a hexagon layer on ``id_field``."""
    # Built column-by-column rather than via to_pandas(), which needs pyarrow.
    attributes = pd.DataFrame({name: table[name].to_list() for name in table.columns})
    joined = frame.merge(attributes, on=id_field, how="left")
    return gpd.GeoDataFrame(joined, geometry=frame.geometry.name, crs=frame.crs)


def _shorten_field(name: str, taken: set[str]) -> str:
    """Fit one field name into :data:`DBF_FIELD_LIMIT` characters.

    GDAL's own laundering truncates from the right, which is exactly wrong for
    this layer: the annual columns differ only in their last four characters, so
    ``nKelp_Sum_2016``..``nKelp_Sum_2024`` all collapse onto ``nKelp_Sum_`` and
    come back as ``nKelp_Su_1``..``nKelp_Su_8`` - the years gone, and the year
    each column *is* recoverable only from the column order. So a trailing year
    is kept and the stem gives way instead.
    """
    if len(name) <= DBF_FIELD_LIMIT:
        return name

    year = _TRAILING_YEAR.fullmatch(name)
    if year:
        stem = year["stem"][: DBF_FIELD_LIMIT - len(year["year"]) - 1]
        candidate = f"{stem}_{year['year']}"
    else:
        candidate = name[:DBF_FIELD_LIMIT]

    # Two distinct fields can still land on the same name; number them apart.
    short, suffix = candidate, 1
    while short in taken:
        tail = f"_{suffix}"
        short = candidate[: DBF_FIELD_LIMIT - len(tail)] + tail
        suffix += 1
    return short


def shapefile_fields(columns: list[str]) -> dict[str, str]:
    """Map the columns that a shapefile cannot hold onto names that it can."""
    taken = {name for name in columns if len(name) <= DBF_FIELD_LIMIT}
    renamed = {}
    for name in columns:
        if len(name) <= DBF_FIELD_LIMIT:
            continue
        short = _shorten_field(name, taken)
        taken.add(short)
        renamed[name] = short
    return renamed


def write_hexagons(frame: gpd.GeoDataFrame, path: Path) -> Path:
    """Write a hexagon layer, choosing the driver from the file suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path)
    else:
        driver = _DRIVERS.get(path.suffix.lower())
        if driver is None:
            raise ValueError(
                f"Unsupported output format {path.suffix!r}. "
                f"Use one of: {sorted(_DRIVERS) + ['.parquet']}"
            )
        if driver == "ESRI Shapefile":
            renamed = shapefile_fields(list(frame.columns))
            if renamed:
                log.warning(
                    "%s: shapefile field names are capped at %d characters, so "
                    "%s. The other output formats keep the full names.",
                    path.name,
                    DBF_FIELD_LIMIT,
                    ", ".join(f"{old} -> {new}" for old, new in renamed.items()),
                )
                frame = frame.rename(columns=renamed)
        frame.to_file(path, driver=driver, engine="pyogrio")
    log.info("Wrote %d hexagons to %s", len(frame), path)
    return path
