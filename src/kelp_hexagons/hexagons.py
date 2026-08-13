"""Reading, indexing and writing the Kelp Explorer hexagon layers."""

import logging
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
        frame.to_file(path, driver=driver, engine="pyogrio")
    log.info("Wrote %d hexagons to %s", len(frame), path)
    return path
