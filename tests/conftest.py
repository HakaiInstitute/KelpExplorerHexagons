"""Synthetic fixtures: a small hexagon layer and matching kelp rasters.

The zones are squares rather than hexagons - nothing in the pipeline depends on
their shape, and squares make expected pixel counts obvious.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box

CRS_BC = CRS.from_epsg(3005)
RES = 30.0
ORIGIN_X, ORIGIN_Y = 1_000_000.0, 500_000.0
SIZE = 20  # raster is SIZE x SIZE pixels
HALF = SIZE // 2  # each zone is HALF x HALF pixels

TRANSFORM = Affine(RES, 0.0, ORIGIN_X, 0.0, -RES, ORIGIN_Y)

#: Zone name -> (row slice, col slice) of the pixels it covers.
ZONE_SLICES = {
    "A": (slice(0, HALF), slice(0, HALF)),
    "B": (slice(0, HALF), slice(HALF, SIZE)),
    "C": (slice(HALF, SIZE), slice(0, HALF)),
    "D": (slice(HALF, SIZE), slice(HALF, SIZE)),
}


def zone_bounds(rows: slice, cols: slice) -> tuple[float, float, float, float]:
    """Map a pixel block to its map-coordinate bounding box."""
    left = ORIGIN_X + cols.start * RES
    right = ORIGIN_X + cols.stop * RES
    top = ORIGIN_Y - rows.start * RES
    bottom = ORIGIN_Y - rows.stop * RES
    return left, bottom, right, top


@pytest.fixture
def hex_path(tmp_path: Path) -> Path:
    """A four-zone layer written as EPSG:3005 GeoJSON, like the real inputs."""
    frame = gpd.GeoDataFrame(
        {
            "OBJECTID": list(range(1, len(ZONE_SLICES) + 1)),
            "GRID_ID": list(ZONE_SLICES),
            "geometry": [
                box(*zone_bounds(rows, cols)) for rows, cols in ZONE_SLICES.values()
            ],
        },
        crs=CRS_BC.to_string(),
    )
    path = tmp_path / "hexagons.json"
    frame.to_file(path, driver="GeoJSON", engine="pyogrio")
    return path


@pytest.fixture
def base_percent() -> np.ndarray:
    """Percent kelp cover per pixel, giving each zone a distinct maxKelpCount.

    A: 100 kelp pixels at 50%   -> eligible
    B:  80 kelp pixels at 10%   -> eligible
    C:  50 kelp pixels at 20%   -> below the 75 pixel cutoff
    D:   0 kelp pixels          -> below the cutoff
    """
    values = np.zeros((SIZE, SIZE), dtype=np.float32)
    rows, cols = ZONE_SLICES["A"]
    values[rows, cols] = 50.0
    rows, cols = ZONE_SLICES["B"]
    values[rows.start : rows.start + 8, cols] = 10.0
    rows, cols = ZONE_SLICES["C"]
    values[rows.start : rows.start + 5, cols] = 20.0
    return values


@pytest.fixture
def base_detections() -> np.ndarray:
    """Planet detection counts, giving each zone the same maxKelpCount as above.

    A: 100 pixels detected 5 times            -> eligible
    B:  80 pixels detected 3 times            -> eligible (exactly at the bar)
        20 pixels detected 2 times            -> below the bar, must not count
    C:  50 pixels detected 4 times            -> below the 75 pixel cutoff
    D:   0 pixels detected                    -> below the cutoff
    """
    values = np.zeros((SIZE, SIZE), dtype=np.int16)
    rows, cols = ZONE_SLICES["A"]
    values[rows, cols] = 5
    rows, cols = ZONE_SLICES["B"]
    values[rows.start : rows.start + 8, cols] = 3
    values[rows.start + 8 : rows.stop, cols] = 2
    rows, cols = ZONE_SLICES["C"]
    values[rows.start : rows.start + 5, cols] = 4
    return values


def write_raster(
    path: Path,
    values: np.ndarray,
    *,
    nodata: float | None,
    dtype: str,
    transform: Affine = TRANSFORM,
    crs: CRS = CRS_BC,
    band_names: tuple[str, ...] = (),
) -> Path:
    """Write a single-band GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(values.astype(dtype), 1)
        if band_names:
            dst.set_band_description(1, band_names[0])
    return path
