"""Zonal statistics: tiled/dask results must match a whole-raster reference."""

import numpy as np
import pytest
import rasterio
from conftest import SIZE, ZONE_SLICES, write_raster
from rasterio import features

from kelp_hexagons.hexagons import read_hexagons, to_zones
from kelp_hexagons.zonal import observed, positive, zonal_stats


def reference_stats(raster_path, zones, value_fn=None, force_nodata=None):
    """Brute-force zonal stats over the whole raster in one pass."""
    with rasterio.open(raster_path) as src:
        geometries, _ = zones.for_crs(src.crs)
        zone_ids = features.rasterize(
            ((geom, i + 1) for i, geom in enumerate(geometries)),
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            dtype="int32",
            all_touched=False,
        )
        values = src.read(1).astype("float32")
        nodata = force_nodata if force_nodata is not None else src.nodata

    valid = (zone_ids > 0) & np.isfinite(values)
    if nodata is not None:
        valid &= values != np.float32(nodata)

    out = {}
    for index, name in enumerate(zones.ids, start=1):
        selected = values[valid & (zone_ids == index)]
        if selected.size == 0:
            continue
        weights = selected if value_fn is None else value_fn(selected)
        out[name] = (int(selected.size), float(np.asarray(weights, float).sum()))
    return out


def as_dict(frame):
    return {
        row["GRID_ID"]: (int(row["count"]), float(row["sum"]))
        for row in frame.to_dicts()
    }


@pytest.fixture
def zones(hex_path):
    return to_zones(read_hexagons(hex_path))


@pytest.mark.parametrize("value_fn", [None, positive, observed])
@pytest.mark.parametrize("block", [3, 7, 1024])
def test_matches_reference(tmp_path, base_percent, zones, value_fn, block):
    """Tiling and the dask reduction must not change the answer."""
    path = write_raster(
        tmp_path / "values.tif", base_percent, nodata=-128, dtype="int16"
    )
    result = as_dict(zonal_stats(path, zones, value_fn=value_fn, block=block, batch=2))
    assert result == reference_stats(path, zones, value_fn=value_fn)


def test_counts_and_sums_are_exact(tmp_path, base_percent, zones):
    """Hand-checked totals for the synthetic layout."""
    path = write_raster(
        tmp_path / "values.tif", base_percent, nodata=-128, dtype="int16"
    )
    kelp_pixels = as_dict(zonal_stats(path, zones, value_fn=positive, block=4))
    assert {name: count for name, (_, count) in kelp_pixels.items()} == {
        "A": 100.0,
        "B": 80.0,
        "C": 50.0,
        "D": 0.0,
    }
    totals = as_dict(zonal_stats(path, zones, block=4))
    assert totals["A"] == (100, 50.0 * 100)
    assert totals["B"] == (100, 10.0 * 80)


def test_nodata_pixels_are_excluded(tmp_path, base_percent, zones):
    """Nodata must drop out of both count and sum."""
    values = base_percent.copy()
    rows, cols = ZONE_SLICES["A"]
    values[rows.start : rows.start + 3, cols] = -128  # 30 of A's 100 pixels
    path = write_raster(tmp_path / "holes.tif", values, nodata=-128, dtype="int16")

    totals = as_dict(zonal_stats(path, zones, block=4))
    assert totals["A"] == (70, 50.0 * 70)


def test_zone_with_no_valid_pixel_is_omitted(tmp_path, zones):
    """ArcGIS emits no row for an all-nodata zone; the QA logic relies on that."""
    values = np.full((SIZE, SIZE), -128, dtype=np.int16)
    rows, cols = ZONE_SLICES["A"]
    values[rows, cols] = 5
    path = write_raster(tmp_path / "sparse.tif", values, nodata=-128, dtype="int16")

    result = as_dict(zonal_stats(path, zones, block=4))
    assert set(result) == {"A"}


def test_force_nodata_overrides_the_file(tmp_path, base_percent, zones):
    """Reading with an override reproduces the notebook's in-place nodata fix."""
    values = base_percent.copy()
    rows, cols = ZONE_SLICES["A"]
    values[rows.start, cols] = -128  # 10 pixels flagged, but not declared as nodata
    path = write_raster(tmp_path / "undeclared.tif", values, nodata=None, dtype="int16")

    without = as_dict(zonal_stats(path, zones, block=4))
    assert without["A"] == (100, 50.0 * 90 + -128.0 * 10)

    with_override = as_dict(zonal_stats(path, zones, force_nodata=-128, block=4))
    assert with_override["A"] == (90, 50.0 * 90)


def test_raster_not_overlapping_zones_is_empty(tmp_path, zones):
    """A raster somewhere else entirely yields no rows rather than raising."""
    from affine import Affine
    from conftest import RES

    far_away = Affine(RES, 0.0, 2_000_000.0, 0.0, -RES, 2_000_000.0)
    values = np.ones((10, 10), dtype=np.int16)
    path = write_raster(
        tmp_path / "elsewhere.tif",
        values,
        nodata=-128,
        dtype="int16",
        transform=far_away,
    )
    assert zonal_stats(path, zones, block=4).is_empty()
