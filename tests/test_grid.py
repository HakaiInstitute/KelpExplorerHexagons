"""The shared analysis grid: union extent, snapping and mismatch detection."""

import numpy as np
import pytest
import rasterio
from affine import Affine
from conftest import ORIGIN_X, ORIGIN_Y, RES, write_raster
from rasterio.crs import CRS

from kelp_hexagons.composite import mean_composite
from kelp_hexagons.grid import Grid


def make(path, *, origin, shape=(10, 10), res=RES, epsg=3005, value=1):
    transform = Affine(res, 0.0, origin[0], 0.0, -res, origin[1])
    return write_raster(
        path,
        np.full(shape, value, dtype=np.int16),
        nodata=-128,
        dtype="int16",
        transform=transform,
        crs=CRS.from_epsg(epsg),
    )


def test_union_covers_all_inputs(tmp_path):
    """Non-overlapping tiles must produce a grid spanning both."""
    left = make(tmp_path / "left.tif", origin=(ORIGIN_X, ORIGIN_Y))
    right = make(tmp_path / "right.tif", origin=(ORIGIN_X + 10 * RES, ORIGIN_Y))

    grid = Grid.union([left, right])
    assert (grid.width, grid.height) == (20, 10)
    assert grid.bounds.left == ORIGIN_X
    assert grid.bounds.right == ORIGIN_X + 20 * RES


def test_union_snaps_outward_to_the_reference_grid(tmp_path):
    """A tile offset by half a pixel must not shrink the covered area."""
    first = make(tmp_path / "first.tif", origin=(ORIGIN_X, ORIGIN_Y))
    offset = make(
        tmp_path / "offset.tif", origin=(ORIGIN_X - 5 * RES - 15.0, ORIGIN_Y + 15.0)
    )

    grid = Grid.union([first, offset])
    assert grid.bounds.left <= ORIGIN_X - 5 * RES - 15.0
    assert grid.bounds.top >= ORIGIN_Y + 15.0
    # Still aligned to the first raster's pixel edges.
    assert (ORIGIN_X - grid.bounds.left) % RES == pytest.approx(0.0)


def test_single_raster_grid_is_unchanged(tmp_path):
    path = make(tmp_path / "only.tif", origin=(ORIGIN_X, ORIGIN_Y))
    grid = Grid.union([path])
    with rasterio.open(path) as src:
        assert grid.transform == src.transform
        assert (grid.width, grid.height) == (src.width, src.height)


def test_crs_mismatch_is_rejected(tmp_path):
    first = make(tmp_path / "bc.tif", origin=(ORIGIN_X, ORIGIN_Y))
    other = make(tmp_path / "utm.tif", origin=(500_000, 5_500_000), epsg=32609)
    with pytest.raises(ValueError, match="CRS mismatch"):
        Grid.union([first, other])


def test_resolution_mismatch_is_rejected(tmp_path):
    first = make(tmp_path / "30m.tif", origin=(ORIGIN_X, ORIGIN_Y))
    other = make(tmp_path / "10m.tif", origin=(ORIGIN_X, ORIGIN_Y), res=10.0)
    with pytest.raises(ValueError, match="Pixel size mismatch"):
        Grid.union([first, other])


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty raster list"):
        Grid.union([])


def test_mean_ignores_nodata_and_spans_the_union(tmp_path):
    """The composite averages only observed values, over the full union."""
    left = make(tmp_path / "a.tif", origin=(ORIGIN_X, ORIGIN_Y), value=10)
    # Overlaps the left tile's right half, with a different value.
    right = make(tmp_path / "b.tif", origin=(ORIGIN_X + 5 * RES, ORIGIN_Y), value=20)

    grid = Grid.union([left, right])
    out = mean_composite([left, right], grid, tmp_path / "mean.tif")

    with rasterio.open(out) as src:
        values = src.read(1)
    assert values.shape == (10, 15)
    assert (values[:, :5] == 10).all()  # left only
    assert (values[:, 5:10] == 15).all()  # mean of both
    assert (values[:, 10:] == 20).all()  # right only


def test_mean_scales_fractions_then_truncates(tmp_path):
    """Fractional inputs are scaled to percent and truncated, as arcpy.sa.Int does."""
    transform = Affine(RES, 0.0, ORIGIN_X, 0.0, -RES, ORIGIN_Y)
    path = write_raster(
        tmp_path / "frac.tif",
        np.array([[0.5, 0.129, 0.999, -9999.0]], dtype=np.float32),
        nodata=-9999.0,
        dtype="float32",
        transform=transform,
    )
    grid = Grid.union([path])
    out = mean_composite([path], grid, tmp_path / "scaled.tif", scale=100.0)

    with rasterio.open(out) as src:
        values = src.read(1)
        assert src.nodata == -32768
    assert values[0, 0] == 50
    assert values[0, 1] == 12  # 12.9 truncated, not rounded
    assert values[0, 2] == 99
    assert values[0, 3] == -32768  # nodata survives
