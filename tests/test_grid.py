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


def make_south_up(path, *, origin, shape=(10, 10), res=RES, value=1):
    """A raster whose rows run north: positive ``e``, origin at its south edge.

    The S2 SKeMa v5 products are written this way. ``values`` is given north-up
    and flipped on the way in, so the same map coordinates hold the same data
    as :func:`make` would have put there.
    """
    transform = Affine(res, 0.0, origin[0], 0.0, res, origin[1] - shape[0] * res)
    return write_raster(
        path,
        np.full(shape, value, dtype=np.int16),
        nodata=-128,
        dtype="int16",
        transform=transform,
        crs=CRS.from_epsg(3005),
    )


def test_a_south_up_raster_keeps_its_extent(tmp_path):
    """Its bounds come back inside out; taken at face value the grid collapses."""
    path = make_south_up(tmp_path / "flipped.tif", origin=(ORIGIN_X, ORIGIN_Y))

    grid = Grid.union([path])
    assert (grid.width, grid.height) == (10, 10)
    assert grid.bounds.left == pytest.approx(ORIGIN_X)
    assert grid.bounds.top == pytest.approx(ORIGIN_Y)
    assert grid.bounds.bottom == pytest.approx(ORIGIN_Y - 10 * RES)
    # The analysis grid is north-up whichever way the sources are stored.
    assert grid.transform.e == -RES


def test_a_south_up_raster_unions_with_a_north_up_one(tmp_path):
    """Mixed orientations still span both extents, in one north-up grid."""
    north_up = make(tmp_path / "north_up.tif", origin=(ORIGIN_X, ORIGIN_Y))
    south_up = make_south_up(
        tmp_path / "south_up.tif", origin=(ORIGIN_X + 10 * RES, ORIGIN_Y)
    )

    for order in ([north_up, south_up], [south_up, north_up]):
        grid = Grid.union(order)
        assert (grid.width, grid.height) == (20, 10)
        assert grid.bounds.left == pytest.approx(ORIGIN_X)
        assert grid.bounds.right == pytest.approx(ORIGIN_X + 20 * RES)
        assert grid.bounds.top == pytest.approx(ORIGIN_Y)


def test_a_south_up_raster_is_read_the_right_way_up(tmp_path):
    """The warper flips it into the analysis grid; the values must not move."""
    values = np.arange(100, dtype=np.int16).reshape(10, 10)
    transform = Affine(RES, 0.0, ORIGIN_X, 0.0, RES, ORIGIN_Y - 10 * RES)
    path = write_raster(
        tmp_path / "ramp.tif",
        np.flipud(values),  # written bottom row first, as the file's row 0
        nodata=-128,
        dtype="int16",
        transform=transform,
        crs=CRS.from_epsg(3005),
    )

    composite = mean_composite([path], Grid.union([path]), tmp_path / "mean.tif")
    with rasterio.open(composite) as src:
        assert np.array_equal(src.read(1), values)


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
