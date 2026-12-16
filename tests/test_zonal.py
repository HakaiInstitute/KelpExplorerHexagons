"""Zonal statistics: tiled/dask results must match a whole-raster reference."""

import numpy as np
import pytest
import rasterio
from conftest import SIZE, ZONE_SLICES, write_raster
from rasterio import features

from kelp_hexagons import zonal
from kelp_hexagons.grid import Grid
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


def test_a_south_up_raster_gives_the_same_answer(tmp_path, base_percent, zones):
    """Rows running north must not move the data relative to the hexagons.

    The S2 v5 products are stored that way. Zonal statistics work off the
    raster's own transform, so this should be a no-op - which is worth pinning
    down, because getting it wrong mirrors every hexagon about the equator of
    the extent and still produces plausible-looking totals.
    """
    from affine import Affine
    from conftest import CRS_BC, ORIGIN_X, ORIGIN_Y, RES

    north_up = write_raster(
        tmp_path / "north_up.tif", base_percent, nodata=-128, dtype="int16"
    )
    south_up = write_raster(
        tmp_path / "south_up.tif",
        np.flipud(base_percent),
        nodata=-128,
        dtype="int16",
        transform=Affine(RES, 0.0, ORIGIN_X, 0.0, RES, ORIGIN_Y - SIZE * RES),
        crs=CRS_BC,
    )

    assert as_dict(zonal_stats(south_up, zones, block=4)) == as_dict(
        zonal_stats(north_up, zones, block=4)
    )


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


def test_stack_stats_matches_the_written_composite(tmp_path, base_percent, zones):
    """Streaming the stack must equal compositing it, then running zonal stats.

    This is the guarantee that lets large sensors skip the composite entirely.
    """
    from kelp_hexagons.composite import mean_composite
    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_stack_stats

    rng = np.random.default_rng(11)
    paths = []
    for index in range(5):
        values = base_percent.copy()
        # Punch different nodata holes in each layer so the per-pixel means
        # average over different numbers of observations.
        holes = rng.random(values.shape) < 0.25
        values[holes] = -128
        paths.append(
            write_raster(
                tmp_path / f"layer{index}.tif", values, nodata=-128, dtype="int16"
            )
        )

    grid = Grid.union(paths)
    composited = mean_composite(paths, grid, tmp_path / "mean.tif")

    for value_fn in (None, positive):
        expected = as_dict(zonal_stats(composited, zones, value_fn=value_fn, block=6))
        actual = as_dict(
            zonal_stack_stats(paths, zones, grid, value_fn=value_fn, block=6, batch=2)
        )
        assert actual == expected


def test_stack_stats_matches_after_fractional_scaling(tmp_path, base_percent, zones):
    """Scaling and truncation must agree between the two routes."""
    from kelp_hexagons.composite import mean_composite
    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_stack_stats

    rng = np.random.default_rng(12)
    paths = []
    for index in range(4):
        # Fractions with awkward decimals, so truncation actually bites.
        values = (base_percent / 100.0) + rng.normal(0, 0.004, base_percent.shape)
        values = values.astype("float32")
        values[rng.random(values.shape) < 0.2] = -9999.0
        paths.append(
            write_raster(
                tmp_path / f"frac{index}.tif", values, nodata=-9999.0, dtype="float32"
            )
        )

    grid = Grid.union(paths)
    composited = mean_composite(paths, grid, tmp_path / "mean.tif", scale=100.0)

    expected = as_dict(zonal_stats(composited, zones, value_fn=positive, block=5))
    actual = as_dict(
        zonal_stack_stats(
            paths, zones, grid, scale=100.0, value_fn=positive, block=5, batch=3
        )
    )
    assert actual == expected


def test_stack_stats_spans_disjoint_regional_tiles(tmp_path, zones):
    """Regional tiles that do not overlap still average correctly per pixel."""
    from affine import Affine
    from conftest import ORIGIN_X, ORIGIN_Y, RES, SIZE

    from kelp_hexagons.composite import mean_composite
    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_stack_stats

    paths = []
    for index, (cols, value) in enumerate(
        ((slice(0, 10), 40.0), (slice(10, 20), 70.0))
    ):
        transform = Affine(RES, 0.0, ORIGIN_X + cols.start * RES, 0.0, -RES, ORIGIN_Y)
        paths.append(
            write_raster(
                tmp_path / f"region{index}.tif",
                np.full((SIZE, 10), value, dtype=np.int16),
                nodata=-128,
                dtype="int16",
                transform=transform,
            )
        )

    grid = Grid.union(paths)
    composited = mean_composite(paths, grid, tmp_path / "mean.tif")

    expected = as_dict(zonal_stats(composited, zones, block=7))
    actual = as_dict(zonal_stack_stats(paths, zones, grid, block=7, batch=2))
    assert actual == expected
    # Zone A sits entirely in region 0, zone B entirely in region 1.
    assert actual["A"] == (100, 40.0 * 100)
    assert actual["B"] == (100, 70.0 * 100)


# --- Presence over a stack (Planet's maxKelpCount) --------------------------


def reference_presence(paths, threshold, block_shape):
    """Brute-force "reached the threshold in any raster", over the whole grid."""
    import rasterio

    present = np.zeros(block_shape, dtype=bool)
    seen = np.zeros(block_shape, dtype=bool)
    for path in paths:
        with rasterio.open(path) as src:
            values = src.read(1).astype("float32")
            nodata = src.nodata
        valid = np.isfinite(values)
        if nodata is not None:
            valid &= values != np.float32(nodata)
        seen |= valid
        present |= valid & (values >= threshold)
    return present, seen


@pytest.mark.parametrize("block", [3, 8, 1024])
def test_presence_stats_matches_reference(tmp_path, zones, block):
    """A pixel counts once it clears the threshold in any single year."""
    from rasterio import features

    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_presence_stats

    rng = np.random.default_rng(7)
    paths = []
    for index in range(4):
        values = rng.integers(0, 6, size=(SIZE, SIZE)).astype(np.int16)
        values[rng.random(values.shape) < 0.2] = -9999
        paths.append(
            write_raster(
                tmp_path / f"detections{index}.tif",
                values,
                nodata=-9999,
                dtype="int16",
            )
        )

    grid = Grid.union(paths)
    present, seen = reference_presence(paths, 3, (SIZE, SIZE))

    geometries, _ = zones.for_crs(grid.crs)
    zone_ids = features.rasterize(
        ((geom, i + 1) for i, geom in enumerate(geometries)),
        out_shape=(SIZE, SIZE),
        transform=grid.transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )
    expected = {}
    for index, name in enumerate(zones.ids, start=1):
        in_zone = (zone_ids == index) & seen
        if not in_zone.any():
            continue
        expected[name] = (int(in_zone.sum()), float(present[in_zone].sum()))

    actual = as_dict(
        zonal_presence_stats(paths, zones, grid, threshold=3, block=block, batch=2)
    )
    assert actual == expected


def test_south_up_sources_stream_like_north_up_ones(tmp_path, base_percent, zones):
    """The streaming path plans tiles from each source's extent.

    An inside-out extent intersects no tile at all, so every hexagon comes back
    empty and the run stops on "no hexagon reached the minimum maxKelpCount" -
    which is how the S2 v5 stack first presented.
    """
    from affine import Affine
    from conftest import CRS_BC, ORIGIN_X, ORIGIN_Y, RES

    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_stack_stats

    north_up, south_up = [], []
    for index in range(3):
        values = base_percent + index
        north_up.append(
            write_raster(
                tmp_path / f"north{index}.tif", values, nodata=-128, dtype="int16"
            )
        )
        south_up.append(
            write_raster(
                tmp_path / f"south{index}.tif",
                np.flipud(values),
                nodata=-128,
                dtype="int16",
                transform=Affine(RES, 0.0, ORIGIN_X, 0.0, RES, ORIGIN_Y - SIZE * RES),
                crs=CRS_BC,
            )
        )

    expected = as_dict(
        zonal_stack_stats(north_up, zones, Grid.union(north_up), block=6, batch=2)
    )
    actual = as_dict(
        zonal_stack_stats(south_up, zones, Grid.union(south_up), block=6, batch=2)
    )
    assert actual == expected
    assert expected["A"][0] > 0  # the comparison would be vacuous if both were empty


def test_presence_is_a_union_not_a_mean(tmp_path, zones):
    """One good year is enough; averaging would wash it out."""
    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_presence_stats

    paths = []
    for index in range(4):
        values = np.zeros((SIZE, SIZE), dtype=np.int16)
        if index == 0:
            rows, cols = ZONE_SLICES["A"]
            values[rows, cols] = 4
        paths.append(
            write_raster(
                tmp_path / f"year{index}.tif", values, nodata=-9999, dtype="int16"
            )
        )

    grid = Grid.union(paths)
    actual = as_dict(zonal_presence_stats(paths, zones, grid, threshold=3, block=6))
    # The mean over four years would be 1, below the threshold; the union is 100.
    assert actual["A"] == (100, 100.0)
    assert actual["B"] == (100, 0.0)


def test_presence_skips_rasters_that_miss_every_zone(tmp_path, zones):
    """A raster off to one side contributes nothing and does not raise."""
    from affine import Affine
    from conftest import ORIGIN_X, ORIGIN_Y, RES

    from kelp_hexagons.grid import Grid
    from kelp_hexagons.zonal import zonal_presence_stats

    # Beyond the hexagons but still on the same grid, so the union stays small.
    far_away = Affine(RES, 0.0, ORIGIN_X + 3 * SIZE * RES, 0.0, -RES, ORIGIN_Y)
    overlapping = write_raster(
        tmp_path / "here.tif",
        np.full((SIZE, SIZE), 3, dtype=np.int16),
        nodata=-9999,
        dtype="int16",
    )
    elsewhere = write_raster(
        tmp_path / "elsewhere.tif",
        np.full((10, 10), 9, dtype=np.int16),
        nodata=-9999,
        dtype="int16",
        transform=far_away,
    )

    paths = [overlapping, elsewhere]
    actual = as_dict(
        zonal_presence_stats(paths, zones, Grid.union(paths), threshold=3, block=8)
    )
    assert actual["A"] == (100, 100.0)


# --- File descriptor budget ------------------------------------------------


def test_workers_are_capped_by_the_descriptor_limit(monkeypatch):
    """threads x rasters must stay inside the process's open-file limit.

    A stack task holds one handle per raster for as long as it runs, so the
    169-raster Landsat archive on 24 threads wants ~4,000 descriptors - well
    past the 1,024 Linux ships by default.
    """
    monkeypatch.setattr(zonal, "_descriptor_limit", lambda: 1024)
    budget = int(1024 * zonal.FD_SHARE) - zonal.FD_HEADROOM

    capped = zonal._fd_safe_workers(24, 169)
    assert capped is not None
    assert capped * 169 <= budget
    assert capped >= 1


def test_a_generous_descriptor_limit_leaves_the_thread_count_alone(monkeypatch):
    """The cap must not slow down a machine that has the headroom."""
    monkeypatch.setattr(zonal, "_descriptor_limit", lambda: 1_048_576)
    assert zonal._fd_safe_workers(24, 169) == 24
    assert zonal._fd_safe_workers(None, 169) is None


def test_a_shallow_stack_is_never_capped(monkeypatch):
    """Few rasters cannot exhaust anything, whatever the limit."""
    monkeypatch.setattr(zonal, "_descriptor_limit", lambda: 1024)
    assert zonal._fd_safe_workers(8, 4) == 8


def test_an_unreadable_descriptor_limit_is_not_second_guessed(monkeypatch):
    monkeypatch.setattr(zonal, "_descriptor_limit", lambda: None)
    assert zonal._fd_safe_workers(24, 169) == 24


def test_stack_stats_stay_inside_a_tight_descriptor_limit(
    tmp_path, hex_path, monkeypatch
):
    """The cap must hold on a real run, not just in arithmetic."""
    import os
    import threading

    monkeypatch.setattr(zonal, "_descriptor_limit", lambda: 1024)
    budget = int(1024 * zonal.FD_SHARE) - zonal.FD_HEADROOM

    values = np.zeros((SIZE, SIZE), dtype=np.float32)
    rows, cols = ZONE_SLICES["A"]
    values[rows, cols] = 50.0
    paths = [
        write_raster(tmp_path / f"r{i:03d}.tif", values, nodata=-128, dtype="int16")
        for i in range(40)
    ]

    # /proc counts the descriptors of the whole pytest process, including any
    # the tests before this one left open, so measure growth from here rather
    # than the absolute count.
    def open_now() -> int:
        return len(os.listdir(f"/proc/{os.getpid()}/fd"))

    try:
        baseline = open_now()
    except OSError:  # pragma: no cover - not Linux
        pytest.skip("needs /proc to count open files")

    peak = baseline
    stop = threading.Event()

    def watch():
        nonlocal peak
        while not stop.is_set():
            try:
                peak = max(peak, open_now())
            except OSError:  # pragma: no cover - not Linux
                return
            stop.wait(0.01)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        zones = to_zones(read_hexagons(hex_path))
        zonal.zonal_stack_stats(
            paths,
            zones,
            Grid.union(paths),
            value_fn=zonal.positive,
            force_nodata=-128,
            # Small tiles, one per task: enough tasks to saturate the threads,
            # which is what turns 40 rasters into ~1,000 open files uncapped.
            block=4,
            batch=1,
        )
    finally:
        stop.set()
        watcher.join(timeout=2)

    assert peak - baseline <= budget


# --- Detection rate --------------------------------------------------------


def _rate_pair(tmp_path, detections, observations, **kwargs):
    det = write_raster(
        tmp_path / "2024q3_R_kelp_detections_cog.tif",
        detections,
        nodata=0,
        dtype="uint16",
    )
    obs = write_raster(
        tmp_path / "2024q3_R_observations_cog.tif",
        observations,
        nodata=0,
        dtype="uint16",
        **kwargs,
    )
    return det, obs


def test_rate_stats_sum_each_pixels_share_of_its_looks(tmp_path, hex_path):
    """Detections / observations per pixel, summed per zone.

    A: 100 pixels, 4 looks, 1 detection          -> 100 x 0.25 = 25
    B: 100 pixels, 4 looks, no detection (nodata) -> 0, but all 100 counted
    C: 100 pixels never looked at, "detected" 2   -> skipped, not a division by 0
    D: 50 pixels, 2 looks, 2 detections; 50 unseen -> 50 x 1 = 50
    """
    detections = np.zeros((SIZE, SIZE), dtype=np.uint16)
    observations = np.zeros((SIZE, SIZE), dtype=np.uint16)
    rows, cols = ZONE_SLICES["A"]
    detections[rows, cols] = 1
    observations[rows, cols] = 4
    rows, cols = ZONE_SLICES["B"]
    observations[rows, cols] = 4
    rows, cols = ZONE_SLICES["C"]
    detections[rows, cols] = 2
    rows, cols = ZONE_SLICES["D"]
    detections[rows.start : rows.start + 5, cols] = 2
    observations[rows.start : rows.start + 5, cols] = 2
    det, obs = _rate_pair(tmp_path, detections, observations)

    zones = to_zones(read_hexagons(hex_path))
    stats = zonal.zonal_rate_stats(det, obs, zones, block=4, batch=1)

    rows = {row["GRID_ID"]: (row["count"], row["sum"]) for row in stats.to_dicts()}
    assert rows == {
        "A": (100, pytest.approx(25.0)),
        "B": (100, pytest.approx(0.0)),
        "D": (50, pytest.approx(50.0)),
    }


def test_rate_stats_refuse_rasters_off_each_others_grid(tmp_path, hex_path):
    from affine import Affine
    from conftest import ORIGIN_X, ORIGIN_Y, RES

    values = np.ones((SIZE, SIZE), dtype=np.uint16)
    shifted = Affine(RES, 0.0, ORIGIN_X + RES, 0.0, -RES, ORIGIN_Y)
    det, obs = _rate_pair(tmp_path, values, values, transform=shifted)

    zones = to_zones(read_hexagons(hex_path))
    with pytest.raises(ValueError, match="same grid"):
        zonal.zonal_rate_stats(det, obs, zones)
