"""End-to-end runs against synthetic rasters, for every supported sensor."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import pytest
from affine import Affine
from conftest import ORIGIN_X, ORIGIN_Y, RES, SIZE, ZONE_SLICES, write_raster

from kelp_hexagons.config import load_config
from kelp_hexagons.pipeline import RunOptions, run

OPTIONS = RunOptions(block=8, chunk=8, workers=2)


def build_config(sensor, hex_path, tmp_path, **overrides):
    return load_config(
        sensor,
        None,
        overrides={
            "hex_file": str(hex_path),
            "output_dir": str(tmp_path / "outputs"),
            **overrides,
        },
    )


def annual_lookup(frame: pl.DataFrame) -> dict[tuple[str, int], float | None]:
    return {
        (row["GRID_ID"], row["year"]): row["kelp_area_m2"] for row in frame.to_dicts()
    }


def pass_lookup(frame: pl.DataFrame) -> dict[tuple[str, int], int]:
    return {
        (row["GRID_ID"], row["year"]): int(row["passed"]) for row in frame.to_dicts()
    }


# --- Landsat ---------------------------------------------------------------


@pytest.fixture
def landsat_dirs(tmp_path, base_percent) -> tuple[Path, Path]:
    """Two years of quarterly rasters; July 2016 is clouded out over zone A."""
    quarterly = tmp_path / "quarterly"
    annual = tmp_path / "annual"
    annual.mkdir(parents=True, exist_ok=True)

    for year in (2015, 2016):
        for month in (1, 4, 7, 10):
            values = base_percent.copy()
            if (year, month) == (2016, 7):
                rows, cols = ZONE_SLICES["A"]
                values[rows.start : rows.start + 9, cols] = -128  # 90 of 100 pixels
            write_raster(
                quarterly / f"BritishColumbia_LSmerged_{year}-{month:02d}-01.tif",
                values,
                nodata=-128,
                dtype="int16",
            )
    return quarterly, annual


def test_landsat_end_to_end(hex_path, tmp_path, landsat_dirs):
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    result = run(config, OPTIONS)

    # maxKelpCount = pixels whose mean composite exceeds zero.
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}

    # Only A and B clear the 75-pixel cutoff.
    assert set(result.annual["GRID_ID"]) == {"A", "B"}

    # July 2016 is clouded over A, so that hexagon-year is screened out.
    assert pass_lookup(result.pass_fail) == {
        ("A", 2015): 1,
        ("A", 2016): 0,
        ("B", 2015): 1,
        ("B", 2016): 1,
    }

    # Kelp area in m2 = percent cover summed over pixels x 9 (30 m pixel / 100).
    areas = annual_lookup(result.annual)
    assert areas[("A", 2015)] == pytest.approx(50 * 100 * 9)
    assert areas[("A", 2016)] is None
    assert areas[("B", 2015)] == pytest.approx(10 * 80 * 9)
    assert areas[("B", 2016)] == pytest.approx(10 * 80 * 9)

    # The annual maxima were derived from the quarterly stack.
    assert (annual / "BritishColumbia_LSmerged_2015_annual.tif").exists()
    assert (annual / "BritishColumbia_LSmerged_2016_annual.tif").exists()


def test_landsat_outputs_on_disk(hex_path, tmp_path, landsat_dirs):
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    run(config, RunOptions(block=8, chunk=8, output_formats=(".gpkg", ".geojson")))

    annual_csv = pl.read_csv(config.annual_csv)
    assert annual_csv.columns == ["GRID_ID", "nKelp_Sum_2015", "nKelp_Sum_2016"]
    row = annual_csv.filter(pl.col("GRID_ID") == "A").to_dicts()[0]
    assert row["nKelp_Sum_2015"] == pytest.approx(45000)
    assert row["nKelp_Sum_2016"] is None

    pass_fail_csv = pl.read_csv(config.pass_fail_csv)
    assert pass_fail_csv.columns == ["GRID_ID", "2015", "2016"]

    layer = gpd.read_file(config.output_vector_path(".gpkg"))
    assert sorted(layer["GRID_ID"]) == ["A", "B"]
    assert layer.crs is not None and layer.crs.to_epsg() == 3005
    assert "maxKelpCount" in layer.columns
    assert "nKelp_Sum_2015" in layer.columns
    assert config.output_vector_path(".geojson").exists()


def test_landsat_reuses_intermediates(hex_path, tmp_path, landsat_dirs):
    """A second run must not rebuild composites, and must give the same answer."""
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    first = run(config, OPTIONS)
    stamp = config.mean_raster_path.stat().st_mtime_ns
    second = run(config, OPTIONS)

    assert config.mean_raster_path.stat().st_mtime_ns == stamp
    assert annual_lookup(first.annual) == annual_lookup(second.annual)


def test_landsat_selects_the_classification_band(hex_path, tmp_path, base_percent):
    """Two-band merged rasters must be read through their classification band."""
    import rasterio
    from rasterio.crs import CRS

    quarterly = tmp_path / "quarterly"
    quarterly.mkdir(parents=True)
    transform = Affine(RES, 0.0, ORIGIN_X, 0.0, -RES, ORIGIN_Y)

    for month in (1, 4, 7, 10):
        path = quarterly / f"BritishColumbia_LSmerged_2015-{month:02d}-01.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=SIZE,
            width=SIZE,
            count=2,
            dtype="int16",
            crs=CRS.from_epsg(3005),
            transform=transform,
            nodata=-128,
        ) as dst:
            dst.write(np.zeros((SIZE, SIZE), dtype="int16"), 1)  # decoy band
            dst.write(base_percent.astype("int16"), 2)
            dst.set_band_description(1, "confidence")
            dst.set_band_description(2, "classification")

    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(tmp_path / "annual"),
    )
    (tmp_path / "annual").mkdir(exist_ok=True)
    result = run(config, OPTIONS)

    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}


# --- Planet / Sentinel-2 ---------------------------------------------------


@pytest.fixture
def planet_dir(tmp_path, base_percent) -> Path:
    """Fractional rasters split into two regional tiles per year.

    Region 1 covers zones A and C, region 2 covers B and D. In 2019 region 2 is
    almost entirely nodata, so zone B should be screened out that year.
    """
    directory = tmp_path / "planet"
    fractions = base_percent / 100.0

    for year in (2018, 2019):
        for region, cols in (("region1", slice(0, 10)), ("region2", slice(10, 20))):
            values = fractions[:, cols].copy()
            if year == 2019 and region == "region2":
                values[:9, :] = -9999.0  # leaves 10 valid pixels in zone B
            transform = Affine(
                RES, 0.0, ORIGIN_X + cols.start * RES, 0.0, -RES, ORIGIN_Y
            )
            write_raster(
                directory / f"BC_Planet_{year}_fraction_{region}.tif",
                values,
                nodata=-9999.0,
                dtype="float32",
                transform=transform,
            )
    return directory


@pytest.mark.parametrize("sensor", ["planet", "s2"])
def test_fractional_sensors_end_to_end(hex_path, tmp_path, planet_dir, sensor):
    config = build_config(
        sensor,
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
        file_pattern="*fraction*",
    )
    result = run(config, OPTIONS)

    # Fractions are scaled to percent before thresholding, so the counts match
    # the equivalent Landsat layout.
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}

    assert pass_lookup(result.pass_fail) == {
        ("A", 2018): 1,
        ("A", 2019): 1,
        ("B", 2018): 1,
        ("B", 2019): 0,  # region 2 was clouded out
    }

    scaling = config.px_scaling_factor
    areas = annual_lookup(result.annual)
    assert areas[("A", 2018)] == pytest.approx(0.5 * 100 * scaling, rel=1e-5)
    assert areas[("A", 2019)] == pytest.approx(0.5 * 100 * scaling, rel=1e-5)
    assert areas[("B", 2018)] == pytest.approx(0.1 * 80 * scaling, rel=1e-5)
    assert areas[("B", 2019)] is None


def test_regional_tiles_are_summed_not_overwritten(tmp_path):
    """A hexagon straddling two tiles gets the total of both, not the last one."""
    directory = tmp_path / "planet"
    fractions = np.full((SIZE, SIZE), 0.5, dtype=np.float32)

    for region, cols in (("region1", slice(0, 10)), ("region2", slice(10, 20))):
        transform = Affine(RES, 0.0, ORIGIN_X + cols.start * RES, 0.0, -RES, ORIGIN_Y)
        write_raster(
            directory / f"BC_Planet_2018_fraction_{region}.tif",
            fractions[:, cols],
            nodata=-9999.0,
            dtype="float32",
            transform=transform,
        )

    # A hexagon spanning both tiles: 20 x 10 pixels straddling the tile seam.
    straddle = gpd.GeoDataFrame(
        {"GRID_ID": ["S"], "geometry": [_box_from_pixels(0, SIZE, 5, 15)]},
        crs="EPSG:3005",
    )
    hex_file = tmp_path / "straddle.json"
    straddle.to_file(hex_file, driver="GeoJSON", engine="pyogrio")

    config = build_config(
        "planet",
        hex_file,
        tmp_path,
        quarterly_dir=str(directory),
        annual_dir=str(directory),
    )
    result = run(config, OPTIONS)

    # 200 pixels at 0.5 cover, 5 pixels of tile 1 and 5 of tile 2 per row.
    areas = annual_lookup(result.annual)
    assert areas[("S", 2018)] == pytest.approx(0.5 * 200 * 9, rel=1e-5)


def _box_from_pixels(row_start, row_stop, col_start, col_stop):
    from shapely.geometry import box

    return box(
        ORIGIN_X + col_start * RES,
        ORIGIN_Y - row_stop * RES,
        ORIGIN_X + col_stop * RES,
        ORIGIN_Y - row_start * RES,
    )


def test_skipping_the_composite_changes_nothing(hex_path, tmp_path, planet_dir):
    """A run that streams maxKelpCount must match one that writes the composite.

    This is what makes Planet's regional stack workable: its union grid spans
    the whole coast and cannot be written as a single raster.
    """
    written = build_config(
        "planet",
        hex_path,
        tmp_path / "written",
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    streamed = build_config(
        "planet",
        hex_path,
        tmp_path / "streamed",
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )

    with_composite = run(
        written, RunOptions(block=8, chunk=8, workers=2, composite="always")
    )
    without = run(streamed, RunOptions(block=8, chunk=8, workers=2, composite="never"))

    assert with_composite.mean_raster is not None
    assert without.mean_raster is None
    assert not streamed.mean_raster_path.exists()

    assert with_composite.max_kelp.sort("GRID_ID").equals(
        without.max_kelp.sort("GRID_ID")
    )
    assert annual_lookup(with_composite.annual) == annual_lookup(without.annual)
    assert pass_lookup(with_composite.pass_fail) == pass_lookup(without.pass_fail)


def test_auto_skips_the_composite_for_oversized_grids(hex_path, tmp_path, planet_dir):
    """'auto' must base its decision on the union grid size."""
    import kelp_hexagons.pipeline as pipeline_module

    config = build_config(
        "planet",
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    # The synthetic grid is tiny, so lower the ceiling instead of building a
    # gigapixel fixture.
    original = pipeline_module.MAX_COMPOSITE_PIXELS
    pipeline_module.MAX_COMPOSITE_PIXELS = 10
    try:
        result = run(config, RunOptions(block=8, chunk=8, composite="auto"))
    finally:
        pipeline_module.MAX_COMPOSITE_PIXELS = original

    assert result.mean_raster is None
    assert not config.mean_raster_path.exists()
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}
