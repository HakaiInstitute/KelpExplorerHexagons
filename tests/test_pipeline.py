"""End-to-end runs against synthetic rasters, for every supported sensor."""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
from affine import Affine
from conftest import ORIGIN_X, ORIGIN_Y, RES, SIZE, ZONE_SLICES, write_raster
from shapely.geometry import box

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
            # The synthetic zones hold ~100 pixels, so every sensor is pinned to
            # the Landsat threshold here; the production per-sensor values scale
            # with real pixel and hexagon size and are checked in test_config.
            "min_max_kelp_count": 75,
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
def landsat_percent(base_percent) -> np.ndarray:
    """Percent cover as the Landsat product ships it: nodata off the habitat.

    Landsat's maxKelpCount is the habitat footprint - pixels with a clear look
    in any quarter - so each zone's count is the pixels not left as -128:

    A: 100 habitat pixels, all kelp at 50%      -> eligible
    B:  80 habitat pixels, all kelp at 10%      -> eligible
    C:  50 habitat pixels, all kelp at 20%      -> below the 75 pixel cutoff
    D:  40 habitat pixels, never any kelp       -> below the cutoff
    """
    values = np.where(base_percent > 0, base_percent, -128).astype(np.float32)
    rows, cols = ZONE_SLICES["D"]
    values[rows.start : rows.start + 4, cols] = 0
    return values


@pytest.fixture
def landsat_dirs(tmp_path, landsat_percent) -> tuple[Path, Path]:
    """Two years of quarterly rasters; July 2016 is clouded out over zone A."""
    quarterly = tmp_path / "quarterly"
    annual = tmp_path / "annual"
    annual.mkdir(parents=True, exist_ok=True)

    for year in (2015, 2016):
        for month in (1, 4, 7, 10):
            values = landsat_percent.copy()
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

    # maxKelpCount = pixels with a clear look in any quarter.
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 40}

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
    # The fixture layer's name carries no hexagon size, so the run measures one
    # and names the outputs after it; read the paths back off the result.
    config = run(
        config, RunOptions(block=8, chunk=8, output_formats=(".gpkg", ".geojson"))
    ).config

    annual_csv = pl.read_csv(config.annual_csv)
    assert annual_csv.columns == ["GRID_ID", "nKelp_Sum_2015", "nKelp_Sum_2016"]
    row = annual_csv.filter(pl.col("GRID_ID") == "A").to_dicts()[0]
    assert row["nKelp_Sum_2015"] == pytest.approx(45000)
    assert row["nKelp_Sum_2016"] is None

    pass_fail_csv = pl.read_csv(config.pass_fail_csv)
    assert pass_fail_csv.columns == ["GRID_ID", "2015", "2016"]

    layer = gpd.read_file(config.output_vector_path(".gpkg"))
    assert sorted(layer["GRID_ID"]) == ["A", "B", "C", "D"]
    assert sorted(layer.loc[layer["status"] == "reported", "GRID_ID"]) == ["A", "B"]
    assert layer.crs is not None and layer.crs.to_epsg() == 3005
    assert "maxKelpCount" in layer.columns
    assert "nKelp_Sum_2015" in layer.columns
    assert config.output_vector_path(".geojson").exists()


def test_outputs_are_named_for_the_measured_hexagon_size(
    hex_path, tmp_path, landsat_dirs
):
    """A layer whose name carries no size gets one measured off its geometry.

    The fixture zones are 300 m squares, so 0.09 km2 each.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    assert config.hex_label is None

    result = run(config, OPTIONS)
    assert result.config.output_stem == "Landsat_Kelp_0.09km2Hex"
    assert {path.name for path in result.outputs} == {
        "Landsat_Kelp_0.09km2Hex.gpkg",
        "Landsat_Kelp_0.09km2Hex_annual_filtered.csv",
        "Landsat_Kelp_0.09km2Hex_max_kelp_count.csv",
        "Landsat_Kelp_0.09km2Hex_yearly_pass_fail.csv",
        "Landsat_Kelp_0.09km2Hex_annual_peak_quarter.csv",
        "Landsat_Kelp_0.09km2Hex_annual_peak_quarter_which.csv",
        "Landsat_Kelp_0.09km2Hex_annual_detected_count.csv",
        "Landsat_Kelp_0.09km2Hex_quarterly_coverage.csv",
    }
    assert all(path.exists() for path in result.outputs)


def test_the_layer_name_wins_over_the_measured_size(
    hex_path, tmp_path, landsat_dirs, caplog
):
    """Names stay predictable, so a name that disagrees only warns."""
    named = hex_path.parent / "BC_Hex_7km2_PotentialKelpArea.json"
    hex_path.rename(named)
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        named,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )

    with caplog.at_level(logging.WARNING):
        result = run(config, OPTIONS)

    assert result.config.output_stem == "Landsat_Kelp_7km2Hex"
    assert "holds 0.09km2Hex hexagons" in caplog.text


def test_two_hexagon_sizes_do_not_overwrite_each_other(
    hex_path, tmp_path, landsat_dirs
):
    """The whole point of the size in the name: results sit side by side."""
    quarterly, annual = landsat_dirs
    first = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(quarterly),
            annual_dir=str(annual),
            hex_label="10km2Hex",
        ),
        OPTIONS,
    )
    second = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(quarterly),
            annual_dir=str(annual),
            hex_label="5km2Hex",
        ),
        OPTIONS,
    )
    assert not set(first.outputs) & set(second.outputs)
    assert all(path.exists() for path in first.outputs + second.outputs)


def test_the_floor_is_derived_from_the_hexagon_and_pixel_size(
    hex_path, tmp_path, landsat_dirs, caplog
):
    """With no count pinned, the run works one out for the grid it was given.

    The fixture zones are 0.09 km2 of 30 m pixels - 100 of them - so 0.675% is
    a single pixel, and every zone with any habitat at all stays in, D among
    them though it never showed kelp. The same layer at Planet's 3 m would ask
    for 68, which is the whole point.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
        min_max_kelp_count=None,
    )
    assert config.min_max_kelp_count is None

    with caplog.at_level(logging.INFO):
        result = run(config, OPTIONS)

    assert result.config.min_max_kelp_count == 1
    assert "0.675% of the 0.09 km2 hexagon at 30 m" in caplog.text
    assert set(result.annual["GRID_ID"]) == {"A", "B", "C", "D"}


def test_a_pinned_floor_is_used_as_given(hex_path, tmp_path, landsat_dirs):
    """75 of 100 pixels is a far stricter filter than the shared share here."""
    quarterly, annual = landsat_dirs
    result = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(quarterly),
            annual_dir=str(annual),
            min_max_kelp_count=75,
        ),
        OPTIONS,
    )
    assert result.config.min_max_kelp_count == 75
    assert set(result.annual["GRID_ID"]) == {"A", "B"}


@pytest.fixture
def hex_path_with_unreached(hex_path, tmp_path) -> Path:
    """The four-zone layer plus E, which lies east of the rasters entirely."""
    frame = gpd.read_file(hex_path)
    east = ORIGIN_X + (SIZE + 5) * RES
    outside = gpd.GeoDataFrame(
        {
            "OBJECTID": [len(frame) + 1],
            "GRID_ID": ["E"],
            "geometry": [box(east, ORIGIN_Y - SIZE * RES, east + SIZE * RES, ORIGIN_Y)],
        },
        crs=frame.crs,
    )
    path = tmp_path / "hexagons_with_E.json"
    wider = gpd.GeoDataFrame(
        pd.concat([frame, outside], ignore_index=True), crs=frame.crs
    )
    wider.to_file(path, driver="GeoJSON", engine="pyogrio")
    return path


def test_all_hexagons_keeps_the_whole_grid(
    hex_path_with_unreached, tmp_path, landsat_dirs
):
    """--all-hexagons summarises every hexagon, floor or no floor, data or none.

    C and D fall well short of the pinned 75 pixels - D never showed kelp at all
    - and both are summarised anyway, D at zero area. E is the other way a
    hexagon goes missing: zonal statistics emit no row for a zone holding no
    valid pixel, so a hexagon outside the rasters reaches the outputs only if the
    grid is reindexed. It has to stay distinguishable from D, which the rasters
    did cover and which genuinely holds no kelp: D counts its 40 habitat
    pixels, E counts null.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path_with_unreached,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
        min_max_kelp_count=75,
    )
    result = run(config, RunOptions(block=8, chunk=8, workers=2, all_hexagons=True))

    assert set(result.annual["GRID_ID"]) == {"A", "B", "C", "D"}
    assert set(result.hexagons["GRID_ID"]) == {"A", "B", "C", "D", "E"}
    areas = annual_lookup(result.annual)
    assert areas[("C", 2015)] == pytest.approx(20 * 50 * 9)
    assert areas[("D", 2015)] == pytest.approx(0.0)

    # The eligible-hexagons CSV becomes the whole grid, geometry included.
    counts = pl.read_csv(result.config.max_kelp_csv)
    assert set(counts["GRID_ID"]) == {"A", "B", "C", "D", "E"}
    by_zone = dict(zip(counts["GRID_ID"], counts["maxKelpCount"]))
    assert by_zone["D"] == 40  # looked at, no kelp
    assert by_zone["E"] is None  # never looked at

    # Every output carries E, and says nothing about it rather than zero.
    for path in (result.config.annual_csv, result.config.pass_fail_csv):
        table = pl.read_csv(path)
        assert set(table["GRID_ID"]) == {"A", "B", "C", "D", "E"}
        row = table.filter(pl.col("GRID_ID") == "E").row(0, named=True)
        assert all(value is None for name, value in row.items() if name != "GRID_ID")

    written = gpd.read_file(result.config.output_vector_path(".gpkg"))
    assert set(written["GRID_ID"]) == {"A", "B", "C", "D", "E"}
    # With no floor applied, nothing is below it: C and D are reported like A
    # and B. Landsat counts habitat, so D's 40 clear pixels make it reported at
    # zero kelp rather than no_kelp.
    assert dict(zip(written["GRID_ID"], written["status"])) == {
        "A": "reported",
        "B": "reported",
        "C": "reported",
        "D": "reported",
        "E": "not_observed",
    }
    kelp_2015 = dict(zip(written["GRID_ID"], written["nKelp_Sum_2015"]))
    assert kelp_2015["D"] == pytest.approx(0.0)
    assert kelp_2015["E"] is None or np.isnan(kelp_2015["E"])


def test_every_hexagon_is_written_with_its_status(
    hex_path_with_unreached, tmp_path, planet_dir
):
    """Hexagons that were looked at but have no stats stay in, saying why.

    A and B clear the 75-pixel floor and are reported. C showed kelp, too little
    of it; D was covered by the rasters and never showed any; E lies outside
    them. All three are written with null statistics, so a map can tell "looked,
    not enough" and "looked, none" from "never looked".
    """
    config = build_config(
        "planet",
        hex_path_with_unreached,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    result = run(config, OPTIONS)

    expected = {
        "A": "reported",
        "B": "reported",
        "C": "below_threshold",
        "D": "no_kelp",
        "E": "not_observed",
    }
    counts = pl.read_csv(result.config.max_kelp_csv)
    assert dict(zip(counts["GRID_ID"], counts["status"])) == expected
    assert dict(zip(counts["GRID_ID"], counts["maxKelpCount"]))["C"] == 50

    written = gpd.read_file(result.config.output_vector_path(".gpkg"))
    assert dict(zip(written["GRID_ID"], written["status"])) == expected
    unreported = written[written["status"] != "reported"]
    assert unreported[["nKelp_Sum_2018", "nKelp_Sum_2019"]].isna().all().all()

    for path in (result.config.annual_csv, result.config.pass_fail_csv):
        table = pl.read_csv(path)
        assert set(table["GRID_ID"]) == set(expected)
        for zone in ("C", "D", "E"):
            row = table.filter(pl.col("GRID_ID") == zone).row(0, named=True)
            assert all(v is None for name, v in row.items() if name != "GRID_ID")


def test_landsat_status_is_measured_against_habitat(
    hex_path_with_unreached, tmp_path, landsat_dirs
):
    """Landsat's maxKelpCount is clear habitat, so no hexagon it saw is no_kelp.

    D holds no kelp but 40 clear pixels, short of the 75-pixel floor, so it is
    below the threshold alongside C rather than reported as empty.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path_with_unreached,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
        min_max_kelp_count=75,
    )
    result = run(config, OPTIONS)

    counts = pl.read_csv(result.config.max_kelp_csv)
    assert dict(zip(counts["GRID_ID"], counts["status"])) == {
        "A": "reported",
        "B": "reported",
        "C": "below_threshold",
        "D": "below_threshold",
        "E": "not_observed",
    }
    for path in (
        result.config.peak_quarter_csv,
        result.config.peak_quarter_which_csv,
        result.config.detected_count_csv,
    ):
        assert set(pl.read_csv(path)["GRID_ID"]) == {"A", "B", "C", "D", "E"}


def test_all_hexagons_needs_no_floor_at_all(hex_path, tmp_path, landsat_dirs, caplog):
    """With nothing to filter on, the floor is never settled or reported."""
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
        min_max_kelp_count=None,
    )
    with caplog.at_level(logging.INFO):
        result = run(config, RunOptions(block=8, chunk=8, workers=2, all_hexagons=True))

    assert result.config.min_max_kelp_count is None
    assert "Eligibility floor" not in caplog.text
    assert set(result.annual["GRID_ID"]) == {"A", "B", "C", "D"}


def write_landsat_year(directory: Path, year: int, quarters: dict[int, np.ndarray]):
    for month, values in quarters.items():
        write_raster(
            directory / f"BritishColumbia_LSmerged_{year}-{month:02d}-01.tif",
            values,
            nodata=-128,
            dtype="int16",
        )


def test_landsat_peak_quarter_and_detected_count(hex_path, tmp_path, landsat_percent):
    """The three annual figures, from one year whose quarters all differ.

    Over A the cover rises from 50% to 80% in Q2, settles to 60% in Q3, and
    peaks at 90% in Q4 - but Q4 saw only 70 of A's 100 pixels, so it fails
    coverage. One failed quarter that is not July leaves the year passing.
    """
    a_rows, a_cols = ZONE_SLICES["A"]
    b_rows, b_cols = ZONE_SLICES["B"]
    quarters = {}
    for month, a_cover, b_cover in (
        (1, 50, 10),
        (4, 80, 10),
        (7, 60, 30),
        (10, 90, 10),
    ):
        values = landsat_percent.copy()
        values[a_rows, a_cols] = a_cover
        values[b_rows.start : b_rows.start + 8, b_cols] = b_cover
        if month == 10:
            values[a_rows.start : a_rows.start + 3, a_cols] = -128
        quarters[month] = values
    write_landsat_year(tmp_path / "quarterly", 2015, quarters)

    result = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(tmp_path / "quarterly"),
            annual_dir=str(tmp_path / "annual"),
        ),
        OPTIONS,
    )
    assert pass_lookup(result.pass_fail) == {("A", 2015): 1, ("B", 2015): 1}

    # Max extent takes every clear look, the failed Q4 included: 70 pixels at
    # 90% and the 30 it missed at their Q2 best of 80%.
    areas = annual_lookup(result.annual)
    assert areas[("A", 2015)] == pytest.approx((70 * 90 + 30 * 80) * 9)
    assert areas[("B", 2015)] == pytest.approx(80 * 30 * 9)

    # Peak quarter takes only quarters that passed, so Q2 for A, not Q4.
    assert result.peak_quarter is not None
    peak = {
        (row["GRID_ID"], row["year"]): (row["kelp_area_m2"], row["quarter"])
        for row in result.peak_quarter.to_dicts()
    }
    assert peak[("A", 2015)] == (pytest.approx(100 * 80 * 9), "Q2")
    assert peak[("B", 2015)] == (pytest.approx(80 * 30 * 9), "Q3")

    # Unscaled: every pixel with any detection is a whole 900 m2 pixel.
    assert result.detected is not None
    detected = annual_lookup(result.detected)
    assert detected[("A", 2015)] == pytest.approx(100 * 900)
    assert detected[("B", 2015)] == pytest.approx(80 * 900)

    config = result.config
    assert pl.read_csv(config.peak_quarter_csv).columns == [
        "GRID_ID",
        "nKelp_Peak_2015",
    ]
    # Every hexagon has a row; only the summarised ones have a peak quarter.
    assert pl.read_csv(config.peak_quarter_which_csv)["peakQ_2015"].to_list() == [
        "Q2",
        "Q3",
        None,
        None,
    ]
    coverage = pl.read_csv(config.quarterly_coverage_csv)
    a_q4 = coverage.filter((pl.col("GRID_ID") == "A") & (pl.col("quarter") == "Q4"))
    assert a_q4.row(0, named=True)["clear_pixels"] == 70
    assert a_q4.row(0, named=True)["quarter_pass"] == 0


def test_a_hexagon_with_no_clear_july_fails(hex_path, tmp_path, landsat_percent):
    """No clear pixel at all is the cloudiest a quarter can be, not a skipped one.

    Zonal statistics report nothing for A in a July that is nodata across the
    whole hexagon. The original notebook took that as a quarter it had nothing
    to say about, and passed the year.
    """
    a_rows, a_cols = ZONE_SLICES["A"]
    clouded = landsat_percent.copy()
    clouded[a_rows, a_cols] = -128
    write_landsat_year(
        tmp_path / "quarterly",
        2015,
        {1: landsat_percent, 4: landsat_percent, 7: clouded, 10: landsat_percent},
    )

    result = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(tmp_path / "quarterly"),
            annual_dir=str(tmp_path / "annual"),
        ),
        OPTIONS,
    )
    assert pass_lookup(result.pass_fail) == {("A", 2015): 0, ("B", 2015): 1}
    assert annual_lookup(result.annual)[("A", 2015)] is None


def test_first_year_leaves_earlier_rasters_out_entirely(
    hex_path, tmp_path, landsat_dirs
):
    """Years before first_year are not summarised, and do not count as habitat."""
    quarterly, annual = landsat_dirs
    # A 2014 quarter showing habitat over all of C, which would lift it over 75.
    everywhere = np.zeros((SIZE, SIZE), dtype=np.float32)
    write_landsat_year(quarterly, 2014, {10: everywhere})

    result = run(
        build_config(
            "landsat",
            hex_path,
            tmp_path,
            quarterly_dir=str(quarterly),
            annual_dir=str(annual),
            first_year=2015,
        ),
        OPTIONS,
    )
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts["C"] == 50
    assert set(result.annual["year"]) == {2015, 2016}
    assert not (annual / "BritishColumbia_LSmerged_2014_annual.tif").exists()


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


def test_landsat_selects_the_classification_band(hex_path, tmp_path, landsat_percent):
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
            dst.write(landsat_percent.astype("int16"), 2)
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
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 40}


# --- Sentinel-2 ------------------------------------------------------------


@pytest.fixture
def s2_dir(tmp_path, base_detections) -> Path:
    """v5-style detection and observation rasters, one q3 composite per year.

    Named like the real products (2024q3_BC_s2l2a_kelp_detections_cog.tif), and
    BC-wide rather than tiled. In 2019 zone B was barely looked at, so it should
    be screened out that year.
    """
    directory = tmp_path / "s2"
    looks = np.full((SIZE, SIZE), 5, dtype=np.int16)

    for year in (2018, 2019):
        detections = base_detections.copy()
        observations = looks.copy()
        if year == 2019:
            rows, cols = ZONE_SLICES["B"]
            detections[rows.start : rows.start + 9, cols] = 0
            # One look is too few to ever reach three detections, so those
            # pixels are missing data rather than "observed, no kelp".
            observations[rows.start : rows.start + 9, cols] = 1
        for kind, values in (
            ("kelp_detections", detections),
            ("observations", observations),
        ):
            write_raster(
                directory / f"{year}q3_BC_s2l2a_{kind}_cog.tif",
                values,
                nodata=0,
                dtype="uint16",
            )
    return directory


def test_s2_end_to_end(hex_path, tmp_path, s2_dir):
    """The same route as Planet, at 10 m: presence is a detection threshold."""
    config = build_config(
        "s2",
        hex_path,
        tmp_path,
        quarterly_dir=str(s2_dir),
        annual_dir=str(s2_dir),
    )
    result = run(config, OPTIONS)

    # Pixels detected at least three times in any year; zone B's 20 pixels seen
    # twice do not count.
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}

    assert pass_lookup(result.pass_fail) == {
        ("A", 2018): 1,
        ("A", 2019): 1,
        ("B", 2018): 1,
        ("B", 2019): 0,  # too few looks over zone B
    }

    # Presence is binary, and a 10 m pixel is 100 m2 of it.
    areas = annual_lookup(result.annual)
    assert areas[("A", 2018)] == pytest.approx(100 * 100)
    assert areas[("B", 2018)] == pytest.approx(80 * 100)
    assert areas[("B", 2019)] is None


@pytest.fixture
def fraction_dir(tmp_path, base_percent) -> Path:
    """Fractional rasters split into two regional tiles per year.

    Region 1 covers zones A and C, region 2 covers B and D. In 2019 region 2 is
    almost entirely nodata, so zone B should be screened out that year.
    """
    directory = tmp_path / "fractions"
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
                directory / f"BC_S2_{year}_fraction_{region}.tif",
                values,
                nodata=-9999.0,
                dtype="float32",
                transform=transform,
            )
    return directory


def s2_config(hex_path, tmp_path, fraction_dir):
    """The v1/v2 layout: fractional cover averaged into a mean composite.

    No sensor is shipped pointing at it any more, but it is a config away, and
    it is the only cover of scaling float fractions into percent.
    """
    return build_config(
        "s2",
        hex_path,
        tmp_path,
        quarterly_dir=str(fraction_dir),
        annual_dir=str(fraction_dir),
        file_pattern="*fraction*",
        presence_from_detections=False,
        composite_scale=100.0,
    )


def test_the_older_s2_fraction_layout_still_runs(hex_path, tmp_path, fraction_dir):
    config = s2_config(hex_path, tmp_path, fraction_dir)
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


# --- Planet ----------------------------------------------------------------


def write_planet_pair(
    directory: Path,
    year: int,
    region: str,
    detections: np.ndarray,
    observations: np.ndarray,
    cols: slice,
) -> None:
    """Write one region-year's detection and observation rasters.

    Names follow the real products: ``2024q3_North_Coast_kelp_detections_cog.tif``
    and ``2024q3_Haida_Gwaii_observations_cog.tif``, and encoded like them too:
    unsigned counts whose nodata is 0, so "looked, never detected" and "never
    looked" are both nodata in the detections raster.
    """
    transform = Affine(RES, 0.0, ORIGIN_X + cols.start * RES, 0.0, -RES, ORIGIN_Y)
    for kind, values in (
        ("kelp_detections", detections),
        ("observations", observations),
    ):
        write_raster(
            directory / f"{year}q3_{region}_{kind}_cog.tif",
            values,
            nodata=0,
            dtype="uint16",
            transform=transform,
        )


@pytest.fixture
def planet_dir(tmp_path, base_detections) -> Path:
    """Detection and observation counts, split into two regional tiles per year.

    Region 1 covers zones A and C, region 2 covers B and D. In 2019 region 2 was
    barely looked at, so zone B should be screened out that year.
    """
    directory = tmp_path / "planet"
    looks = np.full((SIZE, SIZE), 5, dtype=np.int16)

    for year in (2018, 2019):
        for region, cols in (
            ("North_Coast", slice(0, 10)),
            ("Haida_Gwaii", slice(10, 20)),
        ):
            detections = base_detections[:, cols].copy()
            observations = looks[:, cols].copy()
            if year == 2019 and region == "Haida_Gwaii":
                detections[:9, :] = 0
                # One look is too few to ever reach three detections, so these
                # pixels are missing data rather than "observed, no kelp".
                observations[:9, :] = 1
            write_planet_pair(directory, year, region, detections, observations, cols)
    return directory


def test_planet_end_to_end(hex_path, tmp_path, planet_dir):
    config = build_config(
        "planet",
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    result = run(config, OPTIONS)

    # Pixels detected at least three times in any year. Zone B's 20 pixels with
    # only two detections do not count.
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 0}

    assert pass_lookup(result.pass_fail) == {
        ("A", 2018): 1,
        ("A", 2019): 1,
        ("B", 2018): 1,
        ("B", 2019): 0,  # too few looks over Haida Gwaii
    }

    # Proxy area: each pixel contributes detections / looks x 9 m2. Every pixel
    # was looked at 5 times; A's were detected all 5, B's 80 pixels 3 times and
    # its 20 others twice - below the presence bar, but still kelp some of the
    # time, so they count for their share.
    areas = annual_lookup(result.annual)
    assert areas[("A", 2018)] == pytest.approx(100 * 9)
    assert areas[("A", 2019)] == pytest.approx(100 * 9)
    assert areas[("B", 2018)] == pytest.approx((80 * 3 / 5 + 20 * 2 / 5) * 9)
    assert areas[("B", 2019)] is None


def test_planet_never_writes_a_mean_composite(hex_path, tmp_path, planet_dir):
    """Even forced, there is no composite to build - presence is a threshold."""
    config = build_config(
        "planet",
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    result = run(config, RunOptions(block=8, chunk=8, composite="always"))

    assert result.mean_raster is None
    assert not config.mean_raster_path.exists()


def test_planet_detection_threshold_is_configurable(hex_path, tmp_path, planet_dir):
    """Lowering the bar to two detections brings zone B's extra pixels in.

    Run with proxy_area off - the route Sentinel-2 still takes - where the bar
    decides the annual area as well as maxKelpCount: every pixel that reaches it
    counts as a whole 9 m2.
    """
    config = build_config(
        "planet",
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
        min_detections=2,
        proxy_area=False,
    )
    result = run(config, OPTIONS)

    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts["B"] == 100
    assert annual_lookup(result.annual)[("B", 2018)] == pytest.approx(100 * 9)


def test_planet_missing_observations_are_rejected(hex_path, tmp_path, planet_dir):
    """Screening cannot be silently skipped when the observation rasters are absent."""
    for path in planet_dir.glob("*observations*"):
        path.unlink()

    config = build_config(
        "planet",
        hex_path,
        tmp_path,
        quarterly_dir=str(planet_dir),
        annual_dir=str(planet_dir),
    )
    with pytest.raises(FileNotFoundError, match="No observation rasters"):
        run(config, OPTIONS)


def test_regional_tiles_are_summed_not_overwritten(tmp_path):
    """A hexagon straddling two tiles gets the total of both, not the last one."""
    directory = tmp_path / "planet"
    detections = np.full((SIZE, SIZE), 5, dtype=np.int16)

    for region, cols in (
        ("North_Coast", slice(0, 10)),
        ("Haida_Gwaii", slice(10, 20)),
    ):
        write_planet_pair(
            directory,
            2018,
            region,
            detections[:, cols],
            detections[:, cols],
            cols,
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

    # 200 present pixels, 5 pixels of tile 1 and 5 of tile 2 per row.
    areas = annual_lookup(result.annual)
    assert areas[("S", 2018)] == pytest.approx(200 * 9)


def _box_from_pixels(row_start, row_stop, col_start, col_stop):
    from shapely.geometry import box

    return box(
        ORIGIN_X + col_start * RES,
        ORIGIN_Y - row_stop * RES,
        ORIGIN_X + col_stop * RES,
        ORIGIN_Y - row_start * RES,
    )


def test_skipping_the_composite_changes_nothing(hex_path, tmp_path, fraction_dir):
    """A run that streams maxKelpCount must match one that writes the composite.

    This is what makes a large regional stack workable: its union grid can span
    a whole coast and cannot be written as a single raster.
    """
    written = s2_config(hex_path, tmp_path / "written", fraction_dir)
    streamed = s2_config(hex_path, tmp_path / "streamed", fraction_dir)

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


def test_auto_skips_the_composite_for_oversized_grids(hex_path, tmp_path, fraction_dir):
    """'auto' must base its decision on the union grid size."""
    import kelp_hexagons.pipeline as pipeline_module

    config = s2_config(hex_path, tmp_path, fraction_dir)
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


# --- Composite sizing and reuse --------------------------------------------


def test_auto_skips_the_composite_for_deep_stacks(hex_path, tmp_path, base_percent):
    """'auto' must also back off when the stack is deep, not just when it is wide.

    mean_composite folds every input into one dask graph, so peak memory tracks
    the number of rasters rather than their size. The real Landsat archive is
    169 quarterly rasters over a 0.5 Gpx grid - small enough to pass the pixel
    ceiling and still large enough to exhaust 31 GB of RAM.
    """
    quarterly = tmp_path / "quarterly"
    annual = tmp_path / "annual"
    annual.mkdir(parents=True, exist_ok=True)
    years = range(2010, 2019)  # 9 years x 4 quarters = 36 rasters
    for year in years:
        for month in (1, 4, 7, 10):
            write_raster(
                quarterly / f"BritishColumbia_LSmerged_{year}-{month:02d}-01.tif",
                base_percent.copy(),
                nodata=-128,
                dtype="int16",
            )

    def landsat(output_dir):
        return build_config(
            "landsat",
            hex_path,
            output_dir,
            quarterly_dir=str(quarterly),
            annual_dir=str(tmp_path / output_dir.name / "annual"),
        )

    streamed = run(
        landsat(tmp_path / "streamed"), RunOptions(block=8, chunk=8, composite="auto")
    )
    assert streamed.mean_raster is None

    # ... and the counts must be exactly what the composite route would give.
    written = run(
        landsat(tmp_path / "written"), RunOptions(block=8, chunk=8, composite="always")
    )
    assert written.mean_raster is not None
    assert dict(
        zip(streamed.max_kelp["GRID_ID"], streamed.max_kelp["maxKelpCount"])
    ) == dict(zip(written.max_kelp["GRID_ID"], written.max_kelp["maxKelpCount"]))
    assert annual_lookup(streamed.annual) == annual_lookup(written.annual)


def test_a_composite_from_another_grid_is_rebuilt(hex_path, tmp_path, landsat_dirs):
    """A leftover composite that does not match the analysis grid must not be reused.

    Nothing downstream can notice the substitution: the wrong raster is read
    happily and simply yields the wrong counts.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    # Same CRS and origin, half the extent - as if the inputs had been swapped
    # for a wider version between runs.
    write_raster(
        config.mean_raster_path,
        np.zeros((SIZE // 2, SIZE // 2), dtype=np.int16),
        nodata=-32768,
        dtype="int16",
    )

    result = run(config, OPTIONS)

    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 40}


def test_an_interrupted_composite_leaves_nothing_to_reuse(tmp_path, monkeypatch):
    """A composite killed mid-write must not survive for the next run to pick up.

    This is what turned an out-of-memory kill into a silent wrong answer: the
    truncated file was fully sized, so it was reused, and the run that followed
    failed with "no hexagon reached the minimum maxKelpCount" instead.
    """
    from rioxarray.raster_array import RasterArray

    from kelp_hexagons import composite
    from kelp_hexagons.grid import Grid

    source = write_raster(
        tmp_path / "source.tif",
        np.ones((SIZE, SIZE), dtype=np.int16),
        nodata=-128,
        dtype="int16",
    )

    def killed(self, path, **kwargs):
        Path(path).write_bytes(b"a partly written raster")
        raise KeyboardInterrupt

    monkeypatch.setattr(RasterArray, "to_raster", killed)

    out_path = tmp_path / "mean_landsat_int.tif"
    with pytest.raises(KeyboardInterrupt):
        composite.mean_composite([source], Grid.union([source]), out_path)

    assert not out_path.exists()
    assert list(tmp_path.glob("*.partial.*")) == []


def test_composite_never_ignores_an_existing_composite(
    hex_path, tmp_path, landsat_dirs
):
    """'never' must stream, not quietly read a composite that happens to be there.

    The flag exists to rescue runs whose last attempt did not finish, which are
    precisely the runs with a half-written composite on disk.
    """
    quarterly, annual = landsat_dirs
    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    # Right grid, wrong contents - what an interrupted write leaves behind.
    write_raster(
        config.mean_raster_path,
        np.full((SIZE, SIZE), -32768, dtype=np.int16),
        nodata=-32768,
        dtype="int16",
    )

    result = run(config, RunOptions(block=8, chunk=8, workers=2, composite="never"))

    assert result.mean_raster is None
    counts = dict(zip(result.max_kelp["GRID_ID"], result.max_kelp["maxKelpCount"]))
    assert counts == {"A": 100, "B": 80, "C": 50, "D": 40}


def test_derived_annual_maxima_are_read_with_their_own_nodata(
    hex_path, tmp_path, base_percent
):
    """Landsat's annual maxima are derived, so the sensor's -128 must not apply.

    max_composite writes int16 with composite.INT_NODATA (-32768). Forcing the
    source sensor's -128 when reading them back leaves that fill looking like
    valid data, and it is summed straight into the kelp area: a hexagon with
    2,000 fill pixels reports -589,816,800 m2 of kelp.
    """
    quarterly = tmp_path / "quarterly"
    annual = tmp_path / "annual"
    annual.mkdir(parents=True, exist_ok=True)

    rows, cols = ZONE_SLICES["A"]
    for year in (2015, 2016):
        for month in (1, 4, 7, 10):
            values = base_percent.copy()
            # Permanently unobserved in every quarter, so the annual maximum is
            # nodata here too - which the real BC-wide rasters are almost
            # everywhere, being masked to the potential kelp area.
            values[rows.start : rows.start + 2, cols] = -128
            write_raster(
                quarterly / f"BritishColumbia_LSmerged_{year}-{month:02d}-01.tif",
                values,
                nodata=-128,
                dtype="int16",
            )

    config = build_config(
        "landsat",
        hex_path,
        tmp_path,
        quarterly_dir=str(quarterly),
        annual_dir=str(annual),
    )
    result = run(config, OPTIONS)

    # A loses its two masked rows: 80 pixels at 50% cover, 9 m2 per unit.
    areas = annual_lookup(result.annual)
    assert areas[("A", 2015)] == pytest.approx(50 * 80 * 9)
    assert areas[("A", 2016)] == pytest.approx(50 * 80 * 9)
    assert all(area is None or area >= 0 for area in areas.values())
