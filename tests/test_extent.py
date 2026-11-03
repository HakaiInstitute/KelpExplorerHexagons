"""Kelp extent polygons, against synthetic Planet-style detection rasters."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from conftest import ORIGIN_X, ORIGIN_Y, RES, SIZE, write_raster

from kelp_hexagons import composite, rasters
from kelp_hexagons.cli import main
from kelp_hexagons.config import load_config
from kelp_hexagons.extent import ExtentOptions, build_extent, extent_path
from kelp_hexagons.grid import Grid

PIXEL_M2 = RES * RES


def write_detections(
    directory: Path, year: int, region: str, values: np.ndarray, col0: float = 0
) -> Path:
    """One region-year, named like ``2024q3_North_Coast_kelp_detections_cog.tif``."""
    transform = Affine(RES, 0.0, ORIGIN_X + col0 * RES, 0.0, -RES, ORIGIN_Y)
    return write_raster(
        directory / f"{year}q3_{region}_kelp_detections_cog.tif",
        values,
        nodata=0,
        dtype="uint16",
        transform=transform,
    )


def planet(tmp_path: Path, directory: Path, **overrides):
    return load_config(
        "planet",
        None,
        overrides={
            "base_dir": str(directory),
            "output_dir": str(tmp_path / "outputs"),
            **overrides,
        },
    )


@pytest.fixture
def two_years(tmp_path) -> Path:
    """A bed in 2018, another in 2019, and pixels that never reach the bar.

    2018: 2 x 3 px at 3 detections (exactly the bar) in the top-left corner
    2019: 3 x 3 px at 5 detections lower down; the 2018 bed is seen only twice
    """
    directory = tmp_path / "planet"
    first = np.zeros((SIZE, SIZE), dtype=np.uint16)
    first[0:2, 0:3] = 3
    first[10:12, 10:12] = 2  # never enough
    second = np.zeros((SIZE, SIZE), dtype=np.uint16)
    second[0:2, 0:3] = 2
    second[6:9, 4:7] = 5
    write_detections(directory, 2018, "North_Coast", first)
    write_detections(directory, 2019, "North_Coast", second)
    return directory


def test_the_extent_is_kelp_in_any_year(tmp_path, two_years):
    frame = build_extent(planet(tmp_path, two_years), ExtentOptions(workers=1))

    assert list(frame.columns) == ["geometry", "area_m2"]
    assert sorted(frame["area_m2"]) == [6 * PIXEL_M2, 9 * PIXEL_M2]
    assert frame.crs.to_epsg() == 3005


def test_the_annual_extent_has_a_layer_per_year(tmp_path, two_years):
    frame = build_extent(
        planet(tmp_path, two_years), ExtentOptions(annual=True, workers=1)
    )

    assert list(frame.columns) == ["year", "geometry", "area_m2"]
    by_year = frame.groupby("year")["area_m2"].sum().to_dict()
    assert by_year == {2018: 6 * PIXEL_M2, 2019: 9 * PIXEL_M2}


def test_the_detection_bar_is_configurable(tmp_path, two_years):
    """At two detections the 2 x 2 bed and the 2019 sighting of the first count."""
    config = planet(tmp_path, two_years, min_detections=2)
    frame = build_extent(config, ExtentOptions(annual=True, workers=1))

    by_year = frame.groupby("year")["area_m2"].sum().to_dict()
    assert by_year == {2018: 10 * PIXEL_M2, 2019: 15 * PIXEL_M2}


def test_years_before_the_first_are_left_out(tmp_path, two_years):
    config = planet(tmp_path, two_years, first_year=2019)
    frame = build_extent(config, ExtentOptions(annual=True, workers=1))

    assert frame.groupby("year")["area_m2"].sum().to_dict() == {2019: 9 * PIXEL_M2}


def test_a_bed_across_tile_seams_comes_out_whole(tmp_path):
    """Traced in 4 px tiles, a 10 x 10 bed spans nine of them and is one polygon."""
    directory = tmp_path / "planet"
    values = np.zeros((SIZE, SIZE), dtype=np.uint16)
    values[3:13, 3:13] = 4
    values[7, 7] = 0  # a hole, which has to survive the union
    write_detections(directory, 2020, "Salish_Sea", values)

    frame = build_extent(planet(tmp_path, directory), ExtentOptions(tile=4, workers=2))

    assert len(frame) == 1
    assert frame["area_m2"].iloc[0] == 99 * PIXEL_M2
    assert len(frame.geometry.iloc[0].interiors) == 1


def test_overlapping_regions_are_ored_not_double_counted(tmp_path):
    """Two regions both see the same bed where they overlap, a fraction of a pixel apart."""
    directory = tmp_path / "planet"
    west = np.zeros((SIZE, 12), dtype=np.uint16)
    west[4:8, 6:12] = 3
    # Shifted 0.3 px east, which nearest-neighbour snapping takes back out.
    east = np.zeros((SIZE, 12), dtype=np.uint16)
    east[4:8, 0:6] = 3
    write_detections(directory, 2021, "Central_Coast", west)
    write_detections(directory, 2021, "North_Coast", east, col0=8.3)

    frame = build_extent(planet(tmp_path, directory), ExtentOptions(workers=1))

    # columns 6-13 of the west raster's grid: 6 from the west, 2 more from the east
    assert len(frame) == 1
    assert frame["area_m2"].iloc[0] == 4 * 8 * PIXEL_M2


def test_writes_geoparquet_to_the_output_dir(tmp_path, two_years):
    config = planet(tmp_path, two_years)
    build_extent(config, ExtentOptions(workers=1))
    build_extent(config, ExtentOptions(annual=True, workers=1))

    plain = gpd.read_parquet(tmp_path / "outputs/Planet_Kelp_Extent.parquet")
    annual = gpd.read_parquet(tmp_path / "outputs/Planet_Kelp_Extent_Annual.parquet")
    assert extent_path(config) == tmp_path / "outputs/Planet_Kelp_Extent.parquet"
    assert len(plain) == 2
    assert sorted(annual["year"].unique()) == [2018, 2019]


def test_no_kelp_still_writes_an_empty_layer(tmp_path):
    directory = tmp_path / "planet"
    write_detections(directory, 2022, "Haida_Gwaii", np.ones((SIZE, SIZE), "uint16"))

    frame = build_extent(
        planet(tmp_path, directory), ExtentOptions(annual=True, workers=1)
    )

    assert frame.empty
    written = gpd.read_parquet(tmp_path / "outputs/Planet_Kelp_Extent_Annual.parquet")
    assert list(written.columns) == ["year", "geometry", "area_m2"]


# --- Landsat and Sentinel-2 ----------------------------------------------


def write_landsat_quarter(directory: Path, date: str, values: np.ndarray) -> Path:
    """Percent cover, named like ``BritishColumbia_LSmerged_2018-07-01.tif``."""
    return write_raster(
        directory / f"BritishColumbia_LSmerged_{date}.tif",
        values,
        nodata=-128,
        dtype="float32",
    )


@pytest.fixture
def landsat_quarters(tmp_path) -> Path:
    """Two years of quarters, with kelp in some quarters and not others.

    2018 Q1: 2 x 2 px at 40% -> kelp in 2018, though Q3 is bare there
    2018 Q3: 1 x 3 px at 0.5% -> under 1%, truncated away like the annual max
    2019 Q2: 3 x 3 px at 1%   -> kelp in 2019
    2019 Q3: nodata over a block that is never kelp
    """
    directory = tmp_path / "landsat"
    bare = np.zeros((SIZE, SIZE), dtype=np.float32)

    q1 = bare.copy()
    q1[0:2, 0:2] = 40
    q3 = bare.copy()
    q3[10, 0:3] = 0.5
    write_landsat_quarter(directory, "2018-01-01", q1)
    write_landsat_quarter(directory, "2018-07-01", q3)

    q2 = bare.copy()
    q2[5:8, 5:8] = 1
    gap = bare.copy()
    gap[15:20, 15:20] = -128
    write_landsat_quarter(directory, "2019-04-01", q2)
    write_landsat_quarter(directory, "2019-07-01", gap)
    return directory


def landsat(tmp_path: Path, directory: Path):
    return load_config(
        "landsat",
        None,
        overrides={
            "quarterly_dir": str(directory),
            # never read: the extent works from the quarters, not annual maxima
            "annual_dir": str(tmp_path / "no_such_annual_dir"),
            "output_dir": str(tmp_path / "outputs"),
        },
    )


def test_landsat_kelp_is_any_quarter_with_cover(tmp_path, landsat_quarters):
    config = landsat(tmp_path, landsat_quarters)
    annual = build_extent(config, ExtentOptions(annual=True, workers=1))
    extent = build_extent(config, ExtentOptions(workers=1))

    by_year = annual.groupby("year")["area_m2"].sum().to_dict()
    assert by_year == {2018: 4 * PIXEL_M2, 2019: 9 * PIXEL_M2}
    # the default layer is the union of the annual one
    assert extent["area_m2"].sum() == 13 * PIXEL_M2
    assert extent_path(config) == tmp_path / "outputs/Landsat_Kelp_Extent.parquet"


def test_landsat_years_match_the_derived_annual_maxima(tmp_path, landsat_quarters):
    """Per year, the extent covers the pixels the hexagon run's annual max shows."""
    config = landsat(tmp_path, landsat_quarters)
    annual = build_extent(config, ExtentOptions(annual=True, workers=1))

    quarters = rasters.label_by_quarter(rasters.list_rasters(landsat_quarters))
    for year, refs in rasters.group_by_year(quarters).items():
        paths = [ref.path for ref in refs]
        out = composite.max_composite(
            paths, Grid.union(paths), tmp_path / f"max_{year}.tif", force_nodata=-128
        )
        with rasterio.open(out) as src:
            maximum = src.read(1)
            kelp_pixels = int(((maximum > 0) & (maximum != src.nodata)).sum())
        traced = annual.loc[annual["year"] == year, "area_m2"].sum() / PIXEL_M2
        assert traced == kelp_pixels


def test_s2_south_up_rasters_land_the_right_way_up(tmp_path):
    """The SKeMa v5+ products are stored south-up; the polygons must not flip."""
    directory = tmp_path / "s2"
    values = np.zeros((SIZE, SIZE), dtype=np.uint16)
    values[0:2, 0:4] = 6  # the first rows of a south-up raster are its south edge
    south_up = Affine(RES, 0.0, ORIGIN_X, 0.0, RES, ORIGIN_Y - SIZE * RES)
    write_raster(
        directory / "2024q3_BC_s2l2a_kelp_detections_cog.tif",
        values,
        nodata=0,
        dtype="uint16",
        transform=south_up,
    )
    config = load_config(
        "s2",
        None,
        overrides={"base_dir": str(directory), "annual_dir": str(directory)},
    )

    frame = build_extent(
        config, ExtentOptions(output=tmp_path / "s2.parquet", workers=1)
    )

    assert frame["area_m2"].sum() == 8 * PIXEL_M2
    left, bottom, right, top = frame.total_bounds
    assert (left, bottom) == (ORIGIN_X, ORIGIN_Y - SIZE * RES)
    assert (right, top) == (ORIGIN_X + 4 * RES, ORIGIN_Y - (SIZE - 2) * RES)


def test_the_older_s2_cover_layout_counts_any_cover(tmp_path):
    """v1/v2 *frequency* rasters: any positive cover is summed, so it is kelp."""
    directory = tmp_path / "s2"
    values = np.zeros((SIZE, SIZE), dtype=np.float32)
    values[2:4, 2:4] = 0.05
    write_raster(
        directory / "2020_BC_kelp_frequency.tif", values, nodata=-1, dtype="float32"
    )
    config = load_config(
        "s2",
        None,
        overrides={
            "base_dir": str(directory),
            "annual_dir": str(directory),
            "file_pattern": "*frequency*",
            "presence_from_detections": False,
        },
    )

    frame = build_extent(
        config, ExtentOptions(annual=True, output=tmp_path / "s2.parquet", workers=1)
    )
    assert frame.groupby("year")["area_m2"].sum().to_dict() == {2020: 4 * PIXEL_M2}


def test_cli_writes_the_any_year_extent_by_default(tmp_path, two_years):
    args = ["extent", "--sensor", "planet", "--config", str(tmp_path / "none.toml")]
    with pytest.raises(FileNotFoundError):
        main(args)

    common = [
        "extent",
        "--sensor",
        "planet",
        "--base-dir",
        str(two_years),
        "--output-dir",
        str(tmp_path / "out"),
        "--workers",
        "1",
    ]
    assert main(common) == 0
    assert (tmp_path / "out/Planet_Kelp_Extent.parquet").exists()
    assert not (tmp_path / "out/Planet_Kelp_Extent_Annual.parquet").exists()

    assert main([*common, "--annual"]) == 0
    annual = gpd.read_parquet(tmp_path / "out/Planet_Kelp_Extent_Annual.parquet")
    assert "year" in annual.columns

    assert main([*common, "-o", str(tmp_path / "elsewhere.parquet")]) == 0
    assert (tmp_path / "elsewhere.parquet").exists()
