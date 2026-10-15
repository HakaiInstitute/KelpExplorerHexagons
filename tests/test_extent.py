"""Kelp extent polygons, against synthetic Planet-style detection rasters."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from conftest import ORIGIN_X, ORIGIN_Y, RES, SIZE, write_raster

from kelp_hexagons.cli import main
from kelp_hexagons.config import load_config
from kelp_hexagons.extent import ExtentOptions, build_extent, extent_path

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


def test_sensors_without_detection_counts_are_refused(tmp_path):
    config = load_config("landsat", None, overrides={"base_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="presence_from_detections"):
        build_extent(config)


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
