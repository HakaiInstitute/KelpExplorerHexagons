"""File-name parsing and raster discovery."""

import pytest

from kelp_hexagons.rasters import (
    extract_year,
    extract_year_quarter,
    group_by_year,
    label_by_quarter,
    list_rasters,
    pair_observations,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("BritishColumbia_LSmerged_2015_annual.tif", 2015),
        ("BC_Planet_2018_fraction_region1.tif", 2018),
        ("S2_frequency_2020_v1.tif", 2020),
        ("kelp-2019-annual.tif", 2019),  # no underscores: regex fallback
        ("BritishColumbia_LSmerged_2015-07-01.tif", 2015),
        ("no_digits_here.tif", None),
    ],
)
def test_extract_year(name, expected):
    assert extract_year(name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("BritishColumbia_LSmerged_2015-01-01.tif", (2015, "Q1")),
        ("BritishColumbia_LSmerged_2015-04-01.tif", (2015, "Q2")),
        ("BritishColumbia_LSmerged_2015-07-01.tif", (2015, "Q3")),
        ("BritishColumbia_LSmerged_2015-10-01.tif", (2015, "Q4")),
        ("BritishColumbia_LSmerged_2015-05-01.tif", None),  # not a quarter start
        ("BritishColumbia_LSmerged_2015.tif", None),
    ],
)
def test_extract_year_quarter(name, expected):
    assert extract_year_quarter(name) == expected


def test_list_rasters_filters_and_sorts(tmp_path):
    for name in (
        "b_fraction.tif",
        "a_fraction.tif",
        "c_frequency.tif",
        "notes.txt",
        "d_fraction.TIF",
    ):
        (tmp_path / name).touch()

    assert [p.name for p in list_rasters(tmp_path)] == [
        "a_fraction.tif",
        "b_fraction.tif",
        "c_frequency.tif",
        "d_fraction.TIF",
    ]
    assert [p.name for p in list_rasters(tmp_path, "*fraction*")] == [
        "a_fraction.tif",
        "b_fraction.tif",
        "d_fraction.TIF",
    ]


def test_list_rasters_drops_years_before_the_first(tmp_path):
    for name in (
        "BritishColumbia_LSmerged_1983-10-01.tif",
        "BritishColumbia_LSmerged_1984-01-01.tif",
        "BritishColumbia_LSmerged_1985-07-01.tif",
        "undated.tif",
    ):
        (tmp_path / name).touch()

    assert [p.name for p in list_rasters(tmp_path, first_year=1984)] == [
        "BritishColumbia_LSmerged_1984-01-01.tif",
        "BritishColumbia_LSmerged_1985-07-01.tif",
        "undated.tif",
    ]


def test_list_rasters_rejects_a_missing_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        list_rasters(tmp_path / "nope")


def test_group_by_year_skips_unparseable_names(tmp_path):
    names = [
        "x_LSmerged_2015-01-01.tif",
        "x_LSmerged_2015-07-01.tif",
        "x_LSmerged_2016-01-01.tif",
        "x_LSmerged_unknown.tif",
    ]
    for name in names:
        (tmp_path / name).touch()

    grouped = group_by_year(label_by_quarter(list_rasters(tmp_path)))
    assert {year: len(refs) for year, refs in grouped.items()} == {2015: 2, 2016: 1}
    assert [ref.quarter for ref in grouped[2015]] == ["Q1", "Q3"]


def test_detections_pair_with_the_observations_of_the_same_region_and_year(tmp_path):
    names = {
        kind: [
            tmp_path / f"{year}q3_{region}_{kind}_cog.tif"
            for year in (2023, 2024)
            for region in ("North_Coast", "Haida_Gwaii")
        ]
        for kind in ("kelp_detections", "observations")
    }
    pairs = pair_observations(names["kelp_detections"], names["observations"][::-1])
    assert pairs == dict(zip(names["kelp_detections"], names["observations"]))


def test_a_detections_raster_without_observations_is_an_error(tmp_path):
    detections = [tmp_path / "2024q3_Salish_Sea_kelp_detections_cog.tif"]
    observations = [tmp_path / "2024q3_North_Coast_observations_cog.tif"]
    with pytest.raises(FileNotFoundError, match="2024q3_Salish_Sea"):
        pair_observations(detections, observations)
