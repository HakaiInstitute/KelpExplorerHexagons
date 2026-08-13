"""Writing hexagon layers, and the field names a shapefile can hold."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from kelp_hexagons.hexagons import DBF_FIELD_LIMIT, shapefile_fields, write_hexagons

ANNUAL = [f"nKelp_Sum_{year}" for year in range(2016, 2025)]


def test_short_names_are_left_alone():
    assert shapefile_fields(["GRID_ID", "geometry", "row_index"]) == {}


def test_annual_columns_keep_their_year():
    """The year is the part that identifies the column, so it survives."""
    renamed = shapefile_fields(["GRID_ID", *ANNUAL])
    assert renamed == {
        f"nKelp_Sum_{year}": f"nKelp_{year}" for year in range(2016, 2025)
    }
    assert len(set(renamed.values())) == len(ANNUAL)
    assert all(len(name) <= DBF_FIELD_LIMIT for name in renamed.values())


def test_names_without_a_year_are_truncated():
    assert shapefile_fields(["maxKelpCount"]) == {"maxKelpCount": "maxKelpCou"}


def test_collisions_are_numbered_apart():
    """Two long names that truncate alike still get one field each."""
    renamed = shapefile_fields(["maxKelpCountEver", "maxKelpCountPeak"])
    assert len(set(renamed.values())) == 2
    assert all(len(name) <= DBF_FIELD_LIMIT for name in renamed.values())


def test_a_short_name_is_not_stolen_by_a_shortened_one():
    """An existing ``nKelp_2016`` must keep it; the long one moves aside."""
    renamed = shapefile_fields(["nKelp_2016", "nKelp_Sum_2016"])
    assert renamed["nKelp_Sum_2016"] != "nKelp_2016"
    assert len(renamed["nKelp_Sum_2016"]) <= DBF_FIELD_LIMIT


def frame():
    return gpd.GeoDataFrame(
        {"GRID_ID": ["A"], "maxKelpCount": [7], **{name: [1.0] for name in ANNUAL}},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:3005",
    )


def test_shapefile_output_carries_the_years(tmp_path, caplog):
    path = write_hexagons(frame(), tmp_path / "hex.shp")

    written = gpd.read_file(path)
    for year in range(2016, 2025):
        assert f"nKelp_{year}" in written.columns
    assert "GRID_ID" in written.columns
    assert "The other output formats keep the full names." in caplog.text


@pytest.mark.parametrize("suffix", [".gpkg", ".geojson", ".fgb"])
def test_other_formats_keep_the_full_names(tmp_path, suffix):
    path = write_hexagons(frame(), tmp_path / f"hex{suffix}")

    written = gpd.read_file(path)
    assert "nKelp_Sum_2016" in written.columns
    assert "maxKelpCount" in written.columns
