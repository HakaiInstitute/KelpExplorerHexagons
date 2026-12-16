"""Sensor configuration: defaults, TOML resolution and override precedence."""

from pathlib import Path

import pytest

from kelp_hexagons.config import (
    hex_size_from_name,
    load_config,
    load_paths,
    sensor_names,
)

TOML = """
[defaults]
hex_dir = "layers"
output_dir = "results"
ksa_file = "search_area.fgb"

[sensors.landsat]
base_dir = "rasters/landsat"

[sensors.s2]
base_dir = "rasters/s2"

[sensors.planet]
base_dir = "rasters/planet"
"""

#: The config the pipeline actually ships with, as opposed to the fixture above.
SHIPPED_CONFIG = Path(__file__).resolve().parents[1] / "sensors.toml"


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "sensors.toml"
    path.write_text(TOML)
    return path


def test_all_sensors_from_the_notebook_are_supported():
    assert set(sensor_names()) == {"landsat", "s2", "planet"}


def test_landsat_paths_follow_the_notebook_layout(config_file, tmp_path):
    config = load_config("landsat", config_file)
    assert config.quarterly_dir == tmp_path / "rasters/landsat/LSMerged_Quarterly"
    assert config.annual_dir == tmp_path / "rasters/landsat/Annual_Max"
    assert config.hex_path == tmp_path / "layers/BC_Hex_10km2_PotentialKelpArea.fgb"
    assert config.output_dir == tmp_path / "results"
    assert config.px_scaling_factor == 9
    assert config.force_nodata == -128
    assert config.quarterly_pass_fail is True
    assert config.derive_annual_max is True


def test_s2_reads_the_v5_products_the_way_planet_does(config_file, tmp_path):
    """From v3 on, S2 ships detections, observations and fractional cover.

    One q3 composite per year, so the annual rasters are the quarterly ones.
    """
    config = load_config("s2", config_file)
    assert config.quarterly_dir == tmp_path / "rasters/s2/v5"
    assert config.annual_dir == tmp_path / "rasters/s2/v5"
    assert config.observations_dir == tmp_path / "rasters/s2/v5"
    assert config.hex_path.name == "BC_Hex_5km2_PotentialKelpArea.fgb"
    assert config.file_pattern == "*detections*"
    assert config.observations_pattern == "*observations*"
    assert config.presence_from_detections is True
    assert config.px_scaling_factor == 100  # 10 m pixel, whole pixels of area
    assert config.composite_scale == 1.0  # counts, not fractions
    assert config.quarterly_pass_fail is False


def test_the_older_s2_frequency_layout_is_still_configurable(tmp_path):
    """v1/v2 averaged *frequency* rasters into a composite; config can say so."""
    path = tmp_path / "sensors.toml"
    path.write_text(
        "[sensors.s2]\n"
        'base_dir = "rasters/s2"\n'
        'quarterly_dir = "rasters/s2/v1"\n'
        'annual_dir = "rasters/s2_annual"\n'
        'file_pattern = "*frequency*"\n'
        "presence_from_detections = false\n"
        "composite_scale = 100.0\n"
    )
    config = load_config("s2", path)
    assert config.quarterly_dir == tmp_path / "rasters/s2/v1"
    assert config.annual_dir == tmp_path / "rasters/s2_annual"
    assert config.file_pattern == "*frequency*"
    assert config.presence_from_detections is False
    assert config.observations_dir is None


def test_planet_reuses_the_base_dir_for_both_stages(config_file, tmp_path):
    config = load_config("planet", config_file)
    assert config.quarterly_dir == tmp_path / "rasters/planet"
    assert config.annual_dir == tmp_path / "rasters/planet"
    assert config.hex_path.name == "BC_Hex_1km2_PotentialKelpArea.fgb"
    assert config.file_pattern == "*detections*"
    assert config.px_scaling_factor == 9


def test_planet_reads_detections_and_observations(config_file, tmp_path):
    config = load_config("planet", config_file)
    assert config.presence_from_detections is True
    assert config.observations_dir == tmp_path / "rasters/planet"
    assert config.observations_pattern == "*observations*"
    assert config.min_detections == 3
    assert config.min_observations == 3


def test_planet_reports_proxy_area_and_s2_does_not_yet(config_file):
    assert load_config("planet", config_file).proxy_area is True
    assert load_config("s2", config_file).proxy_area is False
    assert load_config("landsat", config_file).proxy_area is False
    s2 = load_config("s2", config_file, overrides={"proxy_area": True})
    assert s2.proxy_area is True


def test_proxy_area_needs_detection_rasters(config_file):
    with pytest.raises(ValueError, match="presence_from_detections"):
        load_config(
            "s2",
            config_file,
            overrides={"proxy_area": True, "presence_from_detections": False},
        )


def test_first_year_defaults_to_every_year(config_file):
    assert load_config("planet", config_file).first_year is None
    config = load_config("planet", config_file, overrides={"first_year": "1984"})
    assert config.first_year == 1984


def test_planet_thresholds_can_be_overridden(config_file):
    config = load_config("planet", config_file, overrides={"min_detections": 5})
    assert config.min_detections == 5
    assert config.min_observations == 3


#: Pixel size in metres per sensor, which with the hexagon size fixes the floor.
PIXEL_METRES = {"landsat": 30.0, "s2": 10.0, "planet": 3.0}

#: The floor each shipped sensor works out for the grid it is pointed at.
SHIPPED_FLOORS = {"landsat": 75, "s2": 135, "planet": 750}


def test_the_shipped_floors_are_the_notebook_share_of_each_grid():
    """0.675% of each sensor's own grid: 75 Landsat, 135 S2, 750 Planet.

    75 px of the 11,111 in a 10 km2 hexagon at 30 m is where the figure comes
    from; the same share of 20,000 px (S2 2 km2 / 10 m) is 135, and of 111,111
    px (Planet 1 km2 / 3 m) is 750. Read off each sensor's *own* hex_file, so
    the arithmetic is checked rather than the constants being restated - and
    a change to a shipped hex_file has to update these numbers with it.
    """
    for sensor, pixel_m in PIXEL_METRES.items():
        config = load_config(sensor, SHIPPED_CONFIG)
        assert config.min_max_kelp_count is None, f"{sensor} pins a pixel count"
        area_km2 = _hexagon_area_km2(config.hex_path)
        floor = config.kelp_count_floor(area_km2, pixel_m**2)
        assert floor == SHIPPED_FLOORS[sensor], (
            f"{sensor}: {config.hex_path.name} holds "
            f"{area_km2 * 1e6 / pixel_m**2:.0f} pixels, so the "
            f"{config.min_kelp_fraction:.5g} share is {floor}"
        )


def test_the_floor_follows_the_hexagon_size(config_file):
    """The point of holding a share: one sensor, several grids, one strictness."""
    config = load_config("s2", config_file)
    assert config.kelp_count_floor(1, 100) == 68  # 10,000 px at 10 m -> 67.5
    assert config.kelp_count_floor(5, 100) == 338  # 50,000 px -> 337.5
    assert config.kelp_count_floor(10, 100) == 675


def test_the_floor_follows_the_pixel_size(config_file):
    """The same hexagon holds nine times the pixels at 10 m that it does at 30 m."""
    config = load_config("landsat", config_file)
    assert config.kelp_count_floor(10, 30**2) == 75
    assert config.kelp_count_floor(10, 10**2) == 675
    assert config.kelp_count_floor(10, 3**2) == 7500


def test_a_hexagon_measured_a_hair_over_does_not_cost_a_pixel(config_file):
    """Measured areas land on 10.000000000000007 km2, not 10."""
    config = load_config("landsat", config_file)
    assert config.kelp_count_floor(10.000000000000007, 30**2) == 75


def test_the_share_itself_can_be_changed(tmp_path):
    path = tmp_path / "sensors.toml"
    path.write_text(
        '[defaults]\nmin_kelp_fraction = 0.01\n\n[sensors.landsat]\nbase_dir = "r"\n'
    )
    config = load_config("landsat", path)
    assert config.min_kelp_fraction == 0.01
    assert config.kelp_count_floor(10, 30**2) == 112  # 11,111 px -> 111.1


def _hexagon_area_km2(hex_path: Path) -> float:
    """The hexagon size the shipped layer is named for, e.g. 5.0 for a 5 km2 grid."""
    size = hex_size_from_name(hex_path)
    assert size is not None, f"{hex_path.name} does not say what size its hexagons are"
    return size


def test_hex_file_is_configurable_per_sensor(tmp_path):
    """The layer a sensor aggregates into comes from its own table."""
    path = tmp_path / "sensors.toml"
    path.write_text(
        '[defaults]\nhex_dir = "layers"\n\n'
        "[sensors.landsat]\n"
        'base_dir = "rasters/landsat"\n'
        'hex_file = "BC_Hex_2km2_PotentialKelpArea.fgb"\n'
        "min_max_kelp_count = 15\n"
    )
    config = load_config("landsat", path)
    assert config.hex_path == tmp_path / "layers/BC_Hex_2km2_PotentialKelpArea.fgb"


def test_a_shared_hex_file_applies_to_every_sensor(config_file, tmp_path):
    """``hex_file`` in [defaults] points the whole pipeline at one layer."""
    config_file.write_text(
        TOML.replace("[defaults]", '[defaults]\nhex_file = "one_grid.fgb"')
    )
    for sensor in sensor_names():
        assert load_config(sensor, config_file).hex_path.name == "one_grid.fgb"


def test_a_sensor_hex_file_beats_the_shared_one(config_file):
    config_file.write_text(
        TOML.replace("[defaults]", '[defaults]\nhex_file = "shared.fgb"').replace(
            "[sensors.s2]", '[sensors.s2]\nhex_file = "s2_only.fgb"'
        )
    )
    assert load_config("s2", config_file).hex_path.name == "s2_only.fgb"
    assert load_config("landsat", config_file).hex_path.name == "shared.fgb"


def test_an_absolute_hex_file_ignores_hex_dir(config_file):
    config = load_config(
        "landsat", config_file, overrides={"hex_file": "/elsewhere/grid.fgb"}
    )
    assert str(config.hex_path) == "/elsewhere/grid.fgb"


def test_hex_file_overrides_beat_the_toml(config_file, tmp_path):
    config = load_config("s2", config_file, overrides={"hex_file": "cli.fgb"})
    assert config.hex_path == tmp_path / "layers/cli.fgb"


def test_hex_dir_overrides_beat_the_toml(config_file, tmp_path):
    """Moving the directory keeps whichever layer name the sensor already had."""
    config = load_config("s2", config_file, overrides={"hex_dir": "/mnt/grids"})
    assert str(config.hex_path) == "/mnt/grids/BC_Hex_5km2_PotentialKelpArea.fgb"


def test_hex_dir_and_hex_file_can_be_overridden_together(config_file):
    config = load_config(
        "s2", config_file, overrides={"hex_dir": "/mnt/grids", "hex_file": "cli.fgb"}
    )
    assert str(config.hex_path) == "/mnt/grids/cli.fgb"


def test_shipped_config_names_hexagon_layers_that_exist():
    """Every sensor in sensors.toml points at a layer that is actually in data/.

    The hexagon file is settable per sensor, which makes a typo a run that dies
    on its first read; checking the shipped file keeps the defaults honest.
    """
    for sensor in sensor_names():
        hex_path = load_config(sensor, SHIPPED_CONFIG).hex_path
        assert hex_path.exists(), f"{sensor} points at a missing layer: {hex_path}"


def test_shipped_config_names_a_search_area_that_exists():
    assert load_paths(SHIPPED_CONFIG).ksa_path.exists()


def test_shared_paths_come_from_the_defaults_table(config_file, tmp_path):
    paths = load_paths(config_file)
    assert paths.hex_dir == tmp_path / "layers"
    assert paths.output_dir == tmp_path / "results"
    assert paths.ksa_path == tmp_path / "layers/search_area.fgb"
    assert paths.hex_path("grid.fgb") == tmp_path / "layers/grid.fgb"


def test_shared_paths_fall_back_to_the_builtin_layout(tmp_path, monkeypatch):
    """No config file means the layout the repo ships with, under the cwd."""
    monkeypatch.chdir(tmp_path)
    paths = load_paths(None)
    assert paths.hex_dir == tmp_path / "data"
    assert paths.output_dir == tmp_path / "outputs"
    assert paths.ksa_path == tmp_path / "data/ksa.fgb"


def test_shared_paths_can_be_read_for_one_sensor(config_file, tmp_path):
    """A sensor's table overrides the shared values here as it does elsewhere."""
    config_file.write_text(
        TOML.replace("[sensors.planet]", '[sensors.planet]\nhex_dir = "planet_layers"')
    )
    assert load_paths(config_file).hex_dir == tmp_path / "layers"
    assert (
        load_paths(config_file, sensor="planet").hex_dir == tmp_path / "planet_layers"
    )


def test_an_exact_floor_can_still_be_pinned(config_file):
    """A count named outright wins; the pipeline says so in the log and moves on."""
    config = load_config("planet", config_file, overrides={"min_max_kelp_count": 500})
    assert config.min_max_kelp_count == 500


def test_landsat_does_not_use_detections(config_file):
    config = load_config("landsat", config_file)
    assert config.presence_from_detections is False
    assert config.observations_dir is None


def test_overrides_beat_the_toml(config_file, tmp_path):
    config = load_config(
        "landsat", config_file, overrides={"quarterly_dir": "/elsewhere/quarterly"}
    )
    assert str(config.quarterly_dir) == "/elsewhere/quarterly"
    assert config.annual_dir == tmp_path / "rasters/landsat/Annual_Max"


def test_none_overrides_are_ignored(config_file, tmp_path):
    config = load_config("landsat", config_file, overrides={"quarterly_dir": None})
    assert config.quarterly_dir == tmp_path / "rasters/landsat/LSMerged_Quarterly"


def test_a_sensor_without_any_raster_location_is_rejected(tmp_path):
    """The subdir conventions need a base_dir to hang off."""
    path = tmp_path / "partial.toml"
    path.write_text('[sensors.s2]\nhex_file = "grid.fgb"\n')
    with pytest.raises(ValueError, match="annual_dir is not configured"):
        load_config("s2", path)


def test_unknown_sensor_is_rejected():
    with pytest.raises(ValueError, match="Unknown sensor"):
        load_config("modis", None)


def test_missing_config_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config("landsat", tmp_path / "absent.toml")


def test_output_paths_are_named_per_sensor_and_hexagon_size(config_file):
    config = load_config("planet", config_file)
    assert config.output_stem == "Planet_Kelp_1km2Hex"
    assert config.output_vector_path(".gpkg").name == "Planet_Kelp_1km2Hex.gpkg"
    assert config.annual_csv.name == "Planet_Kelp_1km2Hex_annual_filtered.csv"
    assert config.pass_fail_csv.name == "Planet_Kelp_1km2Hex_yearly_pass_fail.csv"
    assert config.max_kelp_csv.name == "Planet_Kelp_1km2Hex_max_kelp_count.csv"


def test_the_mean_composite_is_not_named_for_the_hexagons(config_file):
    """It is a reduction over the rasters; labelling it would rebuild it per grid."""
    assert load_config("planet", config_file).mean_raster_path.name == (
        "mean_planet_int.tif"
    )


def test_the_hexagon_size_is_read_off_the_layer_name(config_file):
    for sensor, expected in [("landsat", "10km2Hex"), ("planet", "1km2Hex")]:
        assert load_config(sensor, config_file).hex_label == expected


def test_a_fractional_hexagon_size_survives_the_label(config_file):
    config = load_config(
        "landsat", config_file, overrides={"hex_file": "BC_Hex_0.5km2_Area.fgb"}
    )
    assert config.output_stem == "Landsat_Kelp_0.5km2Hex"


def test_an_underscore_can_stand_in_for_the_decimal_point(config_file):
    """BC_Hex_0_5km2 is a 0.5 km2 grid, not a 5 km2 one."""
    config = load_config(
        "planet",
        config_file,
        overrides={"hex_file": "BC_Hex_0_5km2_PotentialKelpArea.fgb"},
    )
    assert config.output_stem == "Planet_Kelp_0.5km2Hex"


def test_a_layer_named_some_other_way_has_no_label_yet(config_file):
    """The pipeline measures it from the geometry instead; see test_pipeline."""
    config = load_config("s2", config_file, overrides={"hex_file": "my_grid.fgb"})
    assert config.hex_label is None
    assert config.output_stem == "S2_Kelp"


def test_the_hexagon_label_can_be_set_outright(config_file):
    config = load_config("s2", config_file, overrides={"hex_label": "custom"})
    assert config.output_vector_path(".gpkg").name == "S2_Kelp_custom.gpkg"
