"""Sensor configuration: defaults, TOML resolution and override precedence."""

import re
from pathlib import Path

import pytest

from kelp_hexagons.config import load_config, load_paths, sensor_names

TOML = """
[defaults]
hex_dir = "layers"
output_dir = "results"
ksa_file = "search_area.fgb"

[sensors.landsat]
base_dir = "rasters/landsat"
min_max_kelp_count = 75

[sensors.s2]
base_dir = "rasters/s2"
annual_dir = "rasters/s2_annual"
min_max_kelp_count = 270

[sensors.planet]
base_dir = "rasters/planet"
min_max_kelp_count = 750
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


def test_s2_uses_its_own_subdir_and_explicit_annual_dir(config_file, tmp_path):
    config = load_config("s2", config_file)
    assert config.quarterly_dir == tmp_path / "rasters/s2/v1"
    assert config.annual_dir == tmp_path / "rasters/s2_annual"
    assert config.hex_path.name == "BC_Hex_5km2_PotentialKelpArea.fgb"
    assert config.file_pattern == "*frequency*"
    assert config.px_scaling_factor == 100
    assert config.composite_scale == 100.0
    assert config.quarterly_pass_fail is False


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


def test_planet_thresholds_can_be_overridden(config_file):
    config = load_config("planet", config_file, overrides={"min_detections": 5})
    assert config.min_detections == 5
    assert config.min_observations == 3


#: Pixel size in metres per sensor, which with the hexagon size fixes the floor.
PIXEL_METRES = {"landsat": 30.0, "s2": 10.0, "planet": 3.0}

#: The fraction of a hexagon that has to be "ever kelp" for it to be eligible.
GOOD_FRACTION = 0.00675


def test_shipped_config_scales_the_floor_with_pixel_and_hexagon_size():
    """Every sensor in sensors.toml keeps hexagons holding the same 0.675%.

    75 px of 11,111 (Landsat 10 km2 / 30 m) is 0.675%; the same fraction of
    50,000 px (S2 5 km2 / 10 m) is 338 and of 111,111 px (Planet 1 km2 / 3 m)
    is 750. Derived from each sensor's *own* hex_file rather than hardcoded, so
    that repointing a sensor at another grid without revisiting its floor fails
    here instead of silently loosening the filter - which is exactly what
    happened when s2 moved from the 4 km2 layer to the 5 km2 one.
    """
    for sensor, pixel_m in PIXEL_METRES.items():
        config = load_config(sensor, SHIPPED_CONFIG)
        hexagon_m2 = _hexagon_area_km2(config.hex_path) * 1e6
        expected = round(hexagon_m2 / pixel_m**2 * GOOD_FRACTION)
        assert config.min_max_kelp_count == expected, (
            f"{sensor}: {config.hex_path.name} holds "
            f"{hexagon_m2 / pixel_m**2:.0f} pixels, so the 0.675% floor is "
            f"{expected}, not {config.min_max_kelp_count}"
        )


def _hexagon_area_km2(hex_path: Path) -> float:
    """The hexagon size the shipped layer is named for, e.g. 5.0 for a 5 km2 grid."""
    match = re.search(r"(\d+(?:\.\d+)?)km2", hex_path.name)
    assert match, f"{hex_path.name} does not say what size its hexagons are"
    return float(match.group(1))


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


def test_eligibility_floor_can_be_overridden(config_file):
    config = load_config("planet", config_file, overrides={"min_max_kelp_count": 500})
    assert config.min_max_kelp_count == 500


def test_an_unset_eligibility_floor_is_rejected(tmp_path):
    """Never inherit another sensor's floor - it counts pixels, so it is wrong."""
    path = tmp_path / "sensors.toml"
    path.write_text('[sensors.planet]\nbase_dir = "rasters/planet"\n')
    with pytest.raises(ValueError, match="min_max_kelp_count is not configured"):
        load_config("planet", path)


def test_the_other_sensors_do_not_use_detections(config_file):
    for sensor in ("landsat", "s2"):
        config = load_config(sensor, config_file)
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


def test_s2_without_an_annual_dir_is_rejected(tmp_path):
    path = tmp_path / "partial.toml"
    path.write_text('[sensors.s2]\nbase_dir = "rasters/s2"\n')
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


def test_a_layer_named_some_other_way_has_no_label_yet(config_file):
    """The pipeline measures it from the geometry instead; see test_pipeline."""
    config = load_config("s2", config_file, overrides={"hex_file": "my_grid.fgb"})
    assert config.hex_label is None
    assert config.output_stem == "S2_Kelp"


def test_the_hexagon_label_can_be_set_outright(config_file):
    config = load_config("s2", config_file, overrides={"hex_label": "custom"})
    assert config.output_vector_path(".gpkg").name == "S2_Kelp_custom.gpkg"
