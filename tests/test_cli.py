"""The command line's use of the config TOML.

Covers the wiring only - what each command does with the paths it resolves is
tested in ``test_pipeline`` and ``test_hexgrid``.
"""

import geopandas as gpd
import pytest
from shapely.geometry import box

from kelp_hexagons.cli import main

CRS_BC = "EPSG:3005"
#: A search area small enough to tessellate in a test, in BC Albers metres.
SEARCH_AREA = box(1_000_000.0, 500_000.0, 1_004_000.0, 503_000.0)

TOML = """
[defaults]
hex_dir = "layers"
output_dir = "results"
ksa_file = "search_area.fgb"

[sensors.landsat]
base_dir = "rasters/landsat"
hex_file = "BC_Hex_2km2_PotentialKelpArea.fgb"
min_max_kelp_count = 15
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A miniature project directory: a config, a search area, somewhere to write."""
    (tmp_path / "sensors.toml").write_text(TOML)
    layers = tmp_path / "layers"
    layers.mkdir()
    frame = gpd.GeoDataFrame({"Id": [1]}, geometry=[SEARCH_AREA], crs=CRS_BC)
    frame.to_file(layers / "search_area.fgb", driver="FlatGeobuf", engine="pyogrio")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_make_grid_writes_into_the_configured_hex_dir(project):
    assert main(["make-grid", "2"]) == 0
    assert (project / "layers/BC_Hex_2km2_PotentialKelpArea.fgb").exists()


def test_make_grid_reads_the_configured_search_area(project):
    """``ksa_file`` is what gets tessellated; nothing sits at the old default."""
    assert not (project / "data/ksa.fgb").exists()
    main(["make-grid", "2"])
    frame = gpd.read_file(
        project / "layers/BC_Hex_2km2_PotentialKelpArea.fgb", engine="pyogrio"
    )
    assert len(frame) > 0
    assert frame.total_bounds[0] == pytest.approx(SEARCH_AREA.bounds[0], abs=2_000)


def test_make_grid_lands_where_the_sensor_is_pointed(project):
    """The point of the wiring: build a grid, and landsat is already reading it."""
    from kelp_hexagons.config import load_config

    main(["make-grid", "2"])
    assert load_config("landsat", project / "sensors.toml").hex_path.exists()


def test_make_grid_flags_still_beat_the_config(project, tmp_path):
    ksa = project / "layers/search_area.fgb"
    output = tmp_path / "scratch" / "grid.fgb"
    output.parent.mkdir()
    assert main(["make-grid", "2", "--ksa", str(ksa), "-o", str(output)]) == 0
    assert output.exists()
    assert not (project / "layers/BC_Hex_2km2_PotentialKelpArea.fgb").exists()


def test_make_grid_hex_dir_moves_the_output_but_keeps_the_name(project):
    assert main(["make-grid", "2", "--hex-dir", "scratch"]) == 0
    assert (project / "scratch/BC_Hex_2km2_PotentialKelpArea.fgb").exists()
    assert not (project / "layers/BC_Hex_2km2_PotentialKelpArea.fgb").exists()


def test_make_grid_hex_dir_does_not_move_the_search_area(project):
    """--hex-dir says where to write, so the input stays where the config put it."""
    assert not (project / "scratch/search_area.fgb").exists()
    assert main(["make-grid", "2", "--hex-dir", "scratch"]) == 0


def test_hex_dir_redirects_the_layer_a_sensor_reads(project):
    """--hex-dir is the directory --hex-file (and hex_file) resolve against."""
    from kelp_hexagons.config import load_config

    main(["make-grid", "2", "--hex-dir", "scratch"])
    config = load_config(
        "landsat", project / "sensors.toml", overrides={"hex_dir": "scratch"}
    )
    assert config.hex_path == project / "scratch/BC_Hex_2km2_PotentialKelpArea.fgb"
    assert config.hex_path.exists()


def test_all_hexagons_reaches_the_run_options(project, monkeypatch):
    """The flag is only useful if it arrives at the pipeline; check that it does."""
    from kelp_hexagons import cli

    captured = {}

    def fake_run(config, options):
        captured["all_hexagons"] = options.all_hexagons

    monkeypatch.setattr(cli, "run", fake_run)
    main(["run", "--sensor", "landsat", "--all-hexagons"])
    assert captured["all_hexagons"] is True

    main(["run", "--sensor", "landsat"])
    assert captured["all_hexagons"] is False


def test_a_named_config_that_is_missing_is_an_error(project):
    with pytest.raises(FileNotFoundError):
        main(["make-grid", "2", "--config", "absent.toml"])


def test_a_missing_default_config_falls_back_to_the_builtin_layout(
    tmp_path, monkeypatch
):
    """Without sensors.toml the old data/ layout still applies, so nothing breaks."""
    data = tmp_path / "data"
    data.mkdir()
    frame = gpd.GeoDataFrame({"Id": [1]}, geometry=[SEARCH_AREA], crs=CRS_BC)
    frame.to_file(data / "ksa.fgb", driver="FlatGeobuf", engine="pyogrio")
    monkeypatch.chdir(tmp_path)

    assert main(["make-grid", "2"]) == 0
    assert (data / "BC_Hex_2km2_PotentialKelpArea.fgb").exists()
