"""Building hexagon layers over the kelp search area."""

import math

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from kelp_hexagons.config import ZONE_FIELD
from kelp_hexagons.hexgrid import (
    HexLayout,
    _intersecting,
    _read_search_area,
    build_grid,
    circumradius,
    make_grid,
    output_name,
)

CRS_BC = "EPSG:3005"
#: A search area small enough to tessellate in a test, in BC Albers metres.
SEARCH_AREA = box(1_000_000.0, 500_000.0, 1_004_000.0, 503_000.0)


@pytest.fixture
def ksa_path(tmp_path):
    """A one-polygon search area layer, standing in for ``data/ksa.fgb``."""
    path = tmp_path / "ksa.fgb"
    frame = gpd.GeoDataFrame({"Id": [1]}, geometry=[SEARCH_AREA], crs=CRS_BC)
    frame.to_file(path, driver="FlatGeobuf", engine="pyogrio")
    return path


@pytest.mark.parametrize("area_km2", [0.25, 1.0, 4.0, 10.0])
def test_hexagons_have_the_requested_area(ksa_path, area_km2):
    frame = build_grid(area_km2, ksa_path)
    assert frame.geometry.area.values == pytest.approx(area_km2 * 1e6)


def test_geometry_matches_the_existing_layers(ksa_path):
    """Flat-top hexagons: a flat top and bottom edge, vertices left and right."""
    frame = build_grid(1.0, ksa_path)
    radius = circumradius(1.0)
    height = math.sqrt(3.0) * radius

    widths = frame["right"] - frame["left"]
    heights = frame["top"] - frame["bottom"]
    assert widths.values == pytest.approx(2 * radius)
    assert heights.values == pytest.approx(height)
    # Six distinct corners, closed ring, in one part each.
    assert set(shapely.get_num_coordinates(frame.geometry.values)) == {7}
    assert frame.geom_type.unique().tolist() == ["Polygon"]


def test_the_grid_tessellates_without_gaps_or_overlaps(ksa_path):
    """Every point of the search area falls in exactly one hexagon."""
    frame = build_grid(0.25, ksa_path)
    tree = shapely.STRtree(np.asarray(frame.geometry.values, dtype=object))

    rng = np.random.default_rng(0)
    minx, miny, maxx, maxy = SEARCH_AREA.bounds
    probes = [
        Point(x, y)
        for x, y in zip(
            rng.uniform(minx, maxx, 500), rng.uniform(miny, maxy, 500), strict=True
        )
    ]
    hits = tree.query(probes, predicate="intersects")[0]
    counts = np.bincount(hits, minlength=len(probes))
    assert counts.min() >= 1  # no gaps
    # Points landing exactly on a shared edge legitimately hit two hexagons;
    # random doubles never do, so anything above one is an overlap.
    assert counts.max() == 1


def test_only_hexagons_touching_the_search_area_are_kept(ksa_path):
    frame = build_grid(1.0, ksa_path)
    assert frame.geometry.intersects(SEARCH_AREA).all()

    # The full tessellation of the extent is strictly larger than what is kept.
    layout = HexLayout.over(SEARCH_AREA.bounds, 1.0)
    assert len(frame) < len(layout)


def test_the_search_area_is_fully_covered(ksa_path):
    """Dropping hexagons must not leave a hole in the search area."""
    frame = build_grid(1.0, ksa_path)
    covered = shapely.union_all(np.asarray(frame.geometry.values, dtype=object))
    assert SEARCH_AREA.difference(covered).area == pytest.approx(0.0, abs=1e-6)


def test_the_layer_can_be_used_as_zones(ksa_path):
    frame = build_grid(1.0, ksa_path)
    assert not frame[ZONE_FIELD].duplicated().any()
    assert frame.geometry.is_valid.all()
    assert frame.crs == CRS_BC
    assert (
        frame[ZONE_FIELD].iloc[0]
        == f"{frame.row_index.iloc[0]}_{frame.col_index.iloc[0]}"
    )


def test_the_filter_matches_a_plain_predicate_query(ksa_path):
    """The prepared-geometry fast path must answer exactly like the slow one.

    ``_intersecting`` hand-rolls the exact test so the prepared geometry can be
    the left operand, which is worth ~200x on the real search area. This pins it
    to what ``STRtree.query(predicate=...)`` would have said.
    """
    _, geometries, tree = _read_search_area(ksa_path)
    layout = HexLayout.over(SEARCH_AREA.bounds, 1.0)
    polygons, _, _ = layout.hexagons(np.arange(layout.n_cols))

    fast = _intersecting(polygons, geometries, tree)
    reference = np.unique(tree.query(polygons, predicate="intersects")[0])
    assert np.array_equal(fast, reference)
    assert 0 < len(fast) < len(polygons)


def test_the_filter_handles_a_batch_touching_nothing(ksa_path):
    """A batch entirely outside the search area must drop out cleanly."""
    _, geometries, tree = _read_search_area(ksa_path)
    far_away = np.array([shapely.box(0.0, 0.0, 1.0, 1.0)], dtype=object)
    assert len(_intersecting(far_away, geometries, tree)) == 0


def test_invalid_search_area_geometry_is_repaired(tmp_path):
    """A bowtie ring would otherwise risk a GEOS failure on the predicate."""
    bowtie = shapely.Polygon([(0, 0), (1_000, 1_000), (1_000, 0), (0, 1_000), (0, 0)])
    path = tmp_path / "broken.fgb"
    gpd.GeoDataFrame({"Id": [1]}, geometry=[bowtie], crs=CRS_BC).to_file(
        path, driver="FlatGeobuf", engine="pyogrio"
    )

    frame = build_grid(0.1, path)
    assert len(frame) > 0
    assert frame.geometry.is_valid.all()


def test_make_grid_names_the_file_like_the_existing_layers(ksa_path):
    path, frame = make_grid(2.5, ksa_path=ksa_path)
    assert path.name == "BC_Hex_2.5km2_PotentialKelpArea.fgb"
    assert path.parent == ksa_path.parent
    assert len(gpd.read_file(path, engine="pyogrio")) == len(frame)


def test_make_grid_refuses_to_clobber_an_existing_file(ksa_path):
    path, _ = make_grid(4.0, ksa_path=ksa_path)
    with pytest.raises(FileExistsError):
        make_grid(4.0, ksa_path=ksa_path)
    assert make_grid(4.0, ksa_path=ksa_path, overwrite=True)[0] == path


@pytest.mark.parametrize(
    ("area_km2", "expected"),
    [
        (1, "BC_Hex_1km2_PotentialKelpArea.fgb"),
        (0.5, "BC_Hex_0.5km2_PotentialKelpArea.fgb"),
    ],
)
def test_output_name(area_km2, expected):
    assert output_name(area_km2) == expected


@pytest.mark.parametrize("area_km2", [0.0, -1.0])
def test_non_positive_areas_are_rejected(area_km2):
    with pytest.raises(ValueError, match="must be positive"):
        circumradius(area_km2)
