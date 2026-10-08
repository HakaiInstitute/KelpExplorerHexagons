"""The QA screening must agree with the v2 Landsat script's logic.

``v2_pass_fail`` below is a verbatim port of the pass/fail block (STEP 3) of
``KelpExplorer_landsat_hex_annual_v2.py``, which fixed the original notebook's
handling of hexagons missing from a quarter. It is the oracle: the polars
implementation is checked against it on randomised inputs as well as on
hand-picked edge cases.
"""

import random
from collections import defaultdict

import polars as pl
import pytest

from kelp_hexagons.passfail import annual_coverage_pass_fail, landsat_pass_fail


def v2_pass_fail(quarterly_results, max_kelp_counts, available_quarters_by_year):
    """Verbatim port of the v2 script's STEP 1-3 bookkeeping. Do not tidy."""
    q_clear = defaultdict(dict)
    for gid in max_kelp_counts:
        for year, quarters in available_quarters_by_year.items():
            for qtr in quarters:
                n = quarterly_results.get(gid, {}).get(f"{year}_{qtr}", 0)
                q_clear[gid][(year, qtr)] = n

    pass_fail_results = defaultdict(dict)
    for gid, max_kelp in max_kelp_counts.items():
        threshold = max_kelp * 0.75
        for year, avail in available_quarters_by_year.items():
            fails = {q: q_clear[gid][(year, q)] < threshold for q in avail}
            july_fail = fails.get("Q3", False)
            n_fail = sum(fails.values())
            multiple_quarters_fail = n_fail >= 2 if len(avail) >= 2 else n_fail >= 1
            pass_fail_results[gid][year] = (
                0 if (july_fail or multiple_quarters_fail) else 1
            )
    return pass_fail_results


def quarters_frame(available_quarters_by_year):
    pairs = [(y, q) for y, qs in available_quarters_by_year.items() for q in qs]
    return pl.DataFrame(
        {"year": [y for y, _ in pairs], "quarter": [q for _, q in pairs]},
        schema={"year": pl.Int64, "quarter": pl.String},
    )


def to_frames(quarterly_results, max_kelp_counts):
    rows = [
        {
            "GRID_ID": grid_id,
            "year": int(key.split("_")[0]),
            "quarter": key.split("_")[1],
            "observed": value,
        }
        for grid_id, keys in quarterly_results.items()
        for key, value in keys.items()
    ]
    coverage = pl.DataFrame(
        rows,
        schema={
            "GRID_ID": pl.String,
            "year": pl.Int64,
            "quarter": pl.String,
            "observed": pl.Float64,
        },
    )
    max_kelp = pl.DataFrame(
        {
            "GRID_ID": list(max_kelp_counts),
            "maxKelpCount": list(max_kelp_counts.values()),
        },
        schema={"GRID_ID": pl.String, "maxKelpCount": pl.Int64},
    )
    return coverage, max_kelp


def as_dict(frame: pl.DataFrame):
    out = defaultdict(dict)
    for row in frame.to_dicts():
        out[row["GRID_ID"]][row["year"]] = int(row["passed"])
    return out


def test_matches_v2_script_on_random_data():
    """Randomised agreement with the ported v2 script logic."""
    rng = random.Random(20261008)
    quarters = ["Q1", "Q2", "Q3", "Q4"]

    for _ in range(300):
        grids = [f"G{i}" for i in range(rng.randint(1, 6))]
        max_kelp = {g: rng.randint(75, 400) for g in grids}
        years = [2015 + i for i in range(rng.randint(1, 3))]
        # The data may lack whole quarters, as 1984 lacks Q1.
        available = {
            year: {q for q in quarters if rng.random() < 0.8} or {"Q3"}
            for year in years
        }

        coverage = defaultdict(dict)
        for grid in grids:
            for year in years:
                # Quarters are dropped at random: a hexagon with no valid pixel
                # in a quarter produces no zonal-statistics row at all.
                for quarter in available[year]:
                    if rng.random() < 0.3:
                        continue
                    coverage[grid][f"{year}_{quarter}"] = rng.randint(
                        0, max_kelp[grid] + 50
                    )

        expected = v2_pass_fail(dict(coverage), max_kelp, available)
        frame_coverage, frame_max = to_frames(dict(coverage), max_kelp)
        actual = as_dict(
            landsat_pass_fail(frame_coverage, frame_max, quarters_frame(available))
        )
        assert actual == {k: dict(v) for k, v in expected.items()}


ALL_QUARTERS = {2015: {"Q1", "Q2", "Q3", "Q4"}}


@pytest.mark.parametrize(
    ("observations", "available", "expected", "reason"),
    [
        ({"Q1": 100, "Q2": 100, "Q3": 100, "Q4": 100}, None, 1, "all quarters clear"),
        ({"Q1": 100, "Q2": 100, "Q3": 10, "Q4": 100}, None, 0, "July below threshold"),
        (
            {"Q1": 10, "Q2": 100, "Q3": 100, "Q4": 100},
            None,
            1,
            "one non-July quarter is ok",
        ),
        ({"Q1": 10, "Q2": 10, "Q3": 100, "Q4": 100}, None, 0, "two quarters below"),
        ({"Q1": 100}, {2015: {"Q1"}}, 1, "a single clear quarter passes"),
        ({"Q2": 10}, {2015: {"Q2"}}, 0, "a single failing quarter fails"),
        (
            {"Q1": 100, "Q2": 100, "Q4": 100},
            None,
            0,
            "a July with no clear pixel fails",
        ),
        ({"Q2": 100, "Q3": 100}, None, 0, "two quarters with no clear pixel fail"),
        (
            {"Q1": 100, "Q2": 100, "Q4": 100},
            {2015: {"Q1", "Q2", "Q4"}},
            1,
            "a July missing from the data is not a failure",
        ),
        ({"Q1": 75, "Q2": 75, "Q3": 75, "Q4": 75}, None, 1, "exactly at the threshold"),
        ({"Q1": 74, "Q2": 74, "Q3": 74, "Q4": 74}, None, 0, "just under the threshold"),
    ],
)
def test_landsat_edge_cases(observations, available, expected, reason):
    max_kelp = {"A": 100}  # threshold = 75
    coverage = {"A": {f"2015_{q}": v for q, v in observations.items()}}
    frame_coverage, frame_max = to_frames(coverage, max_kelp)
    quarters = quarters_frame(available or ALL_QUARTERS)
    result = as_dict(landsat_pass_fail(frame_coverage, frame_max, quarters))
    assert result["A"][2015] == expected, reason


def test_a_hexagon_missing_from_every_quarter_fails():
    """No row in any quarter is the cloudiest year there is, not an unscreened one."""
    coverage, max_kelp = to_frames({"A": {"2015_Q3": 100}}, {"A": 100, "B": 100})
    result = as_dict(landsat_pass_fail(coverage, max_kelp))
    assert result == {"A": {2015: 1}, "B": {2015: 0}}


def test_annual_coverage_threshold():
    """S2/Planet pass when observed pixels reach 75% of maxKelpCount."""
    coverage = pl.DataFrame(
        {
            "GRID_ID": ["A", "A", "B"],
            "year": [2018, 2019, 2018],
            "observed": [80.0, 74.0, 60.0],
        }
    )
    max_kelp = pl.DataFrame({"GRID_ID": ["A", "B"], "maxKelpCount": [100, 80]})
    result = as_dict(annual_coverage_pass_fail(coverage, max_kelp))
    assert result["A"] == {2018: 1, 2019: 0}  # threshold 75
    assert result["B"] == {2018: 1}  # threshold 60, exactly met


def test_ineligible_hexagons_are_dropped():
    """Hexagons absent from max_kelp never reach the outputs."""
    coverage, max_kelp = to_frames(
        {"A": {"2015_Q3": 100}, "Z": {"2015_Q3": 100}}, {"A": 100}
    )
    assert set(landsat_pass_fail(coverage, max_kelp)["GRID_ID"]) == {"A"}
