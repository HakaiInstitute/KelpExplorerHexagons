"""The QA screening must agree with the original ArcPy notebook's logic.

``notebook_pass_fail`` below is a verbatim port of the pass/fail loop from
``arc_example.ipynb``. It is the oracle: the polars implementation is checked
against it on randomised inputs as well as on hand-picked edge cases.
"""

import random
from collections import defaultdict

import polars as pl
import pytest

from kelp_hexagons.passfail import annual_coverage_pass_fail, landsat_pass_fail


def notebook_pass_fail(quarterly_results, max_kelp_counts):
    """Verbatim port of the notebook's pass/fail block. Do not tidy."""
    yearly_quarterly_data = defaultdict(lambda: defaultdict(dict))
    available_quarters_by_year = defaultdict(set)

    for grid_id, date_keys in quarterly_results.items():
        for key, sum_value in date_keys.items():
            y, q = int(key.split("_")[0]), key.split("_")[1]
            yearly_quarterly_data[grid_id][y][q] = sum_value
            available_quarters_by_year[y].add(q)

    pass_fail_results = defaultdict(dict)
    for grid_id in yearly_quarterly_data:
        threshold = max_kelp_counts.get(grid_id, 0) * 0.75
        for year, quarters in yearly_quarterly_data[grid_id].items():
            if not quarters:
                continue
            available = available_quarters_by_year[year]
            july_fail = "Q3" in available and quarters.get("Q3", threshold) < threshold
            quarters_evaluated = sum(1 for q in available if q in quarters)
            quarters_below = sum(
                1 for q in available if q in quarters and quarters[q] < threshold
            )
            multiple_fail = (
                quarters_below >= 2 if quarters_evaluated >= 2 else quarters_below >= 1
            )
            if "Q3" in available:
                pass_fail_results[grid_id][year] = (
                    0 if (july_fail or multiple_fail) else 1
                )
            else:
                pass_fail_results[grid_id][year] = 0 if multiple_fail else 1
    return pass_fail_results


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


def test_matches_notebook_on_random_data():
    """Randomised agreement with the ported notebook logic."""
    rng = random.Random(20260731)
    quarters = ["Q1", "Q2", "Q3", "Q4"]

    for _ in range(300):
        grids = [f"G{i}" for i in range(rng.randint(1, 6))]
        max_kelp = {g: rng.randint(75, 400) for g in grids}
        years = [2015 + i for i in range(rng.randint(1, 3))]

        coverage = defaultdict(dict)
        for grid in grids:
            for year in years:
                # Quarters are dropped at random: a hexagon with no valid pixel
                # in a quarter produces no zonal-statistics row at all.
                for quarter in quarters:
                    if rng.random() < 0.3:
                        continue
                    coverage[grid][f"{year}_{quarter}"] = rng.randint(
                        0, max_kelp[grid] + 50
                    )
            if not coverage[grid]:
                del coverage[grid]

        expected = notebook_pass_fail(dict(coverage), max_kelp)
        frame_coverage, frame_max = to_frames(dict(coverage), max_kelp)
        actual = as_dict(landsat_pass_fail(frame_coverage, frame_max))
        assert actual == {k: dict(v) for k, v in expected.items()}


@pytest.mark.parametrize(
    ("observations", "expected", "reason"),
    [
        ({"Q1": 100, "Q2": 100, "Q3": 100, "Q4": 100}, 1, "all quarters clear"),
        ({"Q1": 100, "Q2": 100, "Q3": 10, "Q4": 100}, 0, "July below threshold"),
        ({"Q1": 10, "Q2": 100, "Q3": 100, "Q4": 100}, 1, "one non-July quarter is ok"),
        ({"Q1": 10, "Q2": 10, "Q3": 100, "Q4": 100}, 0, "two quarters below"),
        ({"Q1": 100}, 1, "a single clear quarter passes"),
        ({"Q2": 10}, 0, "a single failing quarter fails"),
        ({"Q1": 100, "Q2": 100, "Q4": 100}, 1, "missing July is not a failure"),
        ({"Q1": 75, "Q2": 75, "Q3": 75, "Q4": 75}, 1, "exactly at the threshold"),
        ({"Q1": 74, "Q2": 74, "Q3": 74, "Q4": 74}, 0, "just under the threshold"),
    ],
)
def test_landsat_edge_cases(observations, expected, reason):
    max_kelp = {"A": 100}  # threshold = 75
    coverage = {"A": {f"2015_{q}": v for q, v in observations.items()}}
    frame_coverage, frame_max = to_frames(coverage, max_kelp)
    result = as_dict(landsat_pass_fail(frame_coverage, frame_max))
    assert result["A"][2015] == expected, reason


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
