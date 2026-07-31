"""Per-hexagon, per-year data-quality screening.

A hexagon-year "passes" when enough of the hexagon's potential kelp pixels were
actually observed (cloud/haze free) that year. Failed years are reported as null
rather than as a kelp area of zero.
"""

import polars as pl

from kelp_hexagons.config import GOOD_DATA_FRACTION, ZONE_FIELD


def landsat_pass_fail(coverage: pl.DataFrame, max_kelp: pl.DataFrame) -> pl.DataFrame:
    """Screen Landsat hexagon-years on quarterly observation coverage.

    A hexagon-year fails when the July (Q3) quarter observed less than
    :data:`GOOD_DATA_FRACTION` of the hexagon's ``maxKelpCount``, or when two or
    more quarters fall below that bar (one quarter is enough when only a single
    quarter was observed at all).

    Quarters in which a hexagon saw no valid pixel at all produce no row and are
    not counted - ArcGIS ``ZonalStatisticsAsTable`` emits no record for a zone
    that is entirely nodata, and the original notebook's ``available_quarters``
    bookkeeping reduces to exactly this rule.

    Parameters
    ----------
    coverage:
        Columns ``GRID_ID``, ``year``, ``quarter``, ``observed`` - the number of
        valid pixels seen in that hexagon-quarter.
    max_kelp:
        Columns ``GRID_ID``, ``maxKelpCount`` - already filtered to eligible
        hexagons.

    Returns
    -------
    Columns ``GRID_ID``, ``year``, ``passed`` (1 = usable, 0 = screened out).
    """
    if coverage.is_empty():
        return _empty_pass_fail()

    below = (
        coverage.join(max_kelp, on=ZONE_FIELD, how="inner")
        .with_columns(
            (pl.col("observed") < pl.col("maxKelpCount") * GOOD_DATA_FRACTION).alias(
                "below"
            )
        )
        .group_by([ZONE_FIELD, "year"])
        .agg(
            pl.len().alias("n_quarters"),
            pl.col("below").sum().alias("n_below"),
            pl.col("below")
            .filter(pl.col("quarter") == "Q3")
            .max()
            .fill_null(False)
            .alias("july_fail"),
        )
    )

    multiple_fail = (
        pl.when(pl.col("n_quarters") >= 2)
        .then(pl.col("n_below") >= 2)
        .otherwise(pl.col("n_below") >= 1)
    )
    return (
        below.with_columns(
            (~(pl.col("july_fail") | multiple_fail)).cast(pl.Int8).alias("passed")
        )
        .select(ZONE_FIELD, "year", "passed")
        .sort([ZONE_FIELD, "year"])
    )


def annual_coverage_pass_fail(
    coverage: pl.DataFrame, max_kelp: pl.DataFrame
) -> pl.DataFrame:
    """Screen Sentinel-2 / Planet hexagon-years on annual observation coverage.

    A hexagon-year passes when the number of valid pixels reaches
    :data:`GOOD_DATA_FRACTION` of the hexagon's ``maxKelpCount``.

    Parameters
    ----------
    coverage:
        Columns ``GRID_ID``, ``year``, ``observed``.
    max_kelp:
        Columns ``GRID_ID``, ``maxKelpCount``.
    """
    if coverage.is_empty():
        return _empty_pass_fail()

    return (
        coverage.join(max_kelp, on=ZONE_FIELD, how="inner")
        .with_columns(
            (pl.col("observed") >= pl.col("maxKelpCount") * GOOD_DATA_FRACTION)
            .cast(pl.Int8)
            .alias("passed")
        )
        .select(ZONE_FIELD, "year", "passed")
        .sort([ZONE_FIELD, "year"])
    )


def _empty_pass_fail() -> pl.DataFrame:
    return pl.DataFrame(
        schema={ZONE_FIELD: pl.String, "year": pl.Int64, "passed": pl.Int8}
    )
