"""Per-hexagon, per-year data-quality screening.

A hexagon-year "passes" when enough of the hexagon's potential kelp pixels were
actually observed (cloud/haze free) that year. Failed years are reported as null
rather than as a kelp area of zero.
"""

import polars as pl

from kelp_hexagons.config import GOOD_DATA_FRACTION, ZONE_FIELD


def landsat_pass_fail(
    coverage: pl.DataFrame,
    max_kelp: pl.DataFrame,
    quarters: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Screen Landsat hexagon-years on quarterly observation coverage.

    A quarter passes when it observed at least :data:`GOOD_DATA_FRACTION` of
    the hexagon's ``maxKelpCount``. A hexagon-year fails when the July (Q3)
    quarter fails, or when two or more quarters fail - one is enough when the
    data hold only a single quarter for that year. This is the Bell et al.
    (2023) rule.

    A hexagon that saw no valid pixel in a quarter has no row in ``coverage``
    (zonal statistics, like ArcGIS ``ZonalStatisticsAsTable``, report nothing
    for a zone that is entirely nodata). It counts here as 0 pixels observed,
    so that quarter fails. The original notebook skipped such quarters instead,
    which let a hexagon with no July imagery at all pass a year that one with
    half a clear July would fail.

    Parameters
    ----------
    coverage:
        Columns ``GRID_ID``, ``year``, ``quarter``, ``observed`` - the number of
        valid pixels seen in that hexagon-quarter.
    max_kelp:
        Columns ``GRID_ID``, ``maxKelpCount`` - already filtered to eligible
        hexagons. Hexagons whose count is null are not screened.
    quarters:
        Columns ``year``, ``quarter`` - every quarter the data hold, which is
        what a hexagon missing from ``coverage`` is measured against. Defaults
        to the quarters appearing anywhere in ``coverage``.

    Returns
    -------
    Columns ``GRID_ID``, ``year``, ``passed`` (1 = usable, 0 = screened out).
    """
    by_quarter = quarter_pass_fail(coverage, max_kelp, quarters)
    if by_quarter.is_empty():
        return _empty_pass_fail()

    below = by_quarter.group_by([ZONE_FIELD, "year"]).agg(
        pl.len().alias("n_quarters"),
        (~pl.col("quarter_passed")).sum().alias("n_below"),
        (~pl.col("quarter_passed"))
        .filter(pl.col("quarter") == "Q3")
        .max()
        .fill_null(False)
        .alias("july_fail"),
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


def quarter_pass_fail(
    coverage: pl.DataFrame,
    max_kelp: pl.DataFrame,
    quarters: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Every eligible hexagon against every quarter, and whether it passed.

    The per-quarter half of :func:`landsat_pass_fail`, with the same treatment
    of hexagons missing from ``coverage``: 0 pixels observed. Any other columns
    of ``coverage`` are carried through, null where the hexagon had no row.

    Returns ``coverage``'s columns plus ``maxKelpCount`` and ``quarter_passed``.
    """
    if quarters is None:
        quarters = coverage.select("year", "quarter").unique()
    hexagons = max_kelp.filter(pl.col("maxKelpCount").is_not_null()).select(
        ZONE_FIELD, "maxKelpCount"
    )
    if quarters.is_empty() or hexagons.is_empty():
        return coverage.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("maxKelpCount"),
            pl.lit(None, dtype=pl.Boolean).alias("quarter_passed"),
        ).clear()

    return (
        hexagons.join(quarters.select("year", "quarter").unique(), how="cross")
        .join(coverage, on=[ZONE_FIELD, "year", "quarter"], how="left")
        .with_columns(pl.col("observed").fill_null(0))
        .with_columns(
            (pl.col("observed") >= pl.col("maxKelpCount") * GOOD_DATA_FRACTION).alias(
                "quarter_passed"
            )
        )
        .sort([ZONE_FIELD, "year", "quarter"])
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
