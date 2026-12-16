"""End-to-end hexagon aggregation, replacing the ArcPy notebook workflow.

Pipeline
--------
1. Build a mean composite over every quarterly raster (union extent).
2. ``maxKelpCount`` per hexagon = pixels where the composite is above zero.
3. Keep hexagons whose ``maxKelpCount`` reaches ``min_kelp_fraction`` of the
   pixels they hold - 0.675%, which is 75 pixels of a 10 km2 Landsat hexagon,
   338 of a 5 km2 S2 one and 750 of a 1 km2 Planet one. The floor is worked out
   per run from the hexagon size and the pixel size, so the same sensor swept
   across several grids is filtered equally strictly on each. ``all_hexagons``
   skips this step and summarises the whole grid. Either way the outputs hold
   every hexagon, with a ``status`` saying whether it was reported, fell below
   the floor, showed no kelp, or was never reached by the rasters.
4. Screen each hexagon-year on observation coverage (see :mod:`passfail`).
5. Sum the annual rasters per hexagon, scale to square metres, null out failures.
6. Write the CSVs and the joined hexagon layer.

Landsat counts ``maxKelpCount`` differently in step 2: as the pixels with a
clear look in at least one quarter of the time series, which is the habitat the
quarterly coverage in step 4 is measured against. Its annual figure in step 5 is
detection-scaled ("proxy") area - each pixel's highest quarterly percent cover
that year, times 9 m2 - and two more are written beside it: the proxy area of
the best quarter that passed screening, and the unscaled count of pixels with
any detection that year, times the pixel's area.

Planet takes a different route through steps 1, 2 and 5. Its rasters are integer
detection counts, so kelp presence is a threshold rather than a composite: a
pixel holds kelp in a given year when it was detected at least
``min_detections`` times. There is no mean composite; ``maxKelpCount`` is the
count of pixels that cleared that bar in *any* year, and coverage comes from
companion observation-count rasters. Its annual figure is proxy area, as for
Landsat: each pixel's detections that year over its observations, times 9 m2.
Sentinel-2 takes the same route but still counts each pixel that cleared the
bar that year as a whole pixel, until ``proxy_area`` is switched on for it.
"""

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import geopandas as gpd
import polars as pl
import rasterio

from kelp_hexagons import composite, rasters, zonal
from kelp_hexagons.config import (
    ZONE_FIELD,
    SensorConfig,
    hex_label,
)
from kelp_hexagons.grid import Grid
from kelp_hexagons.hexagons import (
    Zones,
    attach,
    hex_area_km2,
    read_hexagons,
    to_zones,
    write_hexagons,
)
from kelp_hexagons.passfail import (
    annual_coverage_pass_fail,
    landsat_pass_fail,
    quarter_pass_fail,
)
from kelp_hexagons.rasters import RasterRef

log = logging.getLogger(__name__)

#: Prefix used for the per-year kelp area columns, as in the original workflow.
ANNUAL_COLUMN_PREFIX = "nKelp_Sum_"

#: Prefixes of Landsat's extra per-year columns: the proxy area of the best
#: passing quarter, which quarter that was, and the unscaled detected area.
PEAK_COLUMN_PREFIX = "nKelp_Peak_"
PEAK_WHICH_COLUMN_PREFIX = "peakQ_"
DETECTED_COLUMN_PREFIX = "nKelp_Count_"

#: What each hexagon's ``status`` column says about it, in the outputs. Only
#: ``reported`` hexagons carry statistics; the rest say why they do not.
REPORTED = "reported"
BELOW_THRESHOLD = "below_threshold"
NO_KELP = "no_kelp"
NOT_OBSERVED = "not_observed"

#: Name given to derived Landsat annual-maximum rasters.
ANNUAL_MAX_TEMPLATE = "BritishColumbia_LSmerged_{year}_annual.tif"

#: Above this many pixels, "auto" stops writing the mean composite to disk and
#: streams maxKelpCount instead. Landsat over BC is ~0.7 Gpx and stays on disk;
#: Planet's regional stack spans ~67 Gpx (134 GB) and must be streamed.
MAX_COMPOSITE_PIXELS = 2_000_000_000

#: Above this many input rasters, "auto" streams as well, however small the grid.
#:
#: mean_composite folds the whole stack into a single dask graph, so every input
#: contributes a chunk-sized buffer per output block in flight. Peak memory is
#: roughly ``threads * rasters * chunk^2 * 4 bytes``, which at the defaults
#: (24 threads, 1024 px chunks) is ~100 MB per raster - independent of how big
#: the rasters are. The full Landsat archive is 169 quarterly rasters over a
#: mere 0.5 Gpx grid, which clears MAX_COMPOSITE_PIXELS comfortably and still
#: needs ~28 GB. The streaming path folds tile by tile instead and is flat in
#: the stack depth, so deep stacks go that way.
MAX_COMPOSITE_RASTERS = 32


@dataclass
class RunOptions:
    """Tunables that do not describe the data itself."""

    block: int = zonal.DEFAULT_BLOCK
    batch: int = zonal.DEFAULT_BATCH
    chunk: int = composite.DEFAULT_CHUNK
    workers: int | None = None
    output_formats: tuple[str, ...] = (".gpkg",)
    #: Reuse an existing mean composite / annual maxima instead of rebuilding.
    reuse_intermediates: bool = True
    #: Take ``maxKelpCount`` from the hexagon layer instead of recomputing it.
    reuse_max_kelp_count: bool = False
    #: Summarise every hexagon instead of only the eligible ones. maxKelpCount
    #: is still counted - the coverage screening measures against it - but no
    #: hexagon is dropped for falling short of the floor.
    all_hexagons: bool = False
    #: Where to write derived Landsat annual maxima (defaults to the annual dir).
    annual_max_dir: Path | None = None
    #: Whether to write the mean composite to disk: "auto", "always" or "never".
    #: "auto" skips it once the union grid exceeds MAX_COMPOSITE_PIXELS.
    #: maxKelpCount is identical either way; this only controls the artefact.
    composite: str = "auto"


@dataclass
class RunResult:
    """Everything a run produced, for inspection or testing."""

    mean_raster: Path | None
    max_kelp: pl.DataFrame
    pass_fail: pl.DataFrame
    annual: pl.DataFrame
    hexagons: gpd.GeoDataFrame
    outputs: list[Path] = field(default_factory=list)
    #: Landsat only: per hexagon-year, the proxy area of the best quarter that
    #: passed screening (``kelp_area_m2``) and which quarter it was (``quarter``).
    peak_quarter: pl.DataFrame | None = None
    #: Landsat only: per hexagon-year, pixels with any detection that year
    #: times the pixel's area (``kelp_area_m2``), the original unscaled figure.
    detected: pl.DataFrame | None = None
    #: Landsat only: per hexagon-quarter coverage, kelp sum and verdict.
    quarterly: pl.DataFrame | None = None
    #: The config as the run actually used it. Worth reading back rather than
    #: reusing your own: a layer whose name carries no hexagon size gets one
    #: measured from its geometry here, which decides the output names, and the
    #: eligibility floor is settled against the hexagon and pixel size.
    config: SensorConfig | None = None


def _label_outputs(config: SensorConfig, area_km2: float) -> SensorConfig:
    """Settle the hexagon size the output names carry, against the real layer.

    The name of the layer is what the outputs are named after, so that they can
    be predicted without opening it. Measuring the geometry here covers layers
    named some other way, and turns a name that disagrees with its contents into
    a warning rather than a mislabelled result.
    """
    measured = hex_label(area_km2)
    if config.hex_label is None:
        log.info("Naming outputs %s, from the size of the hexagons", measured)
        return replace(config, hex_label=measured)

    if config.hex_label != measured:
        log.warning(
            "%s holds %s hexagons, but its name says %s and that is what the "
            "outputs are called. Set hex_label under [sensors.%s] to override.",
            config.hex_path.name,
            measured,
            config.hex_label,
            config.name,
        )
    return config


def _settle_floor(config: SensorConfig, area_km2: float, grid: Grid) -> SensorConfig:
    """Fix the eligibility floor in pixels, for this grid and these hexagons.

    Deferred to here because both halves of the sum are properties of the run
    rather than of the sensor: the hexagon area comes off the layer that was
    actually handed to it, the pixel area off the rasters. That is what lets one
    sensor be swept across several hexagon sizes without the filter quietly
    changing strictness with each one.
    """
    pixel_area = grid.resolution[0] * grid.resolution[1]
    if config.min_max_kelp_count is not None:
        log.info(
            "Eligibility floor: %d pixels, pinned in the config; %.4g%% of a "
            "%.3g km2 hexagon at %g m would be %d",
            config.min_max_kelp_count,
            100 * config.min_kelp_fraction,
            area_km2,
            grid.resolution[0],
            config.kelp_count_floor(area_km2, pixel_area),
        )
        return config

    if grid.crs is not None and grid.crs.is_geographic:
        raise ValueError(
            f"[{config.name}] the rasters are in {grid.crs}, whose pixels are "
            f"measured in degrees, so the eligibility floor cannot be derived "
            f"from them. Set min_max_kelp_count under [sensors.{config.name}]."
        )

    floor = config.kelp_count_floor(area_km2, pixel_area)
    log.info(
        "Eligibility floor: %d pixels, %.4g%% of the %.3g km2 hexagon at %g m",
        floor,
        100 * config.min_kelp_fraction,
        area_km2,
        grid.resolution[0],
    )
    return replace(config, min_max_kelp_count=floor)


def _reindex(zones: Zones, max_kelp: pl.DataFrame) -> pl.DataFrame:
    """Every hexagon in the layer, with a null ``maxKelpCount`` where it has none."""
    if not zones.ids:
        raise RuntimeError(
            "The hexagon layer is empty, so there is nothing to summarise."
        )
    everything = pl.DataFrame({ZONE_FIELD: zones.ids}, schema={ZONE_FIELD: pl.String})
    return everything.join(max_kelp, on=ZONE_FIELD, how="left")


def _classify(zones: Zones, max_kelp: pl.DataFrame, floor: int | None) -> pl.DataFrame:
    """``maxKelpCount`` and a ``status`` for every hexagon in the layer.

    The outputs keep the whole grid so that a map can tell apart the hexagons
    that were looked at and found wanting from the ones never looked at: a
    hexagon below the floor still had kelp, one at zero had none, and one with
    no valid pixel in any raster was never seen. With no floor (``all_hexagons``)
    every hexagon showing kelp is reported.
    """
    count = pl.col("maxKelpCount")
    reported = count > 0 if floor is None else count >= floor
    status = (
        pl.when(count.is_null())
        .then(pl.lit(NOT_OBSERVED))
        .when(count == 0)
        .then(pl.lit(NO_KELP))
        .when(reported)
        .then(pl.lit(REPORTED))
        .otherwise(pl.lit(BELOW_THRESHOLD))
    )
    statuses = _reindex(zones, max_kelp).with_columns(status.alias("status"))
    tally = statuses["status"].value_counts(sort=True)
    log.info(
        "Hexagon status: %s",
        ", ".join(f"{row['status']} {row['count']}" for row in tally.to_dicts()),
    )
    return statuses


def _whole_grid(zones: Zones, max_kelp: pl.DataFrame) -> pl.DataFrame:
    """Every hexagon in the layer, carrying its ``maxKelpCount`` where there is one.

    Zonal statistics report only the zones holding at least one valid pixel, the
    way ArcGIS does, so a hexagon the rasters never reached - outside their
    footprint, or nodata across the whole stack - is simply absent from
    ``max_kelp`` rather than present at zero. Filtering on the floor hid that
    distinction, because such a hexagon was dropped either way. With the floor
    off it is the difference between the two sensors' outputs, so the grid is
    reindexed here and the two cases are kept apart the whole way down: a
    hexagon that was looked at and held no kelp counts 0, while one that was
    never looked at is null - null count, null screening, null area.
    """
    summarised = _reindex(zones, max_kelp)
    log.info(
        "Summarising all %d hexagons; the eligibility floor is off, so hexagons "
        "with little or no kelp are kept and their coverage screening is "
        "correspondingly weak. %d hold no valid pixel in any raster and are "
        "reported as null throughout.",
        summarised.height,
        summarised["maxKelpCount"].null_count(),
    )
    return summarised


def _eligible_hexagons(
    config: SensorConfig, zones: Zones, max_kelp: pl.DataFrame, options: RunOptions
) -> pl.DataFrame:
    """The hexagons the rest of the run summarises.

    Normally that is the ones clearing the eligibility floor. ``all_hexagons``
    keeps every hexagon instead, for when the point of the run is to describe the
    whole grid rather than the kelp beds in it.

    ``maxKelpCount`` is counted either way, because it is not only the filter:
    the coverage screening asks what share of a hexagon's kelp pixels were
    observed, and that share is measured against this count. A hexagon that
    never showed kelp therefore has nothing to measure against, so its years
    pass trivially and report an area of zero - true, but a statement about a
    hexagon with no kelp in it, not a year of confidently observed emptiness.
    """
    if options.all_hexagons:
        return _whole_grid(zones, max_kelp)

    eligible = max_kelp.filter(pl.col("maxKelpCount") >= config.min_max_kelp_count)
    log.info(
        "%d of %d hexagons have maxKelpCount >= %d",
        eligible.height,
        max_kelp.height,
        config.min_max_kelp_count,
    )
    if eligible.is_empty():
        raise RuntimeError(
            "No hexagon reached the minimum maxKelpCount; check that the rasters "
            "and hexagons overlap and that nodata is set correctly. Pass "
            "--all-hexagons to summarise the whole grid without the floor."
        )
    return eligible


def run(config: SensorConfig, options: RunOptions | None = None) -> RunResult:
    """Run the full aggregation for one sensor."""
    options = options or RunOptions()
    config.check_inputs()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    log.info("=== %s ===", config.name)

    hexagons = read_hexagons(config.hex_path)
    area_km2 = hex_area_km2(hexagons)
    config = _label_outputs(config, area_km2)
    zones = to_zones(hexagons)

    quarterly = config.list_rasters(config.quarterly_dir, config.file_pattern)
    if not quarterly:
        raise FileNotFoundError(
            f"No rasters matching {config.file_pattern or '*.tif'} in "
            f"{config.quarterly_dir}"
        )
    log.info("Found %d source rasters in %s", len(quarterly), config.quarterly_dir)

    grid = Grid.union(quarterly)
    log.info(
        "Analysis grid: %d x %d px (%.1f Gpx) at %s m, %s",
        grid.width,
        grid.height,
        grid.width * grid.height / 1e9,
        grid.resolution[0],
        grid.crs,
    )
    if not options.all_hexagons:
        config = _settle_floor(config, area_km2, grid)

    mean_raster = _build_mean_composite(config, quarterly, grid, options)
    max_kelp = _max_kelp_count(
        config, hexagons, quarterly, grid, mean_raster, zones, options
    )
    if config.presence_from_detections and not options.reuse_max_kelp_count:
        max_kelp = _count_observed_as_empty(config, zones, grid, max_kelp, options)
    eligible = _eligible_hexagons(config, zones, max_kelp, options)

    annual_refs = _annual_rasters(config, quarterly, options)
    by_quarter = None
    if config.presence_from_detections:
        pass_fail = _observation_screening(config, zones, eligible, options)
    elif config.quarterly_pass_fail:
        pass_fail, by_quarter = _landsat_screening(
            config, quarterly, zones, eligible, options
        )
    else:
        pass_fail = None  # derived together with the annual sums below

    annual, pass_fail = _annual_sums(
        config, annual_refs, zones, eligible, pass_fail, options
    )

    peak = detected = None
    if by_quarter is not None:
        peak = _peak_quarter(config, by_quarter, pass_fail)
        pixel_area = grid.resolution[0] * grid.resolution[1]
        detected = _detected_area(
            config, annual_refs, zones, eligible, pass_fail, pixel_area, options
        )

    floor = None if options.all_hexagons else config.min_max_kelp_count
    statuses = _classify(zones, max_kelp, floor)
    outputs = _write_outputs(config, hexagons, statuses, pass_fail, annual, options)
    if by_quarter is not None and peak is not None and detected is not None:
        outputs += _write_landsat_extras(config, statuses, by_quarter, peak, detected)

    log.info(
        "Finished %s in %.1f s; wrote %s",
        config.name,
        time.perf_counter() - started,
        ", ".join(str(p) for p in outputs),
    )
    return RunResult(
        mean_raster=mean_raster,
        max_kelp=max_kelp,
        pass_fail=pass_fail,
        annual=annual,
        hexagons=hexagons,
        outputs=outputs,
        config=config,
        peak_quarter=peak,
        detected=detected,
        quarterly=by_quarter,
    )


# --- Stages ----------------------------------------------------------------


def _build_mean_composite(
    config: SensorConfig, quarterly: list[Path], grid: Grid, options: RunOptions
) -> Path | None:
    """Write the mean composite, unless it would be impractically large.

    Returns ``None`` when the composite is skipped; ``maxKelpCount`` is then
    streamed straight off the raster stack instead.
    """
    if config.presence_from_detections:
        log.info(
            "Skipping the mean composite: %s thresholds detection counts at >= %d "
            "instead of averaging them.",
            config.name,
            config.min_detections,
        )
        return None

    out_path = config.mean_raster_path
    pixels = grid.width * grid.height
    too_wide = pixels > MAX_COMPOSITE_PIXELS
    too_deep = len(quarterly) > MAX_COMPOSITE_RASTERS

    # Checked before the reuse branch: "never" means the run does not read a
    # composite either. Consulting one anyway makes the flag a no-op on exactly
    # the runs it exists to rescue - the ones whose last attempt did not finish.
    if options.composite == "never" or (options.composite == "auto" and too_wide):
        log.info(
            "Skipping the mean composite (%.1f Gpx, ~%.0f GB as int16); "
            "maxKelpCount will be streamed from the %d source rasters instead. "
            "Pass --composite always to force writing it.",
            pixels / 1e9,
            pixels * 2 / 1e9,
            len(quarterly),
        )
        return None
    if options.composite == "auto" and too_deep:
        log.info(
            "Skipping the mean composite: %d rasters exceeds the %d that can be "
            "folded into one graph without running out of memory (the grid "
            "itself, at %.1f Gpx, is not the problem). maxKelpCount will be "
            "streamed instead, which gives identical counts. Pass "
            "--composite always to force writing the file.",
            len(quarterly),
            MAX_COMPOSITE_RASTERS,
            pixels / 1e9,
        )
        return None

    if options.reuse_intermediates and out_path.exists():
        mismatch = _grid_mismatch(out_path, grid)
        if mismatch is None:
            log.info("Reusing existing mean composite: %s", out_path)
            return out_path
        log.warning(
            "Ignoring the existing mean composite %s: %s. Rebuilding it.",
            out_path,
            mismatch,
        )

    return composite.mean_composite(
        quarterly,
        grid,
        out_path,
        scale=config.composite_scale,
        force_nodata=config.force_nodata,
        preferred_band=config.preferred_band,
        chunk=options.chunk,
    )


def _grid_mismatch(path: Path, grid: Grid) -> str | None:
    """Why ``path`` cannot stand in for a composite on ``grid``; ``None`` if it can.

    A composite left over from a different extent, CRS or version of the inputs
    is not an error the run can otherwise notice: it is read happily and simply
    yields the wrong counts. Cheap to check, so check it.
    """
    try:
        with rasterio.open(path) as src:
            if src.crs != grid.crs:
                return f"it is {src.crs}, but the analysis grid is {grid.crs}"
            if (src.width, src.height) != (grid.width, grid.height):
                return (
                    f"it is {src.width}x{src.height} px, but the analysis grid "
                    f"is {grid.width}x{grid.height} px"
                )
            if not src.transform.almost_equals(grid.transform, precision=1e-6):
                return "its pixel grid is offset from the analysis grid"
    except rasterio.RasterioIOError as error:
        return f"it could not be opened ({error})"
    return None


def _max_kelp_count(
    config: SensorConfig,
    hexagons: gpd.GeoDataFrame,
    quarterly: list[Path],
    grid: Grid,
    mean_raster: Path | None,
    zones: Zones,
    options: RunOptions,
) -> pl.DataFrame:
    """Pixels per hexagon that ever showed kelp - or, for Landsat, ever could.

    For Planet that means pixels whose detection count reached the threshold in
    at least one year. For the other sensors it comes off the mean composite,
    read from disk when one was written and otherwise averaged from the source
    stack on the fly; both of those routes produce the same counts.

    With ``max_kelp_from_footprint`` (Landsat) it counts every pixel the mean
    composite holds a value for - those with a clear look in at least one
    raster - rather than those whose mean is above zero.
    """
    count_fn = zonal.observed if config.max_kelp_from_footprint else zonal.positive
    if options.reuse_max_kelp_count:
        if "maxKelpCount" not in hexagons.columns:
            raise KeyError(
                f"--reuse-max-kelp-count was given but {config.hex_path} has no "
                f"maxKelpCount field."
            )
        log.info("Reusing maxKelpCount from %s", config.hex_path.name)
        existing = pl.DataFrame(
            {
                ZONE_FIELD: hexagons[ZONE_FIELD].astype(str).tolist(),
                "maxKelpCount": hexagons["maxKelpCount"].tolist(),
            }
        )
        return existing.with_columns(
            pl.col("maxKelpCount").cast(pl.Int64, strict=False).fill_null(0)
        )

    if config.presence_from_detections:
        log.info(
            "Counting pixels detected >= %d times in any year", config.min_detections
        )
        stats = zonal.zonal_presence_stats(
            quarterly,
            zones,
            grid,
            threshold=config.min_detections,
            force_nodata=config.force_nodata,
            preferred_band=config.preferred_band,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
    elif mean_raster is not None:
        stats = zonal.zonal_stats(
            mean_raster,
            zones,
            value_fn=count_fn,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
    else:
        stats = zonal.zonal_stack_stats(
            quarterly,
            zones,
            grid,
            scale=config.composite_scale,
            value_fn=count_fn,
            force_nodata=config.force_nodata,
            preferred_band=config.preferred_band,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
    return stats.select(
        pl.col(ZONE_FIELD),
        pl.col("sum").round().cast(pl.Int64).alias("maxKelpCount"),
    )


def _annual_rasters(
    config: SensorConfig, quarterly: list[Path], options: RunOptions
) -> list[RasterRef]:
    """Locate (building them first, for Landsat) the annual rasters."""
    if config.derive_annual_max:
        _build_annual_maxima(config, quarterly, options)

    found = config.list_rasters(config.annual_dir, config.annual_pattern)
    if not found:
        raise FileNotFoundError(
            f"No annual rasters matching {config.annual_pattern or '*.tif'} in "
            f"{config.annual_dir}"
        )
    refs = rasters.label_by_year(found)
    if not refs:
        raise ValueError(
            f"Could not parse a year from any file name in {config.annual_dir}"
        )
    by_year = rasters.group_by_year(refs)
    log.info(
        "Annual rasters: %d files across %s",
        len(refs),
        ", ".join(f"{year} ({len(group)})" for year, group in by_year.items()),
    )
    for ref in refs:
        log.debug("  %s -> %d", ref.path.name, ref.year)
    return refs


def _build_annual_maxima(
    config: SensorConfig, quarterly: list[Path], options: RunOptions
) -> None:
    """Collapse each year of quarterly rasters into an annual maximum."""
    target_dir = options.annual_max_dir or config.annual_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    by_year = rasters.group_by_year(rasters.label_by_quarter(quarterly))
    if not by_year:
        raise ValueError(
            f"No quarterly raster in {config.quarterly_dir} has a parseable "
            f"YYYY-MM-DD suffix, so annual maxima cannot be built."
        )

    for year, refs in by_year.items():
        out_path = target_dir / ANNUAL_MAX_TEMPLATE.format(year=year)
        if options.reuse_intermediates and out_path.exists():
            log.info("Reusing existing annual max: %s", out_path.name)
            continue
        paths = [ref.path for ref in refs]
        log.info("Building annual max for %d from %d rasters", year, len(paths))
        composite.max_composite(
            paths,
            Grid.union(paths),
            out_path,
            force_nodata=config.force_nodata,
            preferred_band=config.preferred_band,
            chunk=options.chunk,
        )


def _landsat_screening(
    config: SensorConfig,
    quarterly: list[Path],
    zones: Zones,
    eligible: pl.DataFrame,
    options: RunOptions,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Pass/fail from per-quarter observation coverage.

    One zonal pass per quarter gives both halves of what is needed: the count
    of pixels with a clear look (coverage), and the sum of their percent cover
    (that quarter's kelp, for the peak-quarter figure).

    Returns the hexagon-year verdicts and the per hexagon-quarter table behind
    them - every eligible hexagon against every quarter in the data, with
    ``observed``, ``kelp`` (null where nothing was seen) and ``quarter_passed``.
    """
    refs = rasters.label_by_quarter(quarterly)
    if not refs:
        raise ValueError(
            f"No quarterly raster in {config.quarterly_dir} has a parseable "
            f"YYYY-MM-DD suffix; quarterly screening is impossible."
        )

    frames = []
    for index, ref in enumerate(refs, start=1):
        log.info("[%d/%d] coverage %s", index, len(refs), ref.path.name)
        stats = zonal.zonal_stats(
            ref.path,
            zones,
            force_nodata=config.force_nodata,
            preferred_band=config.preferred_band,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
        frames.append(
            stats.select(
                pl.col(ZONE_FIELD),
                pl.lit(ref.year, dtype=pl.Int64).alias("year"),
                pl.lit(ref.quarter, dtype=pl.String).alias("quarter"),
                pl.col("count").alias("observed"),
                pl.col("sum").alias("kelp"),
            )
        )

    coverage = pl.concat(frames)
    quarters = pl.DataFrame(
        {"year": [ref.year for ref in refs], "quarter": [ref.quarter for ref in refs]},
        schema={"year": pl.Int64, "quarter": pl.String},
    )
    by_quarter = quarter_pass_fail(coverage, eligible, quarters)
    return landsat_pass_fail(coverage, eligible, quarters), by_quarter


def _peak_quarter(
    config: SensorConfig, by_quarter: pl.DataFrame, pass_fail: pl.DataFrame
) -> pl.DataFrame:
    """Proxy area of each hexagon-year's best quarter that passed screening.

    Null where the year failed, or where no quarter passed. Ties go to the
    earlier quarter.
    """
    best = (
        by_quarter.filter(pl.col("quarter_passed") & (pl.col("observed") > 0))
        .sort(
            [ZONE_FIELD, "year", "kelp", "quarter"],
            descending=[False, False, True, False],
        )
        .group_by([ZONE_FIELD, "year"], maintain_order=True)
        .first()
        .select(
            ZONE_FIELD,
            "year",
            "quarter",
            (pl.col("kelp") * config.px_scaling_factor).alias("kelp_area_m2"),
        )
    )
    passed = pl.col("passed") == 1
    return (
        pass_fail.join(best, on=[ZONE_FIELD, "year"], how="left")
        .select(
            ZONE_FIELD,
            "year",
            pl.when(passed).then(pl.col("kelp_area_m2")).alias("kelp_area_m2"),
            pl.when(passed).then(pl.col("quarter")).alias("quarter"),
        )
        .sort([ZONE_FIELD, "year"])
    )


def _detected_area(
    config: SensorConfig,
    annual_refs: list[RasterRef],
    zones: Zones,
    eligible: pl.DataFrame,
    pass_fail: pl.DataFrame,
    pixel_area: float,
    options: RunOptions,
) -> pl.DataFrame:
    """Unscaled annual area: pixels with any detection, each a whole pixel.

    The figure earlier Kelp Explorer releases reported, kept for comparison with
    them. Null where the year failed screening.
    """
    frames = []
    for index, ref in enumerate(annual_refs, start=1):
        log.info("[%d/%d] detected count %s", index, len(annual_refs), ref.path.name)
        stats = zonal.zonal_stats(
            ref.path,
            zones,
            value_fn=zonal.positive,
            # Derived annual maxima carry their own int16 nodata; see _annual_sums.
            force_nodata=None if config.derive_annual_max else config.force_nodata,
            preferred_band=config.preferred_band,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
        frames.append(
            stats.select(
                pl.col(ZONE_FIELD),
                pl.lit(ref.year, dtype=pl.Int64).alias("year"),
                pl.col("sum").alias("detected"),
            )
        )

    return (
        pl.concat(frames)
        .join(eligible.select(ZONE_FIELD), on=ZONE_FIELD, how="inner")
        .group_by([ZONE_FIELD, "year"])
        .agg(pl.col("detected").sum())
        .join(pass_fail, on=[ZONE_FIELD, "year"], how="left")
        .select(
            ZONE_FIELD,
            "year",
            pl.when(pl.col("passed") == 1)
            .then(pl.col("detected") * pixel_area)
            .alias("kelp_area_m2"),
        )
        .sort([ZONE_FIELD, "year"])
    )


def _observation_rasters(config: SensorConfig) -> list[Path]:
    """The companion observation-count rasters of a detections sensor."""
    directory = config.observations_dir
    if directory is None:
        raise ValueError(
            f"[{config.name}] presence_from_detections is set but observations_dir "
            f"is not configured."
        )
    paths = config.list_rasters(directory, config.observations_pattern)
    if not paths:
        raise FileNotFoundError(
            f"No observation rasters matching "
            f"{config.observations_pattern or '*.tif'} in {directory}"
        )
    return paths


def _count_observed_as_empty(
    config: SensorConfig,
    zones: Zones,
    grid: Grid,
    max_kelp: pl.DataFrame,
    options: RunOptions,
) -> pl.DataFrame:
    """Give hexagons that were looked at but never detected a count of zero.

    The detections rasters store "no detections" as 0, which is also their
    nodata value, so a pixel that was looked at and held no kelp is masked out
    exactly like one that was never imaged. A hexagon with no detection anywhere
    therefore drops out of ``max_kelp`` altogether and would be reported as never
    observed - across most of the coast, since kelp is the exception. Whether a
    hexagon was looked at is a question for the observation rasters instead: one
    holding a pixel seen ``min_observations`` times in any year was observed,
    and without a qualifying detection its count is 0, not null.
    """
    log.info(
        "Counting pixels observed >= %d times in any year", config.min_observations
    )
    stats = zonal.zonal_presence_stats(
        _observation_rasters(config),
        zones,
        grid,
        threshold=config.min_observations,
        force_nodata=config.force_nodata,
        preferred_band=config.preferred_band,
        block=options.block,
        batch=options.batch,
        workers=options.workers,
    )
    observed = stats.filter(pl.col("sum") > 0).select(ZONE_FIELD)
    unseen = observed.join(max_kelp, on=ZONE_FIELD, how="anti")
    log.info(
        "%d hexagons were observed without a single detection; counting them as 0",
        unseen.height,
    )
    return pl.concat(
        [max_kelp, unseen.with_columns(pl.lit(0, dtype=pl.Int64).alias("maxKelpCount"))]
    )


def _observation_screening(
    config: SensorConfig,
    zones: Zones,
    eligible: pl.DataFrame,
    options: RunOptions,
) -> pl.DataFrame:
    """Pass/fail from the companion observation-count rasters.

    A pixel counts as observed only once it was looked at ``min_observations``
    times. Fewer looks than the detection threshold could never yield kelp, so
    treating such a pixel as observed would let a thin image stack read as
    "looked at, no kelp" rather than as missing data.

    Rasters sharing a year are summed, so regional tiles aggregate correctly.
    """
    paths = _observation_rasters(config)
    refs = rasters.label_by_year(paths)
    if not refs:
        raise ValueError(
            f"Could not parse a year from any file name in {config.observations_dir}"
        )
    log.info("Observation rasters: %d files", len(refs))

    frames = []
    for index, ref in enumerate(refs, start=1):
        log.info("[%d/%d] observations %s", index, len(refs), ref.path.name)
        stats = zonal.zonal_stats(
            ref.path,
            zones,
            value_fn=zonal.at_least(config.min_observations),
            force_nodata=config.force_nodata,
            preferred_band=config.preferred_band,
            block=options.block,
            batch=options.batch,
            workers=options.workers,
        )
        frames.append(
            stats.select(
                pl.col(ZONE_FIELD),
                pl.lit(ref.year, dtype=pl.Int64).alias("year"),
                pl.col("sum").alias("observed"),
            )
        )

    coverage = (
        pl.concat(frames)
        .group_by([ZONE_FIELD, "year"])
        .agg(pl.col("observed").sum())
        .sort([ZONE_FIELD, "year"])
    )
    return annual_coverage_pass_fail(coverage, eligible)


def _annual_sums(
    config: SensorConfig,
    annual_refs: list[RasterRef],
    zones: Zones,
    eligible: pl.DataFrame,
    pass_fail: pl.DataFrame | None,
    options: RunOptions,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Kelp area per hexagon-year, nulled out where the year failed screening.

    Rasters sharing a year are summed together, so a sensor tiled into regional
    products aggregates correctly across tiles.

    A detections sensor totals one of two things per hexagon. With
    ``proxy_area`` (Planet), the detection rate - each pixel's detections over
    its observations that year, read from the paired observations raster - so a
    pixel contributes the share of its clear looks that saw kelp. Without it
    (Sentinel-2 for now), the count of pixels detected ``min_detections`` times,
    each a whole pixel. ``px_scaling_factor`` converts any of these to m2.
    """
    value_fn = (
        zonal.at_least(config.min_detections)
        if config.presence_from_detections
        else None
    )
    partners = (
        rasters.pair_observations(
            [ref.path for ref in annual_refs], _observation_rasters(config)
        )
        if config.proxy_area
        else {}
    )

    # force_nodata describes the *source* rasters. Landsat's annual maxima are
    # not source rasters - the pipeline derives them, writing int16 with
    # composite.INT_NODATA - so forcing the sensor's -128 onto them would leave
    # the real -32768 fill looking like valid data, and it would be summed:
    # 2,000 fill pixels in a hexagon come to -589,816,800 m2 of "kelp".
    annual_nodata = None if config.derive_annual_max else config.force_nodata

    frames = []
    for index, ref in enumerate(annual_refs, start=1):
        log.info("[%d/%d] annual %s", index, len(annual_refs), ref.path.name)
        if config.proxy_area:
            stats = zonal.zonal_rate_stats(
                ref.path,
                partners[ref.path],
                zones,
                preferred_band=config.preferred_band,
                block=options.block,
                batch=options.batch,
                workers=options.workers,
            )
        else:
            stats = zonal.zonal_stats(
                ref.path,
                zones,
                value_fn=value_fn,
                force_nodata=annual_nodata,
                preferred_band=config.preferred_band,
                block=options.block,
                batch=options.batch,
                workers=options.workers,
            )
        frames.append(
            stats.select(
                pl.col(ZONE_FIELD),
                pl.lit(ref.year, dtype=pl.Int64).alias("year"),
                pl.col("count").alias("observed"),
                pl.col("sum").alias("kelp"),
            )
        )

    totals = (
        pl.concat(frames)
        .join(eligible.select(ZONE_FIELD), on=ZONE_FIELD, how="inner")
        .group_by([ZONE_FIELD, "year"])
        .agg(pl.col("observed").sum(), pl.col("kelp").sum())
        .sort([ZONE_FIELD, "year"])
    )

    screening: pl.DataFrame = (
        annual_coverage_pass_fail(
            totals.select(ZONE_FIELD, "year", "observed"), eligible
        )
        if pass_fail is None
        else pass_fail
    )

    # A year with no screening row fails below, which is the safe default but is
    # nearly always a missing input rather than a genuine data-quality verdict.
    unscreened = set(totals["year"].unique()) - set(screening["year"].unique())
    if unscreened:
        log.warning(
            "No coverage information for %s; those years will be blank. Check "
            "that every annual raster has a matching observation raster.",
            ", ".join(str(year) for year in sorted(unscreened)),
        )

    annual = (
        totals.join(screening, on=[ZONE_FIELD, "year"], how="left")
        .with_columns(pl.col("passed").fill_null(0))
        .with_columns(
            pl.when(pl.col("passed") == 1)
            .then(pl.col("kelp") * config.px_scaling_factor)
            .otherwise(None)
            .alias("kelp_area_m2")
        )
        .select(ZONE_FIELD, "year", "kelp_area_m2")
    )
    return annual, screening


# --- Output ----------------------------------------------------------------


def _pivot_years(table: pl.DataFrame, values: str, prefix: str = "") -> pl.DataFrame:
    """Long (GRID_ID, year, value) -> wide, one column per year."""
    if table.is_empty():
        return pl.DataFrame(schema={ZONE_FIELD: pl.String})
    wide = table.pivot(on="year", index=ZONE_FIELD, values=values)
    years = sorted(int(c) for c in wide.columns if c != ZONE_FIELD)
    return wide.select(
        pl.col(ZONE_FIELD),
        *[pl.col(str(year)).alias(f"{prefix}{year}") for year in years],
    ).sort(ZONE_FIELD)


def _write_outputs(
    config: SensorConfig,
    hexagons: gpd.GeoDataFrame,
    statuses: pl.DataFrame,
    pass_fail: pl.DataFrame,
    annual: pl.DataFrame,
    options: RunOptions,
) -> list[Path]:
    annual_wide = _pivot_years(annual, "kelp_area_m2", ANNUAL_COLUMN_PREFIX)
    pass_fail_wide = _pivot_years(pass_fail, "passed")

    # Every hexagon in the layer gets a row in every output, so the map can show
    # where we looked and found too little as well as where we found kelp. Only
    # summarised hexagons have annual or pass/fail values; the rest are nulls,
    # with ``status`` saying why. A summarised hexagon none of whose years
    # survived screening reads the same way, as a row of nulls.
    summarised = statuses.select(ZONE_FIELD)
    summarised.join(annual_wide, on=ZONE_FIELD, how="left").write_csv(config.annual_csv)
    summarised.join(pass_fail_wide, on=ZONE_FIELD, how="left").write_csv(
        config.pass_fail_csv
    )
    statuses.write_csv(config.max_kelp_csv)
    outputs = [config.annual_csv, config.pass_fail_csv, config.max_kelp_csv]

    # Drop any stale maxKelpCount carried in the source layer.
    selected = hexagons.drop(
        columns=[c for c in ("maxKelpCount", "SUM", "status") if c in hexagons.columns]
    )
    joined = attach(selected, statuses.join(annual_wide, on=ZONE_FIELD, how="left"))

    for suffix in options.output_formats:
        outputs.append(write_hexagons(joined, config.output_vector_path(suffix)))

    passed = int(pass_fail["passed"].sum()) if not pass_fail.is_empty() else 0
    total = pass_fail.height
    if total:
        log.info("Pass rate: %d/%d (%.1f%%)", passed, total, 100 * passed / total)
    return outputs


def _write_landsat_extras(
    config: SensorConfig,
    statuses: pl.DataFrame,
    by_quarter: pl.DataFrame,
    peak: pl.DataFrame,
    detected: pl.DataFrame,
) -> list[Path]:
    """Peak-quarter and unscaled annual areas, and the quarterly coverage behind them.

    The per-year tables hold every hexagon, like the other CSVs; the quarterly
    coverage stays long, one row per summarised hexagon-quarter.
    """
    summarised = statuses.select(ZONE_FIELD)
    tables = [
        (config.peak_quarter_csv, peak, "kelp_area_m2", PEAK_COLUMN_PREFIX),
        (config.peak_quarter_which_csv, peak, "quarter", PEAK_WHICH_COLUMN_PREFIX),
        (config.detected_count_csv, detected, "kelp_area_m2", DETECTED_COLUMN_PREFIX),
    ]
    for path, table, values, prefix in tables:
        wide = _pivot_years(table, values, prefix)
        summarised.join(wide, on=ZONE_FIELD, how="left").write_csv(path)

    by_quarter.select(
        ZONE_FIELD,
        "year",
        "quarter",
        pl.col("observed").cast(pl.Int64).alias("clear_pixels"),
        (100 * pl.col("observed") / pl.col("maxKelpCount")).round(1).alias("pct_clear"),
        pl.col("quarter_passed").cast(pl.Int8).alias("quarter_pass"),
        (pl.col("kelp") * config.px_scaling_factor).alias("proxy_m2"),
    ).write_csv(config.quarterly_coverage_csv)
    return [path for path, *_ in tables] + [config.quarterly_coverage_csv]
