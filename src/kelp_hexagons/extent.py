"""Kelp extent polygons from the kelp rasters, as GeoParquet.

Replaces the ``PlanetKelpExtent`` notebooks, for every sensor. Which pixels hold
kelp in a year follows the rule the hexagon run uses for that sensor's annual
figures (see :func:`_inputs`):

* Planet and S2 (detection counts): detected at least ``min_detections`` times
  that year.
* Landsat (percent cover): cover above zero in some quarter of the year - the
  pixels its int16 annual-maximum rasters show, and so the pixels that feed the
  hexagon annual sums. Read straight off the quarterly rasters, so no run has
  to have built the annual maxima first.

Two layers can be built:

* the **extent** (the default): kelp in *any* year - the pixel-wise OR of every
  year, which is exactly the union of the annual layer. For the detection
  sensors that is also the footprint ``maxKelpCount`` counts; Landsat's
  ``maxKelpCount`` comes off a mean composite instead, which is a smaller set.
* the **annual extent**: kelp per year, one set of polygons per year with a
  ``year`` column.

Polygons are in the rasters' own CRS: EPSG:3005 for Planet and S2, UTM 9N for
the Landsat archive.

Regions overlap, so they are OR'd rather than stacked, and their grids differ by
sub-pixel amounts, so each is snapped onto the union grid with nearest-neighbour
reads - which, the CRS and pixel size matching, is all a reprojection would do.

Nothing coast-wide is held in memory. The grid is cut into tiles, each tile is
polygonized on its own, and only the polygons that reach a tile's edge are kept
back to be unioned at the end, so a patch spanning a seam comes out whole.
"""

import concurrent.futures as cf
import logging
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features, windows
from rasterio.windows import Window

from kelp_hexagons import rasters
from kelp_hexagons.config import SensorConfig
from kelp_hexagons.grid import Grid
from kelp_hexagons.zonal import _aligned_readers, _intersects, _stack_sources, _tiles

log = logging.getLogger(__name__)

#: Tile size, in pixels, that the grid is polygonized in.
DEFAULT_TILE = 4096

#: GDAL block cache per worker, in MB. GDAL's default is 5% of RAM *per
#: process*, which across a pool of 24 claims more than the machine has: a tile
#: reads through up to 15 Planet rasters at once, and uncapped a worker peaks near
#: 1.9 GB where 64 MB of cache brings it to ~0.6 GB at the same speed.
WORKER_GDAL_CACHE_MB = 64

#: Memory budgeted per worker when choosing how many to start - the ~0.6 GB a
#: worker on the busiest coastal tiles peaks at, with headroom.
WORKER_MEMORY = 1 << 30

#: Pixel connectivity used when tracing polygons. 8 joins pixels that touch
#: only at a corner, which is how a kelp bed reads by eye.
CONNECTIVITY = 8

#: Layer key for the all-years extent; the annual layers are keyed by year.
ALL_YEARS = None


@dataclass(frozen=True)
class Presence:
    """When a pixel value counts as kelp; picklable, so workers can take it."""

    threshold: float
    #: ``>`` rather than ``>=``.
    strict: bool = False
    #: Truncate toward zero first, as the int16 derived rasters do.
    truncate: bool = False

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if self.truncate:
            values = np.trunc(values)
        return values > self.threshold if self.strict else values >= self.threshold

    def describe(self) -> str:
        op = ">" if self.strict else ">="
        return f"{op} {self.threshold:g}"


@dataclass(frozen=True)
class ExtentOptions:
    """Knobs for :func:`build_extent`."""

    #: Build one layer per year rather than the any-year extent.
    annual: bool = False
    #: Output file; ``None`` uses :func:`extent_path`.
    output: Path | None = None
    tile: int = DEFAULT_TILE
    #: Worker processes; ``None`` lets the pool pick, 1 runs in-process.
    workers: int | None = None


def extent_path(config: SensorConfig, annual: bool = False) -> Path:
    """Default output, e.g. ``outputs/Planet_Kelp_Extent_Annual.parquet``.

    Unlabelled by hexagon size, like the mean composite: the extent comes from
    the rasters alone and is the same whichever grid the hexagons use.
    """
    suffix = "_Annual" if annual else ""
    return config.output_dir / f"{config.name.capitalize()}_Kelp_Extent{suffix}.parquet"


def build_extent(
    config: SensorConfig, options: ExtentOptions | None = None
) -> gpd.GeoDataFrame:
    """Polygonize the kelp extent and write it as GeoParquet.

    Columns are ``geometry`` and ``area_m2``, plus ``year`` for the annual layer.
    """
    options = options or ExtentOptions()
    started = time.perf_counter()
    refs, presence, label = _inputs(config)
    by_year = rasters.group_by_year(refs)
    log.info(
        "%s rasters: %d files across %d years, %d-%d",
        label.capitalize(),
        len(refs),
        len(by_year),
        min(by_year),
        max(by_year),
    )

    ordered = [ref.path for group in by_year.values() for ref in group]
    grid = Grid.union(ordered)
    sources = _stack_sources(ordered, config.preferred_band, config.force_nodata)
    # Which layer each source feeds: its own year, or the single any-year layer.
    keys = [
        year if options.annual else ALL_YEARS
        for year, group in by_year.items()
        for _ in group
    ]
    log.info(
        "Extent grid: %d x %d px at %s m, %s; kelp at %s %s%s",
        grid.width,
        grid.height,
        grid.resolution[0],
        grid.crs,
        presence.describe(),
        label,
        ", per year" if options.annual else ", in any year",
    )

    jobs = _plan(grid, sources, options.tile)
    interior, edge = _polygonize(jobs, sources, keys, grid, presence, options.workers)

    frames = []
    layer_keys = list(by_year) if options.annual else [ALL_YEARS]
    for key in layer_keys:
        frame = _layer(interior.get(key, []), edge.get(key, []), grid)
        if frame.empty:
            continue
        label = key if key is not ALL_YEARS else "all years"
        log.info(
            "%s: %d polygons, %.2f km2",
            label,
            len(frame),
            frame["area_m2"].sum() / 1e6,
        )
        if options.annual:
            frame.insert(0, "year", np.int16(key))
        frames.append(frame)

    columns = (["year"] if options.annual else []) + ["geometry", "area_m2"]
    result = (
        gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=grid.crs)
        if frames
        else gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=grid.crs)
    )[columns]

    output = options.output or extent_path(config, options.annual)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output)
    log.info(
        "Wrote %d polygons to %s in %.1f s",
        len(result),
        output,
        time.perf_counter() - started,
    )
    return result


def _inputs(config: SensorConfig) -> tuple[list[rasters.RasterRef], Presence, str]:
    """The rasters to trace, each labelled with its year, and what counts as kelp.

    Mirrors the rasters and rule behind the hexagon run's annual figures.
    """
    first_year = config.first_year
    if config.presence_from_detections:
        directory, pattern = config.annual_dir, config.annual_pattern
        refs = _listed(directory, pattern, first_year, rasters.label_by_year)
        return refs, Presence(config.min_detections), "detections"

    if config.derive_annual_max:
        # Landsat. Kelp in a year is a positive annual maximum, and the maximum
        # is positive exactly when some quarter is - after the truncation to
        # int16 the derived annual rasters go through, which turns 0.4% to 0.
        directory, pattern = config.quarterly_dir, config.file_pattern
        refs = _listed(directory, pattern, first_year, rasters.label_by_quarter)
        return refs, Presence(0, strict=True, truncate=True), "% cover"

    # Cover rasters shipped annual (the S2 v1/v2 layout): any positive cover is
    # summed into the hexagon totals, so any positive cover is kelp here.
    directory, pattern = config.annual_dir, config.annual_pattern
    refs = _listed(directory, pattern, first_year, rasters.label_by_year)
    return refs, Presence(0, strict=True), "cover"


def _listed(
    directory: Path, pattern: str | None, first_year: int | None, label
) -> list[rasters.RasterRef]:
    if not directory.exists():
        raise FileNotFoundError(f"Raster directory does not exist: {directory}")
    refs = label(rasters.list_rasters(directory, pattern, first_year))
    if not refs:
        raise FileNotFoundError(
            f"No rasters matching {pattern or '*.tif'} with a date in the name "
            f"in {directory}"
        )
    return refs


# --- Tiling ----------------------------------------------------------------

#: (tile window, indices of the sources that reach it)
_Job = tuple[Window, list[int]]


def _plan(grid: Grid, sources, tile: int) -> list[_Job]:
    """The tiles some raster reaches; the open ocean in between is never read."""
    jobs = []
    for window in _tiles(grid.width, grid.height, tile):
        bounds = windows.bounds(window, grid.transform)
        reaching = [
            index
            for index, source in enumerate(sources)
            if _intersects(bounds, source.bounds)
        ]
        if reaching:
            jobs.append((window, reaching))
    log.info("Polygonizing %d tiles of %d px that hold data", len(jobs), tile)
    return jobs


def _polygonize(
    jobs: list[_Job],
    sources,
    keys: list,
    grid: Grid,
    presence: Presence,
    workers: int | None,
) -> tuple[dict, dict]:
    """Run the tiles, collecting interior and edge polygons per layer.

    One tile per task: opening the rasters again is cheap next to reading a
    tile through them, and Landsat's small grid needs the finer split to keep
    every worker busy.
    """
    interior: dict = defaultdict(list)
    edge: dict = defaultdict(list)
    args = [(sources, keys, grid, presence, job) for job in jobs]

    def collect(results) -> None:
        for done, (inner, outer) in enumerate(results, 1):
            for key, geoms in inner.items():
                interior[key].extend(geoms)
            for key, geoms in outer.items():
                edge[key].extend(geoms)
            if done % 50 == 0 or done == len(jobs):
                log.info(
                    "  %d/%d tiles | %d interior + %d edge polygons",
                    done,
                    len(jobs),
                    sum(map(len, interior.values())),
                    sum(map(len, edge.values())),
                )

    workers = workers or _default_workers(len(jobs))
    if workers == 1:
        collect(map(_polygonize_tile, args))
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(_polygonize_tile, args))
    return interior, edge


def _default_workers(tasks: int) -> int:
    """One worker per CPU, as far as half the machine's memory stretches."""
    workers = os.cpu_count() or 1
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        workers = min(workers, max(1, memory // 2 // WORKER_MEMORY))
    except ValueError, OSError, AttributeError:  # pragma: no cover - not POSIX
        pass
    return max(1, min(workers, tasks))


def _polygonize_tile(args) -> tuple[dict, dict]:
    """Polygonize one tile, splitting polygons by whether they hit its edge.

    Runs in a worker process, so it takes and returns only picklable values.
    """
    sources, keys, grid, presence, (window, source_indices) = args
    interior: dict = {}
    edge: dict = {}

    masks: dict = {}
    with (
        rasterio.Env(GDAL_CACHEMAX=WORKER_GDAL_CACHE_MB),
        _aligned_readers(sources, grid) as read,
    ):
        for index in source_indices:
            values, valid = read(index, window)
            present = valid & presence(values)
            key = keys[index]
            masks[key] = present if key not in masks else masks[key] | present

    transform = windows.transform(window, grid.transform)
    for key, mask in masks.items():
        interior[key], edge[key] = _trace(mask, transform)
    return interior, edge


def _trace(mask: np.ndarray, transform) -> tuple[list, list]:
    """Polygons of one tile's kelp mask, as (interior, touching the tile edge)."""
    if not mask.any():
        return [], []
    data = mask.astype(np.uint8)  # rasterio will not trace a bool array
    height, width = data.shape
    res_x, res_y = transform.a, -transform.e

    interior, edge = [], []
    for geom, _ in features.shapes(
        data, mask=mask, transform=transform, connectivity=CONNECTIVITY
    ):
        polygon = shapely.geometry.shape(geom)
        # Measured in pixels, so floating-point drift cannot hide a contact.
        shell = np.asarray(geom["coordinates"][0])
        cols = (shell[:, 0] - transform.c) / res_x
        rows = (transform.f - shell[:, 1]) / res_y
        on_edge = (
            cols.min() <= 0
            or rows.min() <= 0
            or cols.max() >= width
            or rows.max() >= height
        )
        (edge if on_edge else interior).append(polygon)
    return interior, edge


def _layer(interior: Sequence, edge: Sequence, grid: Grid) -> gpd.GeoDataFrame:
    """Join the seam-crossing polygons and tidy one layer into a frame."""
    geoms = list(interior)
    if edge:
        geoms.extend(shapely.get_parts(shapely.union_all(edge)))

    frame = gpd.GeoDataFrame(geometry=geoms, crs=grid.crs)
    # 8-connectivity traces beds that meet at a corner as one ring touching
    # itself there, which GEOS calls invalid. Repair keeping polygons only.
    invalid = ~frame.geometry.is_valid
    if invalid.any():
        log.debug("Repairing %d self-touching polygons", int(invalid.sum()))
        frame.loc[invalid, "geometry"] = shapely.make_valid(
            frame.geometry[invalid].values, method="structure", keep_collapsed=False
        )
    frame = frame[~frame.geometry.is_empty]
    frame["area_m2"] = frame.area
    return frame.reset_index(drop=True)
