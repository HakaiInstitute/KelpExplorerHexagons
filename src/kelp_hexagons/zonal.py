"""Blockwise zonal statistics over polygon zones.

Replaces ``arcpy.sa.ZonalStatisticsAsTable``. Zones are rasterised onto the value
raster's own grid using the cell-centre rule (``all_touched=False``), which is
what ArcGIS does, and pixels are accumulated per zone with ``np.bincount``.

Work is split into tiles and folded with a dask tree reduction, so memory stays
bounded regardless of raster size.
"""

import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from dask.base import compute
from dask.delayed import delayed
from rasterio import features, windows
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely import box

from kelp_hexagons.composite import INT16_MAX, INT16_MIN
from kelp_hexagons.grid import Grid, oriented_bounds
from kelp_hexagons.hexagons import Zones
from kelp_hexagons.rasters import effective_nodata, select_band

log = logging.getLogger(__name__)

#: Tile size (pixels) used to stream a raster.
DEFAULT_BLOCK = 1024

#: Tiles handled by a single dask task.
DEFAULT_BATCH = 8

#: A function mapping valid pixel values to the quantity being summed.
ValueFn = Callable[[np.ndarray], np.ndarray]

#: Descriptors reserved for everything that is not a raster in a stack task:
#: the interpreter, the hexagon layer, the outputs, GDAL's own bookkeeping.
FD_HEADROOM = 256

#: Share of the descriptor limit one computation may claim.
FD_SHARE = 0.8


def _descriptor_limit() -> int | None:
    """The process's soft open-file limit, or ``None`` where it cannot be read."""
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except ImportError, AttributeError, OSError, ValueError:  # pragma: no cover
        return None
    if soft in (-1, None):  # RLIM_INFINITY
        return None
    return int(soft)


def _fd_safe_workers(requested: int | None, per_task: int) -> int | None:
    """Cap the thread count so open rasters cannot exhaust the descriptor limit.

    A stack task keeps one handle open per raster it touches for as long as it
    runs, so descriptors scale with ``threads x rasters`` rather than with
    either alone. Streaming the 169-raster Landsat archive on 24 threads peaks
    at ~3,500 open files: harmless against a 1,048,576 limit, and an immediate
    "Too many open files" against the common default of 1,024.

    Trading threads for descriptors is the safe direction - a slower run beats
    one that dies partway - but it is worth saying out loud, since raising the
    limit gets the speed back.
    """
    if per_task <= 0:
        return requested
    soft = _descriptor_limit()
    if soft is None:
        return requested

    budget = int(soft * FD_SHARE) - FD_HEADROOM
    allowed = max(1, budget // per_task)
    ceiling = requested if requested is not None else (os.cpu_count() or 1)
    if allowed >= ceiling:
        return requested

    log.warning(
        "Limiting this stage to %d worker thread(s): %d rasters at %d threads "
        "would hold up to %d files open, over the %d this process may have. "
        "Raise it (ulimit -n) to run wider.",
        allowed,
        per_task,
        ceiling,
        ceiling * per_task,
        soft,
    )
    return allowed


def positive(values: np.ndarray) -> np.ndarray:
    """1 where a pixel holds kelp, else 0 (``Con(raster, 1, 0, "VALUE>0")``)."""
    return values > 0


def observed(values: np.ndarray) -> np.ndarray:
    """1 where a pixel carries a real observation (``Con(raster, 1, 0, "VALUE>=0")``)."""
    return values >= 0


def at_least(threshold: float) -> ValueFn:
    """1 where a pixel reaches ``threshold``, else 0.

    Used to turn Planet's integer detection and observation counts into the
    binary layers the hexagon totals are taken over.
    """

    def reached(values: np.ndarray) -> np.ndarray:
        return values >= threshold

    return reached


def zonal_stack_stats(
    paths: list[Path],
    zones: Zones,
    grid: Grid,
    *,
    scale: float = 1.0,
    value_fn: ValueFn | None = None,
    force_nodata: float | None = None,
    preferred_band: str | None = None,
    block: int = DEFAULT_BLOCK,
    batch: int = DEFAULT_BATCH,
    workers: int | None = None,
) -> pl.DataFrame:
    """Per-zone ``count`` and ``sum`` over the *mean* of a raster stack.

    Equivalent to compositing ``paths`` with :func:`composite.mean_composite` and
    running :func:`zonal_stats` on the result, but the composite is never
    materialised - each tile is averaged in memory and consumed immediately.

    This is what makes sensors like Planet tractable: their regional rasters span
    the whole coast, so a single composite would be tens of gigapixels, while the
    hexagons touch only a few percent of that extent. Tiles that miss every
    hexagon, or every raster, are skipped outright.

    Values are scaled and truncated to int16 exactly as the written composite is,
    so both routes agree pixel for pixel.
    """
    plan = _plan_stack(paths, zones, grid, preferred_band, force_nodata, block)
    if plan is None:
        return _empty_frame(zones)

    n_zones = len(zones)
    batches = _batches(plan.jobs, batch)
    tasks = [
        delayed(_accumulate_stack)(
            plan.sources, value_fn, plan.geometries, n_zones, grid, scale, chunk
        )
        for chunk in batches
    ]
    return _reduce_to_frame(tasks, zones, _fd_safe_workers(workers, len(plan.sources)))


def zonal_presence_stats(
    paths: list[Path],
    zones: Zones,
    grid: Grid,
    *,
    threshold: float,
    force_nodata: float | None = None,
    preferred_band: str | None = None,
    block: int = DEFAULT_BLOCK,
    batch: int = DEFAULT_BATCH,
    workers: int | None = None,
) -> pl.DataFrame:
    """Per-zone count of pixels that reach ``threshold`` in *any* raster.

    The stack is OR-folded pixel by pixel, so ``sum`` is the number of pixels a
    hexagon ever held kelp in - Planet's ``maxKelpCount``. ``count`` is the
    number of pixels with a valid reading in at least one raster.

    Like :func:`zonal_stack_stats` nothing is materialised: each tile is folded
    in memory and discarded, and tiles that miss every hexagon or every raster
    are never read.
    """
    plan = _plan_stack(paths, zones, grid, preferred_band, force_nodata, block)
    if plan is None:
        return _empty_frame(zones)

    n_zones = len(zones)
    batches = _batches(plan.jobs, batch)
    tasks = [
        delayed(_accumulate_presence)(
            plan.sources, plan.geometries, n_zones, grid, threshold, chunk
        )
        for chunk in batches
    ]
    return _reduce_to_frame(tasks, zones, _fd_safe_workers(workers, len(plan.sources)))


def zonal_stats(
    raster_path: Path,
    zones: Zones,
    *,
    value_fn: ValueFn | None = None,
    force_nodata: float | None = None,
    preferred_band: str | None = None,
    block: int = DEFAULT_BLOCK,
    batch: int = DEFAULT_BATCH,
    workers: int | None = None,
) -> pl.DataFrame:
    """Per-zone ``count`` and ``sum`` for one raster.

    ``count`` is the number of valid (non-nodata) pixels whose centre falls in
    the zone; ``sum`` totals ``value_fn(values)``, or the raw values when
    ``value_fn`` is ``None``.

    Only zones with at least one valid pixel are returned - matching ArcGIS,
    which emits no table row for a zone that is entirely nodata. Downstream QA
    logic depends on that distinction.
    """
    raster_path = Path(raster_path)
    with rasterio.open(raster_path) as src:
        band = select_band(src, preferred_band)
        nodata = effective_nodata(src, force_nodata)
        geometries, tree = zones.for_crs(src.crs)
        transform = src.transform

        tiles = list(_tiles(src.width, src.height, block))
        candidates = _candidates_per_tile(tiles, transform, tree)

    jobs = [(tiles[i], idx) for i, idx in candidates.items()]
    n_zones = len(zones)
    if not jobs:
        log.warning("%s does not intersect any hexagon", raster_path.name)
        return _empty_frame(zones)

    tasks = [
        delayed(_accumulate)(
            raster_path, band, nodata, value_fn, geometries, n_zones, transform, chunk
        )
        for chunk in _batches(jobs, batch)
    ]
    return _reduce_to_frame(tasks, zones, workers)


def zonal_rate_stats(
    detections_path: Path,
    observations_path: Path,
    zones: Zones,
    *,
    preferred_band: str | None = None,
    block: int = DEFAULT_BLOCK,
    batch: int = DEFAULT_BATCH,
    workers: int | None = None,
) -> pl.DataFrame:
    """Per-zone ``count`` and ``sum`` of each pixel's detection rate.

    The rate is detections / observations, pixel by pixel, over one detections
    raster and its companion observations raster - the share of a pixel's clear
    looks that saw kelp, which times the pixel's area is its proxy area.
    ``count`` is the number of pixels looked at least once.

    The detections rasters store "no detections" as their nodata value, so a
    detections nodata pixel under a valid observation counts as rate 0. A pixel
    with no valid observation is skipped, whatever its detections say.

    The two rasters must share a grid, as the Planet and Sentinel-2 products do;
    anything else is refused rather than resampled.
    """
    detections_path = Path(detections_path)
    observations_path = Path(observations_path)
    with (
        rasterio.open(detections_path) as det,
        rasterio.open(observations_path) as obs,
    ):
        if (det.width, det.height, det.transform, det.crs) != (
            obs.width,
            obs.height,
            obs.transform,
            obs.crs,
        ):
            raise ValueError(
                f"{detections_path.name} and {observations_path.name} are not on "
                f"the same grid; a detection rate needs them pixel-aligned"
            )
        det_band = select_band(det, preferred_band)
        obs_band = select_band(obs, preferred_band)
        det_nodata = det.nodata
        obs_nodata = obs.nodata
        geometries, tree = zones.for_crs(det.crs)
        transform = det.transform
        tiles = list(_tiles(det.width, det.height, block))
        candidates = _candidates_per_tile(tiles, transform, tree)

    jobs = [(tiles[i], idx) for i, idx in candidates.items()]
    if not jobs:
        log.warning("%s does not intersect any hexagon", detections_path.name)
        return _empty_frame(zones)

    tasks = [
        delayed(_accumulate_rate)(
            (detections_path, det_band, det_nodata),
            (observations_path, obs_band, obs_nodata),
            geometries,
            len(zones),
            transform,
            chunk,
        )
        for chunk in _batches(jobs, batch)
    ]
    return _reduce_to_frame(tasks, zones, workers)


def _empty_frame(zones: Zones) -> pl.DataFrame:
    return pl.DataFrame(
        schema={zones.id_field: pl.String, "count": pl.Int64, "sum": pl.Float64}
    )


def _batches(jobs: Sequence, batch: int) -> list[Sequence]:
    """Split the tile jobs into the units a single dask task handles."""
    return [jobs[i : i + batch] for i in range(0, len(jobs), batch)]


def _reduce_to_frame(tasks: list, zones: Zones, workers: int | None) -> pl.DataFrame:
    """Fold the delayed partials and label the result with the zone ids."""
    ((counts, sums),) = compute(
        _tree_reduce(tasks), scheduler="threads", num_workers=workers
    )
    frame = pl.DataFrame(
        {zones.id_field: zones.ids, "count": counts[1:], "sum": sums[1:]}
    )
    return frame.filter(pl.col("count") > 0)


def _tiles(width: int, height: int, block: int) -> Iterator[Window]:
    """Non-overlapping tiles covering a raster."""
    for row in range(0, height, block):
        for col in range(0, width, block):
            yield Window(col, row, min(block, width - col), min(block, height - row))


def _candidates_per_tile(
    tiles: Sequence[Window], transform, tree
) -> dict[int, np.ndarray]:
    """Map tile index -> indices of zones whose bounding box hits that tile."""
    if not tiles:
        return {}
    boxes = np.array(
        [box(*windows.bounds(window, transform)) for window in tiles], dtype=object
    )
    tile_idx, zone_idx = tree.query(boxes)
    grouped: dict[int, list[int]] = defaultdict(list)
    for tile, zone in zip(tile_idx.tolist(), zone_idx.tolist()):
        grouped[tile].append(zone)
    return {
        tile: np.array(zone_list, dtype=np.int64) for tile, zone_list in grouped.items()
    }


def _rasterize_zones(
    geometries: np.ndarray, zone_indices: np.ndarray, window: Window, transform
) -> np.ndarray:
    """Burn the candidate zones onto a tile; 0 means "no zone"."""
    return np.asarray(
        features.rasterize(
            ((geometries[i], int(i) + 1) for i in zone_indices),
            out_shape=(int(window.height), int(window.width)),
            transform=windows.transform(window, transform),
            fill=0,
            dtype="int32",
            all_touched=False,
        )
    )


def _tally(
    counts: np.ndarray,
    sums: np.ndarray,
    flat_zones: np.ndarray,
    flat_values: np.ndarray,
    value_fn: ValueFn | None,
) -> None:
    """Add one tile's selected pixels to the running per-zone totals."""
    weights = flat_values if value_fn is None else value_fn(flat_values)
    counts += np.bincount(flat_zones, minlength=counts.size)
    sums += np.bincount(
        flat_zones,
        weights=np.asarray(weights, dtype=np.float64),
        minlength=sums.size,
    )


def _accumulate(
    raster_path: Path,
    band: int,
    nodata: float | None,
    value_fn: ValueFn | None,
    geometries: np.ndarray,
    n_zones: int,
    transform,
    jobs: Sequence[tuple[Window, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate counts and sums for a batch of tiles.

    Index 0 of each returned array is the "no zone" bucket and is discarded.
    """
    counts = np.zeros(n_zones + 1, dtype=np.int64)
    sums = np.zeros(n_zones + 1, dtype=np.float64)

    with rasterio.open(raster_path) as src:
        for window, zone_indices in jobs:
            zone_ids = _rasterize_zones(geometries, zone_indices, window, transform)
            in_zone = zone_ids > 0
            if not in_zone.any():
                continue

            values = src.read(band, window=window).astype("float32")
            valid = in_zone & np.isfinite(values)
            if nodata is not None:
                valid &= values != np.float32(nodata)
            if not valid.any():
                continue

            _tally(counts, sums, zone_ids[valid], values[valid], value_fn)

    return counts, sums


def _accumulate_rate(
    detections: tuple[Path, int, float | None],
    observations: tuple[Path, int, float | None],
    geometries: np.ndarray,
    n_zones: int,
    transform,
    jobs: Sequence[tuple[Window, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate detections / observations per zone for a batch of tiles."""
    counts = np.zeros(n_zones + 1, dtype=np.int64)
    sums = np.zeros(n_zones + 1, dtype=np.float64)
    det_path, det_band, det_nodata = detections
    obs_path, obs_band, obs_nodata = observations

    with rasterio.open(det_path) as det_src, rasterio.open(obs_path) as obs_src:
        for window, zone_indices in jobs:
            zone_ids = _rasterize_zones(geometries, zone_indices, window, transform)
            in_zone = zone_ids > 0
            if not in_zone.any():
                continue

            looks = obs_src.read(obs_band, window=window).astype("float64")
            looked = in_zone & np.isfinite(looks) & (looks > 0)
            if obs_nodata is not None:
                looked &= looks != obs_nodata
            if not looked.any():
                continue

            hits = det_src.read(det_band, window=window).astype("float64")
            no_hits = ~np.isfinite(hits)
            if det_nodata is not None:
                no_hits |= hits == det_nodata
            hits[no_hits] = 0.0

            rate = hits[looked] / looks[looked]
            _tally(counts, sums, zone_ids[looked], rate, None)

    return counts, sums


@dataclass(frozen=True)
class _StackSource:
    """One raster of a stack, with the metadata needed to read it repeatedly."""

    path: Path
    bounds: tuple[float, float, float, float]
    band: int
    nodata: float | None


def _stack_sources(
    paths: list[Path], preferred_band: str | None, force_nodata: float | None
) -> list[_StackSource]:
    """Read each raster's header once, up front."""
    sources = []
    for path in paths:
        with rasterio.open(path) as src:
            sources.append(
                _StackSource(
                    path=Path(path),
                    bounds=oriented_bounds(src),
                    band=select_band(src, preferred_band),
                    nodata=effective_nodata(src, force_nodata),
                )
            )
    return sources


def _intersects(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """True when two (left, bottom, right, top) boxes overlap."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@dataclass(frozen=True)
class _StackPlan:
    """The tiles of a raster stack worth reading, and what to read them with."""

    sources: list[_StackSource]
    geometries: np.ndarray
    #: (window, zone indices, source indices) per tile that holds both.
    jobs: list[tuple[Window, np.ndarray, list[int]]]


def _plan_stack(
    paths: list[Path],
    zones: Zones,
    grid: Grid,
    preferred_band: str | None,
    force_nodata: float | None,
    block: int,
) -> _StackPlan | None:
    """Work out which tiles hold both hexagons and data; ``None`` if none do."""
    if not paths:
        raise ValueError("Cannot compute stack statistics without any rasters")

    geometries, tree = zones.for_crs(grid.crs)
    sources = _stack_sources(paths, preferred_band, force_nodata)

    tiles = list(_tiles(grid.width, grid.height, block))
    candidates = _candidates_per_tile(tiles, grid.transform, tree)

    jobs = []
    for tile_index, zone_indices in candidates.items():
        window = tiles[tile_index]
        tile_bounds = windows.bounds(window, grid.transform)
        overlapping = [
            index
            for index, source in enumerate(sources)
            if _intersects(tile_bounds, source.bounds)
        ]
        if overlapping:
            jobs.append((window, zone_indices, overlapping))

    if not jobs:
        log.warning("No hexagon overlaps any of the %d rasters", len(paths))
        return None

    log.info(
        "Streaming %d of %d tiles that hold both hexagons and data",
        len(jobs),
        len(tiles),
    )
    return _StackPlan(sources=sources, geometries=geometries, jobs=jobs)


@contextmanager
def _aligned_readers(sources: Sequence[_StackSource], grid: Grid):
    """Yield a reader that pulls a stack source onto the analysis grid.

    Each source is opened at most once per task and stays open until the caller
    is done with it. The reader returns the tile's values alongside a validity
    mask, so nodata handling lives in one place.
    """
    with ExitStack() as stack:
        readers: dict[int, WarpedVRT] = {}

        def read(index: int, window: Window) -> tuple[np.ndarray, np.ndarray]:
            source = sources[index]
            vrt = readers.get(index)
            if vrt is None:
                dataset = stack.enter_context(rasterio.open(source.path))
                vrt = stack.enter_context(
                    WarpedVRT(
                        dataset,
                        crs=grid.crs,
                        transform=grid.transform,
                        width=grid.width,
                        height=grid.height,
                        resampling=Resampling.nearest,
                        src_nodata=source.nodata,
                        nodata=source.nodata,
                    )
                )
                readers[index] = vrt

            values = vrt.read(source.band, window=window).astype("float32")
            valid = np.isfinite(values)
            if source.nodata is not None:
                valid &= values != np.float32(source.nodata)
            return values, valid

        yield read


def _accumulate_presence(
    sources: Sequence[_StackSource],
    geometries: np.ndarray,
    n_zones: int,
    grid: Grid,
    threshold: float,
    jobs: Sequence[tuple[Window, np.ndarray, list[int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """OR-fold "reached the threshold" over a raster stack, tile by tile."""
    counts = np.zeros(n_zones + 1, dtype=np.int64)
    sums = np.zeros(n_zones + 1, dtype=np.float64)

    with _aligned_readers(sources, grid) as read:
        for window, zone_indices, source_indices in jobs:
            zone_ids = _rasterize_zones(
                geometries, zone_indices, window, grid.transform
            )
            in_zone = zone_ids > 0
            if not in_zone.any():
                continue

            observed_here = np.zeros(zone_ids.shape, dtype=bool)
            present = np.zeros(zone_ids.shape, dtype=bool)
            for index in source_indices:
                values, valid = read(index, window)
                observed_here |= valid
                present |= valid & (values >= threshold)

            selected = in_zone & observed_here
            if not selected.any():
                continue

            _tally(counts, sums, zone_ids[selected], present[selected], None)

    return counts, sums


def _accumulate_stack(
    sources: Sequence[_StackSource],
    value_fn: ValueFn | None,
    geometries: np.ndarray,
    n_zones: int,
    grid: Grid,
    scale: float,
    jobs: Sequence[tuple[Window, np.ndarray, list[int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Average a raster stack tile by tile and accumulate it per zone."""
    counts = np.zeros(n_zones + 1, dtype=np.int64)
    sums = np.zeros(n_zones + 1, dtype=np.float64)

    with _aligned_readers(sources, grid) as read:
        for window, zone_indices, source_indices in jobs:
            zone_ids = _rasterize_zones(
                geometries, zone_indices, window, grid.transform
            )
            in_zone = zone_ids > 0
            if not in_zone.any():
                continue

            total: np.ndarray | None = None
            count: np.ndarray | None = None
            for index in source_indices:
                values, valid = read(index, window)
                contribution = np.where(valid, values, np.float32(0))
                total = contribution if total is None else total + contribution
                count = valid.astype(np.int32) if count is None else count + valid

            if total is None or count is None:
                continue
            selected = in_zone & (count > 0)
            if not selected.any():
                continue

            # float32 / int32 promotes to float64, matching mean_composite, so
            # the truncation below lands on the same integers either way.
            mean = np.divide(
                total,
                count,
                out=np.full(total.shape, np.nan, dtype=np.float64),
                where=count > 0,
            )
            values = np.clip(np.trunc(mean * scale), INT16_MIN, INT16_MAX)

            _tally(counts, sums, zone_ids[selected], values[selected], value_fn)

    return counts, sums


def _add(
    left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    return left[0] + right[0], left[1] + right[1]


def _tree_reduce(tasks: list):
    """Pairwise-reduce delayed partials so intermediates can be freed early."""
    while len(tasks) > 1:
        merged = [
            delayed(_add)(tasks[i], tasks[i + 1]) for i in range(0, len(tasks) - 1, 2)
        ]
        if len(tasks) % 2:
            merged.append(tasks[-1])
        tasks = merged
    return tasks[0]
