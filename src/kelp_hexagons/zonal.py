"""Blockwise zonal statistics over polygon zones.

Replaces ``arcpy.sa.ZonalStatisticsAsTable``. Zones are rasterised onto the value
raster's own grid using the cell-centre rule (``all_touched=False``), which is
what ArcGIS does, and pixels are accumulated per zone with ``np.bincount``.

Work is split into tiles and folded with a dask tree reduction, so memory stays
bounded regardless of raster size.
"""

import logging
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from dask.base import compute
from dask.delayed import delayed
from rasterio import features, windows
from rasterio.windows import Window
from shapely import box

from kelp_hexagons.hexagons import Zones
from kelp_hexagons.rasters import effective_nodata, select_band

log = logging.getLogger(__name__)

#: Tile size (pixels) used to stream a raster.
DEFAULT_BLOCK = 1024

#: Tiles handled by a single dask task.
DEFAULT_BATCH = 8

#: A function mapping valid pixel values to the quantity being summed.
ValueFn = Callable[[np.ndarray], np.ndarray]


def positive(values: np.ndarray) -> np.ndarray:
    """1 where a pixel holds kelp, else 0 (``Con(raster, 1, 0, "VALUE>0")``)."""
    return values > 0


def observed(values: np.ndarray) -> np.ndarray:
    """1 where a pixel carries a real observation (``Con(raster, 1, 0, "VALUE>=0")``)."""
    return values >= 0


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

    batches = [jobs[i : i + batch] for i in range(0, len(jobs), batch)]
    tasks = [
        delayed(_accumulate)(
            raster_path, band, nodata, value_fn, geometries, n_zones, transform, chunk
        )
        for chunk in batches
    ]
    ((counts, sums),) = compute(
        _tree_reduce(tasks), scheduler="threads", num_workers=workers
    )

    frame = pl.DataFrame(
        {
            zones.id_field: zones.ids,
            "count": counts[1:],
            "sum": sums[1:],
        }
    )
    return frame.filter(pl.col("count") > 0)


def _empty_frame(zones: Zones) -> pl.DataFrame:
    return pl.DataFrame(
        schema={zones.id_field: pl.String, "count": pl.Int64, "sum": pl.Float64}
    )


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
            zone_ids = np.asarray(
                features.rasterize(
                    ((geometries[i], int(i) + 1) for i in zone_indices),
                    out_shape=(int(window.height), int(window.width)),
                    transform=windows.transform(window, transform),
                    fill=0,
                    dtype="int32",
                    all_touched=False,
                )
            )
            in_zone = zone_ids > 0
            if not in_zone.any():
                continue

            values = src.read(band, window=window).astype("float32")
            valid = in_zone & np.isfinite(values)
            if nodata is not None:
                valid &= values != np.float32(nodata)
            if not valid.any():
                continue

            flat_zones = zone_ids[valid]
            flat_values = values[valid]
            weights = flat_values if value_fn is None else value_fn(flat_values)
            counts += np.bincount(flat_zones, minlength=n_zones + 1)
            sums += np.bincount(
                flat_zones,
                weights=np.asarray(weights, dtype=np.float64),
                minlength=n_zones + 1,
            )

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
