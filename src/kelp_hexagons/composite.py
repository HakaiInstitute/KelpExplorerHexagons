"""Lazy multi-raster composites (mean, maximum) built with rioxarray + dask.

Replaces ``arcpy.sa.CellStatistics``. Every input is exposed on the shared
analysis :class:`~kelp_hexagons.grid.Grid` through a :class:`WarpedVRT`, so the
stack is aligned without materialising anything, and the reduction streams block
by block.
"""

import logging
import os
import threading
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
import rioxarray  # also registers the .rio accessor used below
import xarray as xr
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from kelp_hexagons.grid import Grid
from kelp_hexagons.rasters import effective_nodata, select_band

log = logging.getLogger(__name__)

#: Nodata written to the derived integer rasters.
INT_NODATA = -32768

#: Range the derived rasters are clipped to. Shared with the streaming zonal
#: path so both routes truncate identically.
INT16_MIN = np.iinfo(np.int16).min + 1
INT16_MAX = np.iinfo(np.int16).max

#: Default dask chunk size (pixels) for composite reads and writes.
DEFAULT_CHUNK = 1024


def _open_aligned(
    stack: ExitStack,
    path: Path,
    grid: Grid,
    *,
    force_nodata: float | None,
    preferred_band: str | None,
    chunk: int,
) -> xr.DataArray:
    """Open ``path`` on ``grid`` as a lazy float32 array with NaN for nodata.

    The returned array keeps file handles alive via ``stack``; the caller must
    hold the stack open until the graph is computed.
    """
    src = stack.enter_context(rasterio.open(path))
    band = select_band(src, preferred_band)
    nodata = effective_nodata(src, force_nodata)

    vrt = stack.enter_context(
        WarpedVRT(
            src,
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=Resampling.nearest,
            src_nodata=nodata,
            nodata=nodata,
        )
    )
    opened = rioxarray.open_rasterio(
        vrt, chunks={"band": 1, "x": chunk, "y": chunk}, lock=False
    )
    if isinstance(opened, list):  # pragma: no cover - multi-subdataset files only
        opened = opened[0]
    if not isinstance(opened, xr.DataArray):  # pragma: no cover - defensive
        raise TypeError(f"Expected a single-variable raster, got {type(opened)}")
    data = opened.isel(band=band - 1, drop=True).astype("float32")
    # Band descriptions are per-band; carrying a multi-band ``long_name`` through
    # to a single-band output makes rioxarray's writer reject the result.
    for attr in ("long_name", "units", "description"):
        data.attrs.pop(attr, None)

    if nodata is not None:
        data = data.where(data != np.float32(nodata))
    return data


def mean_composite(
    paths: list[Path],
    grid: Grid,
    out_path: Path,
    *,
    scale: float = 1.0,
    force_nodata: float | None = None,
    preferred_band: str | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> Path:
    """Per-pixel mean over ``paths``, scaled, truncated to int16 and written out.

    Nodata pixels are ignored (``CellStatistics(..., ignore_nodata="DATA")``);
    pixels with no valid observation in any input become nodata. ``scale``
    converts fractional inputs (0-1) to the percent scale used by Landsat.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        total: xr.DataArray | None = None
        count: xr.DataArray | None = None

        for path in paths:
            values = _open_aligned(
                stack,
                path,
                grid,
                force_nodata=force_nodata,
                preferred_band=preferred_band,
                chunk=chunk,
            )
            valid = values.notnull()
            # Fold rather than concat: peak memory stays independent of len(paths).
            total = values.fillna(0) if total is None else total + values.fillna(0)
            count = valid.astype("int32") if count is None else count + valid

        assert total is not None and count is not None  # guarded by caller

        # Dividing by a NaN denominator keeps all-nodata pixels as NaN.
        mean = (total / count.where(count > 0)) * scale
        result = _to_int16(mean)
        _write(result, grid, out_path)

    log.info("Wrote mean composite: %s", out_path)
    return out_path


def max_composite(
    paths: list[Path],
    grid: Grid,
    out_path: Path,
    *,
    force_nodata: float | None = None,
    preferred_band: str | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> Path:
    """Per-pixel maximum over ``paths``, written as int16.

    Equivalent to ``CellStatistics(..., "MAXIMUM", "DATA")``; used to collapse a
    year of Landsat quarterly rasters into an annual maximum extent.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        running: xr.DataArray | None = None
        for path in paths:
            values = _open_aligned(
                stack,
                path,
                grid,
                force_nodata=force_nodata,
                preferred_band=preferred_band,
                chunk=chunk,
            )
            # fmax propagates the non-NaN operand, so nodata is ignored.
            running = (
                values
                if running is None
                else xr.apply_ufunc(
                    np.fmax,
                    running,
                    values,
                    dask="parallelized",
                    output_dtypes=["float32"],
                )
            )

        assert running is not None  # guarded by caller
        _write(_to_int16(running), grid, out_path)

    log.info("Wrote annual max composite: %s", out_path)
    return out_path


def _to_int16(values: xr.DataArray) -> xr.DataArray:
    """Truncate toward zero and cast to int16, matching ``arcpy.sa.Int``."""
    truncated = xr.apply_ufunc(np.trunc, values, dask="allowed")
    clipped = truncated.clip(INT16_MIN, INT16_MAX)
    return clipped.fillna(INT_NODATA).astype("int16")


def _write(values: xr.DataArray, grid: Grid, out_path: Path) -> None:
    """Write a lazy DataArray to a tiled GeoTIFF, one dask block at a time.

    Written to a temporary sibling and renamed on success. A composite takes
    minutes to build, so a run that is interrupted or killed part-way through
    would otherwise leave a fully-sized file holding only the blocks that made
    it to disk - and the reuse check would happily feed that to the next run,
    which then reports "no hexagon reached the minimum maxKelpCount" rather
    than the truncation that actually caused it.
    """
    values = values.rio.write_crs(grid.crs).rio.write_transform(grid.transform)
    values = values.rio.write_nodata(INT_NODATA)
    # The suffix has to stay put: GDAL picks the driver off the extension.
    partial = out_path.with_name(f"{out_path.stem}.partial{out_path.suffix}")
    try:
        values.rio.to_raster(
            partial,
            dtype="int16",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="DEFLATE",
            predictor=2,
            BIGTIFF="IF_SAFER",
            lock=threading.Lock(),
        )
        os.replace(partial, out_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
