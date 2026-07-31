"""Optional input clean-up steps.

The main pipeline handles multi-band rasters and nodata overrides on the fly, so
these helpers only matter when you want the cleaned rasters materialised (for
example to keep a folder of single-band GeoTIFFs alongside the originals, as the
ArcPy notebook did).
"""

import logging
from pathlib import Path

import rasterio

from kelp_hexagons.rasters import list_rasters, select_band

log = logging.getLogger(__name__)


def extract_band(
    src_dir: Path,
    dest_dir: Path,
    *,
    band_name: str = "classification",
    pattern: str | None = None,
    force_nodata: float | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Write the named band of each multi-band raster as a single-band GeoTIFF.

    Single-band inputs are copied through unchanged so the destination folder is
    a complete, uniform stack.
    """
    src_dir, dest_dir = Path(src_dir), Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for path in list_rasters(src_dir, pattern):
        out_path = dest_dir / path.name
        if out_path.exists() and not overwrite:
            log.info("Skipping existing %s", out_path.name)
            continue

        with rasterio.open(path) as src:
            band = select_band(src, band_name)
            profile = src.profile
            profile.update(
                count=1,
                driver="GTiff",
                tiled=True,
                blockxsize=512,
                blockysize=512,
                compress="DEFLATE",
                predictor=2,
                BIGTIFF="IF_SAFER",
            )
            if force_nodata is not None:
                profile["nodata"] = force_nodata
            log.info(
                "%s: %d band(s) -> writing band %d to %s",
                path.name,
                src.count,
                band,
                out_path.name,
            )
            description = src.descriptions[band - 1]
            with rasterio.open(out_path, "w", **profile) as dst:
                for _, window in src.block_windows(band):
                    dst.write(src.read(band, window=window), 1, window=window)
                if description:
                    dst.set_band_description(1, description)
        written.append(out_path)

    return written
