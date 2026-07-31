"""Common analysis grid shared by a stack of rasters.

The ArcPy workflow relied on ``arcpy.env.extent = "MAXOF"`` plus an implicit snap
raster. This module makes that explicit: the union of all input extents, snapped
to the first raster's pixel grid so that aligned inputs are never resampled.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import rasterio
from affine import Affine
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.transform import array_bounds

log = logging.getLogger(__name__)

#: Relative tolerance when comparing pixel sizes between rasters.
_RES_RTOL = 1e-6


@dataclass(frozen=True)
class Grid:
    """A CRS, affine transform and raster shape."""

    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def resolution(self) -> tuple[float, float]:
        return abs(self.transform.a), abs(self.transform.e)

    @property
    def bounds(self) -> BoundingBox:
        return BoundingBox(*array_bounds(self.height, self.width, self.transform))

    def profile(self, **overrides) -> dict:
        """A rasterio creation profile for this grid."""
        profile = {
            "driver": "GTiff",
            "crs": self.crs,
            "transform": self.transform,
            "width": self.width,
            "height": self.height,
            "count": 1,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "DEFLATE",
            "predictor": 2,
            "BIGTIFF": "IF_SAFER",
        }
        profile.update(overrides)
        return profile

    @classmethod
    def union(cls, paths: list[Path]) -> Grid:
        """Union of the extents of ``paths``, snapped to the first raster's grid.

        Raises if the rasters disagree on CRS or pixel size, which would silently
        resample data if left to the warper.
        """
        if not paths:
            raise ValueError("Cannot build a grid from an empty raster list")

        with rasterio.open(paths[0]) as first:
            crs = first.crs
            res_x, res_y = abs(first.transform.a), abs(first.transform.e)
            origin_x, origin_y = first.transform.c, first.transform.f
            left, bottom, right, top = first.bounds

        for path in paths[1:]:
            with rasterio.open(path) as src:
                if src.crs != crs:
                    raise ValueError(
                        f"CRS mismatch: {Path(paths[0]).name} is {crs} but "
                        f"{path.name} is {src.crs}. Reproject the inputs to a "
                        f"single CRS before aggregating."
                    )
                if not (
                    math.isclose(abs(src.transform.a), res_x, rel_tol=_RES_RTOL)
                    and math.isclose(abs(src.transform.e), res_y, rel_tol=_RES_RTOL)
                ):
                    raise ValueError(
                        f"Pixel size mismatch: {Path(paths[0]).name} is "
                        f"{res_x} x {res_y} but {path.name} is "
                        f"{abs(src.transform.a)} x {abs(src.transform.e)}. "
                        f"Resample the inputs to a common pixel size first."
                    )
                if not _aligned(src.transform.c - origin_x, res_x) or not _aligned(
                    src.transform.f - origin_y, res_y
                ):
                    log.warning(
                        "%s is offset from the reference pixel grid; it will be "
                        "snapped with nearest-neighbour resampling",
                        path.name,
                    )
                left = min(left, src.bounds.left)
                bottom = min(bottom, src.bounds.bottom)
                right = max(right, src.bounds.right)
                top = max(top, src.bounds.top)

        # Snap the union outward to the reference grid so aligned inputs land on
        # exact pixel boundaries.
        snapped_left = origin_x + math.floor((left - origin_x) / res_x) * res_x
        snapped_top = origin_y - math.floor((origin_y - top) / res_y) * res_y
        width = max(1, math.ceil((right - snapped_left) / res_x - _RES_RTOL))
        height = max(1, math.ceil((snapped_top - bottom) / res_y - _RES_RTOL))

        return cls(
            crs=crs,
            transform=Affine(res_x, 0.0, snapped_left, 0.0, -res_y, snapped_top),
            width=width,
            height=height,
        )


def _aligned(offset: float, res: float) -> bool:
    """True when ``offset`` is (near enough) a whole number of pixels."""
    pixels = offset / res
    return math.isclose(pixels, round(pixels), abs_tol=1e-6)
