"""Open-source replacement for the ArcPy Kelp Explorer hexagon aggregation workflow.

Aggregates per-pixel kelp rasters (Landsat, Sentinel-2, PlanetScope) into the
Kelp Explorer hexagon grids using rasterio / rioxarray / dask / polars instead
of ``arcpy``.
"""

from kelp_hexagons.config import SensorConfig, load_config, sensor_names

__all__ = ["SensorConfig", "load_config", "sensor_names"]
