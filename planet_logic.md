1. Setup
   Loads the Planet config — points to the BC_Planet_Kelp_Datasets folder, sets the 1km² hexagon grid, and confirms the
   pixel scaling factor of 9 (each pixel is 3×3m, so a pixel holding kelp contributes 9m²).
2. List & inspect rasters
   Finds all *detections* .tif files in the base folder (e.g. `2024q3_North_Coast_kelp_detections_cog.tif`) and the
   matching *observations* files (e.g. `2024q3_Haida_Gwaii_observations_cog.tif`). Both are integer counts per pixel:
   how many times kelp was detected there, and how many times the pixel was looked at. One pair per region per year.
   No nodata fixing is needed for Planet.
3. Threshold to kelp presence
   A pixel holds kelp in a given year when it was detected at least 3 times that year. That is the whole rule — there
   is no mean composite, no 0–100 integer raster and no mask rasters. The binary presence layer is never written to
   disk; it is streamed tile by tile, which is what makes the coast-wide 3m stack tractable.
4. Calculate maxKelpCount per hexagon
   Counts, per hexagon, the pixels that cleared the 3-detection bar in *any* year — a pixel-wise OR across the years,
   not an average, so one good year is enough. This is the quality-control baseline, as before.
5. Annual kelp area + quality filter
   For each year:

Kelp area = Σ (detections ÷ observations that year) × 9m², over every pixel looked at, the "proxy area" Landsat
already reports. Each detections raster is paired with the observations raster of the same region and year. A pixel
detected in 3 of 6 looks contributes 4.5m², whether or not it reached the 3-detection bar. That bar now only decides
`maxKelpCount`. Counting a qualifying pixel as a whole 9m² instead made area rise with the number of clear looks
(+44% per doubling BC-wide, against +4% for proxy area). `proxy_area = false` restores the whole-pixel rule.
Coverage comes from the observations rasters: a pixel counts as observed only if it was looked at at least 3 times. A
pixel seen fewer times could never reach 3 detections, so counting it would let a thin image stack read as
"looked at, no kelp" rather than as missing data.
Quality check: if the observed count < maxKelpCount × 0.75, more than 25% of the hexagon's historically kelp-bearing
pixels lacked enough looks — the year is marked as fail and gets a blank value.
Rasters sharing a year are summed, so a hexagon straddling two regional tiles gets both contributions.
Results are written to two CSVs: one with the kelp areas per hexagon per year, one with the pass/fail flags.

6. Join to hexagons
   Filters the hexagon layer down to only those with maxKelpCount ≥ 750 (i.e. hexagons with meaningful historical kelp
   presence), joins the annual kelp area table to them, and saves the final output as Planet_Kelp_1km2Hex (the hexagon
   size comes from the layer in use) in the output directory.

   The floor is 750 rather than the notebook's 75 because 75 was derived from Landsat: 75 of the 11,111 30m pixels in
   a 10km² hexagon is 0.675% of it, and the same fraction of the 111,111 3m pixels in Planet's 1km² hexagon is 750.
   Keeping 75 would have made the filter ten times looser for Planet; holding the absolute area constant instead
   (67,500m²) would have made it ten times stricter.

Thresholds live in `sensors.toml` — `min_detections` and `min_observations` both default to 3.
`min_max_kelp_count` is set there per sensor (75 Landsat, 338 Sentinel-2, 750 Planet) and is required: it counts
pixels, so a value inherited from another sensor would be silently wrong rather than merely unset.
