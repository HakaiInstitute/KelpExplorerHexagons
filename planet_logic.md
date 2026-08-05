1. Setup
   Loads the Planet config — points to the BC_Planet_Kelp_Datasets folder, sets the 1km² hexagon grid, and confirms the
   pixel scaling factor of 9 (each 3×3m pixel, so fraction × 9m² = kelp area in m²).
2. List & inspect rasters
   Finds all *fraction* .tif files in the base folder. These are the raw Planet kelp fraction rasters — each pixel value
   is 0–1, representing the fraction of that pixel covered by kelp. No nodata fixing is needed for Planet.
3. Calculate mean raster
   Computes a pixel-wise mean across all fraction rasters, then multiplies by 100 and converts to integer. This gives a
   0–100 integer raster representing the average kelp detection rate across all images. Saved as mean_Planet_int.tif.
4. Build data masks
   For every fraction raster, creates a corresponding mask raster — pixels with a valid value (≥ 0) get a value of 1,
   everything else is nodata. These masks are saved to a Masks/ subfolder and used later to count how many valid
   observations each hexagon received.
5. Calculate maxKelpCount per hexagon
   Reclassifies mean_Planet_int.tif to binary (1 where any kelp was detected, 0 otherwise), then sums those binary
   pixels within each 1km² hexagon. The result — stored as maxKelpCount on the hexagon layer — represents the maximum
   number of kelp-containing pixels ever observed in that hexagon. This becomes the quality-control baseline.
6. Annual kelp area + quality filter
   For each fraction raster (treated as an annual snapshot):

Runs zonal statistics to get two values per hexagon: COUNT (number of non-nodata pixels — i.e. how much of the hexagon
was actually observed) and SUM (total of all fraction values).
Quality check: if COUNT < maxKelpCount × 0.75, more than 25% of the hexagon's historically kelp-bearing pixels had no
data — the year is marked as fail and gets a blank value.
If it passes: kelp area = SUM × 9m², giving the estimated m² of kelp in that hexagon for that year.
Results are written to two CSVs: one with the kelp areas per hexagon per year, one with the pass/fail flags.

7. Join to hexagons
   Filters the hexagon layer down to only those with maxKelpCount ≥ 75 (i.e. hexagons with meaningful historical kelp
   presence), joins the annual kelp area table to them, and saves the final output as Planet_Kelp_Hexagons_AnnualKelp in
   the output geodatabase.
