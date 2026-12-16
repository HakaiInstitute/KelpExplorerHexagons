# Kelp Explorer hexagon aggregation

Aggregates per-pixel kelp rasters into the Kelp Explorer hexagon grids. This is an
open-source replacement for `arc_example.ipynb`: no ArcGIS, no `arcpy`, no file
geodatabases. It reads a hexagon layer per sensor — from `data/` unless
`sensors.toml` says otherwise — and writes CSVs plus a joined hexagon layer.

Supports all three sensors from the original notebook: **Landsat**, **Sentinel-2**
and **PlanetScope**.

| | Landsat | Sentinel-2 | Planet |
|---|---|---|---|
| Hexagons | `BC_Hex_10km2` | `BC_Hex_5km2` | `BC_Hex_1km2` |
| File filter | all GeoTIFFs | `*detections*` | `*detections*` |
| Pixel values | percent cover (0-100) | detection count (integer) | detection count (integer) |
| `maxKelpCount` counts | pixels with a clear look in any quarter | pixels detected ≥ 3 times in any year | pixels detected ≥ 3 times in any year |
| Nodata | forced to -128 | from the file | from the file |
| Area per unit cover | 9 m² (30 m pixel) | 100 m² per present pixel | 9 m² × detections ÷ observations |
| Quality screening | per quarter | per year, from `*observations*` | per year, from `*observations*` |
| Annual rasters | built from the quarterly stack | same files as input | same files as input |

Sentinel-2 moved onto Planet's route at **v5** of the SKeMa product, which ships
the same detections / observations / fraction triple. The older v1–v2 layout
(`*frequency*` rasters averaged into a composite) is still a config away — see
[Sentinel-2 and Planet](#sentinel-2-and-planet-detections-not-composites).

## Install

```bash
uv sync
```

## Configure

Raster locations live in `sensors.toml`, which assumes the geospatial share is
mounted at `/mnt/geospatial` — the same root the DVC remote uses, and the Linux
equivalent of the old `H:` drive. The hexagon layers resolve to `data/` unless
you move them — see [Hexagon layers](#hexagon-layers) below.

```toml
[sensors.landsat]
base_dir = "/mnt/geospatial/Internal/OngoingProjects/Kelp_Explorer/MVP/Landsat_CentralCoast_Inputs/BritishColumbia_quarterly_GeoTIFF_outputs_v01"
```

Sub-directories follow each product's convention (`LSMerged_Quarterly`,
`Annual_Max`, `v5`), so `base_dir` is usually all you need. Anything can be
overridden per-run on the command line.

### Hexagon layers

Which hexagon layer a sensor aggregates into is `hex_file`, resolved against
`hex_dir`. It is set per sensor, because the grid has to suit the pixel size:

```toml
[defaults]
hex_dir = "data"          # where the layers live
ksa_file = "ksa.fgb"      # the search area `make-grid` tessellates

[sensors.landsat]
hex_file = "BC_Hex_10km2_PotentialKelpArea.fgb"
```

Put `hex_file` in `[defaults]` instead to point every sensor at one layer.

Both are overridable per-run on the command line, on `run` and `inspect`:

```bash
# a different layer, from the same data/
uv run kelp-hex run --sensor landsat --hex-file BC_Hex_5km2_PotentialKelpArea.fgb

# the same layer names, from somewhere else entirely
uv run kelp-hex inspect --sensor landsat --hex-dir /mnt/scratch/grids

# or just say exactly which file — absolute paths bypass hex_dir
uv run kelp-hex run --sensor landsat --hex-file /mnt/scratch/grids/my_grid.fgb
```

`make-grid` takes `--hex-dir` too, writing the layer there under its canonical
name; `-o` still sets the whole path. On `make-grid`, `--hex-dir` moves the
output only — the search area keeps coming from `ksa_file`, since the flag reads
as "write it here".

Changing a sensor's hexagon size needs nothing else changed: the eligibility
floor is a share of the hexagon and is worked out per run from the layer and the
rasters in front of it (see [The eligibility
floor](#the-eligibility-floor)). `kelp-hex inspect --sensor <name>` prints both
the layer that resolved and the floor that follows from it, so it is worth a
look after editing.

Sweeping one sensor across several grids is therefore just a loop:

```fish
for hex in 10 5 1
    uv run kelp-hex run --sensor s2 --hex-file BC_Hex_"$hex"km2_PotentialKelpArea.fgb
end
```

Each run asks for 0.675% of its own hexagon — 675, 338 and 68 pixels at S2's
10 m — and names its outputs for the grid, so the three sit side by side.

## Use

```bash
# See which rasters would be used and how their dates were parsed - always do this first
uv run kelp-hex inspect --sensor landsat

# Run the aggregation
uv run kelp-hex run --sensor landsat
uv run kelp-hex run --sensor s2     --format .gpkg --format .geojson
uv run kelp-hex run --sensor planet --quarterly-dir /mnt/planet --annual-dir /mnt/planet
```

`inspect` lists Planet's observation rasters alongside the detections, so it will
show up immediately if the two sets do not cover the same years.

Useful flags: `--overwrite` (rebuild composites instead of reusing them),
`--annual-max-dir` (write derived Landsat annual maxima somewhere other than the
source share, e.g. when it is read-only), `--reuse-max-kelp-count` (take
`maxKelpCount` from the hexagon layer rather than recomputing it),
`--all-hexagons` (summarise the whole grid, see below), `--hex-file`
and `--hex-dir` (aggregate into a different hexagon layer), `--workers`,
`--block`, `--chunk`.

### Where we looked: the `status` column

Every run writes every hexagon in the layer, in the CSVs and the vector layer
alike, so a map can show where we looked for kelp and found none or too little,
not only where we found it. Each hexagon has a `status`:

| `status` | `maxKelpCount` | Meaning | Annual area |
|---|---|---|---|
| `reported` | ≥ the floor | Enough kelp to summarise | m², blank where the year failed screening |
| `below_threshold` | > 0, < the floor | Too little kelp for stats (Landsat: too little clear habitat) | null |
| `no_kelp` | `0` | The rasters covered it and never showed kelp (Sentinel-2 and Planet only) | null |
| `not_observed` | null | No valid pixel in any raster: outside their footprint, or nodata throughout | null |

`maxKelpCount` is filled in for every hexagon the rasters reached, so a
`below_threshold` hexagon still says how much kelp it had. Zonal statistics
report nothing for a hexagon with no valid pixel, so those hexagons would
otherwise be dropped. Keeping them makes two sensors comparable on one grid:
the row counts match, and where coverage differs it shows up as `not_observed`
instead of as missing rows.

For Landsat, `maxKelpCount` counts habitat, meaning pixels with a clear look in
any quarter, not kelp. So a Landsat hexagon is never `no_kelp`.
`below_threshold` means too little clear habitat was seen. A hexagon with enough
habitat that never showed kelp is `reported`, at `0` m² in each year that passed
screening. That zero is a confident observation, because the screening measured
the year's clear looks against the habitat.

For Planet and Sentinel-2, whether a hexagon was looked at comes from the
observation counts, not the detection rasters. The detection rasters use `0` as
nodata, so a pixel that was seen and never detected is indistinguishable there
from one that was never imaged. A hexagon is therefore `no_kelp` when at least
one of its pixels was observed `min_observations` times in some year but none
reached `min_detections`, and `not_observed` only when no pixel was seen that
often. This costs one extra pass over the observation stack.

### Summarising every hexagon

`--all-hexagons` drops the eligibility filter, so every hexagon the rasters
reached is summarised, not just those clearing `min_max_kelp_count`:

```bash
uv run kelp-hex run --sensor landsat --all-hexagons
```

`min_max_kelp_count` is then neither read nor derived, so a sensor with no count
pinned, or a grid whose pixel size cannot supply one, runs regardless. No
hexagon is `below_threshold`: any hexagon with kelp is `reported`.

`maxKelpCount` is still counted, because it is not only the filter: the
pass/fail screening asks what share of a hexagon's kelp pixels were observed in
a given year, and it is `maxKelpCount` that share is measured against. So the
flag does not make a run cheaper. The composite (or the streamed equivalent) is
built either way; the flag only fills in statistics for more of the rows.

That includes Sentinel-2 and Planet `no_kelp` hexagons. A hexagon that never showed kelp has nothing
for its coverage to fall short of, so its years pass trivially and report `0` m²
of kelp. That is a statement about a hexagon with no kelp in it, not about a
year that was confidently observed to be empty, which is why default runs leave
those rows null.

`extract-band` is available if you want the two-band merged Landsat rasters
materialised as single-band files, as the notebook did. It is not required — the
pipeline reads the `classification` band directly from multi-band inputs.

## Kelp extent polygons

`extent` traces the kelp pixels themselves as polygons, coast-wide, into a
single GeoParquet. It replaces the `PlanetKelpExtent` notebooks, and works for
all three sensors.

```bash
# kelp in any year -> outputs/Planet_Kelp_Extent.parquet
uv run kelp-hex extent --sensor planet

# kelp per year, with a `year` column -> outputs/Planet_Kelp_Extent_Annual.parquet
uv run kelp-hex extent --sensor planet --annual

uv run kelp-hex extent --sensor s2       # S2_Kelp_Extent.parquet
uv run kelp-hex extent --sensor landsat  # Landsat_Kelp_Extent.parquet
```

Which pixels hold kelp in a year follows the rule behind the hexagon run's
annual figures for that sensor:

| | Kelp in a year when | Read from | CRS |
|---|---|---|---|
| Planet | detected ≥ `min_detections` times | `annual_dir`, `annual_pattern` | EPSG:3005 |
| Sentinel-2 | detected ≥ `min_detections` times | `annual_dir`, `annual_pattern` | EPSG:3005 |
| Landsat | cover > 0 in some quarter (truncated to whole percent) | `quarterly_dir`, `file_pattern` | UTM 9N, as the rasters |

For Landsat that is exactly the set of pixels its int16 annual maxima show,
which are the pixels feeding the hexagon annual sums. It is read off the
quarterly rasters directly, so `Annual_Max/` does not need to exist.

The default layer is kelp in *any* year, which is always the union of the
`--annual` layer. For Planet and S2 that is also the footprint `maxKelpCount`
counts. Landsat's `maxKelpCount` comes off the mean composite instead, so it is a
smaller set: a pixel with 2% cover in one quarter of 169 is in the extent but
averages to 0.

Every layer has the columns `geometry` and `area_m2` (plus `year` with
`--annual`). `area_m2` is the polygon's area, made of whole pixels; for Landsat's
fractional cover that is more than the cover-weighted kelp area the hexagon
outputs report.

The regional rasters overlap and sit a sub-pixel distance off one another's
grids, so they are snapped onto one grid and OR'd, not stacked. The grid is
polygonized in tiles (`--tile`, 4096 px by default) across worker processes
(`--workers`), and polygons that reach a tile edge are unioned at the end, so a
bed spanning a seam comes out as one feature. Polygons are traced with
8-connectivity; beds meeting only at a corner become one feature, sometimes a
MultiPolygon. On 24 cores each layer takes 1–3 minutes: S2 about one, Planet
and Landsat about three.

`--output-dir` and `-o/--output` move the result.

## Building a hexagon layer

`make-grid` builds a new hexagon layer from scratch, for when you want to
aggregate at a size the three supplied grids do not cover. Give it the area of
one hexagon in square kilometres:

```bash
uv run kelp-hex make-grid 1        # -> data/BC_Hex_1km2_PotentialKelpArea.fgb
uv run kelp-hex make-grid 0.5      # -> data/BC_Hex_0.5km2_PotentialKelpArea.fgb
uv run kelp-hex make-grid 2.5 -o /tmp/scratch.fgb --overwrite
```

It tessellates the extent of the kelp search area (`ksa_file`, override with
`--ksa`) with flat-top regular hexagons, drops every hexagon that does not touch
the search area, and writes the survivors as FlatGeobuf into `hex_dir`, named
like the existing layers. Output geometry is checked and repaired, so the layer
is a valid input to `run` as it stands. The layer carries the same fields as
`BC_Hex_1km2_PotentialKelpArea.fgb`, including the `GRID_ID` (`<row>_<col>`) the
pipeline keys zones on.

Because it writes into the same `hex_dir` the sensors read from, adopting a new
grid is one line in `sensors.toml`:

```bash
uv run kelp-hex make-grid 2       # -> data/BC_Hex_2km2_PotentialKelpArea.fgb
```
```toml
[sensors.landsat]
hex_file = "BC_Hex_2km2_PotentialKelpArea.fgb"
```

The eligibility floor comes along by itself — 15 pixels for 2 km² at 30 m, where
10 km² asks 75. The grids are anchored to the search area's own extent, so a new
layer will not line up hexagon-for-hexagon with the supplied ones even at a
matching size.

Building the full BC grid at 1 km² takes about 8 seconds: 605,642 candidate
hexagons tessellate the extent, and 37,463 of them survive the filter.

That filter is the one part worth understanding before changing it. The search
area has features of over two million vertices, and GEOS only consults a
prepared geometry's index when the prepared geometry is the *left* operand —
`STRtree.query(..., predicate="intersects")` passes it on the right and so
rescans every vertex on every test. So `hexgrid._intersecting` takes only
bounding-box candidates from the tree and runs the exact test itself, grouped by
search-area feature. Identical answers, about 200x apart: seconds rather than
the better part of a day.

## Outputs

Written to `outputs/` (configurable):

Every hexagon-derived output shares one stem, `<Sensor>_Kelp_<size>Hex` — so a
Landsat run over the 10 km² grid writes:

| File | Contents |
|---|---|
| `Landsat_Kelp_10km2Hex_max_kelp_count.csv` | `maxKelpCount` and `status` for every hexagon (see [the `status` column](#where-we-looked-the-status-column)) |
| `Landsat_Kelp_10km2Hex_yearly_pass_fail.csv` | 1 = year usable, 0 = screened out, one column per year |
| `Landsat_Kelp_10km2Hex_annual_filtered.csv` | `nKelp_Sum_<year>` = kelp area in m², blank where the year failed |
| `Landsat_Kelp_10km2Hex.gpkg` | The above joined to the hexagon geometries |
| `Landsat_Kelp_10km2Hex_annual_peak_quarter.csv` | Landsat only: `nKelp_Peak_<year>` = proxy area of the best quarter that passed coverage |
| `Landsat_Kelp_10km2Hex_annual_peak_quarter_which.csv` | Landsat only: `peakQ_<year>` = which quarter that was |
| `Landsat_Kelp_10km2Hex_annual_detected_count.csv` | Landsat only: `nKelp_Count_<year>` = pixels with any detection × 900 m², the unscaled figure earlier releases used |
| `Landsat_Kelp_10km2Hex_quarterly_coverage.csv` | Landsat only: clear pixels, % of `maxKelpCount`, pass/fail and proxy area per hexagon-quarter |
| `mean_landsat_int.tif` | Mean composite over all input rasters, percent cover, int16 (skipped for large grids — see below) |

The hexagon size is in the name because the same sensor aggregated into a
different grid is a different result, not a newer one — without it, a 5 km² run
would silently overwrite the 10 km² CSVs it should sit beside.

The mean composite is the exception, and deliberately so: it is a reduction over
the source rasters that never looks at the hexagons, so labelling it would
rebuild an identical raster for every grid size. Runs at different hexagon sizes
share one composite.

The size is read off `hex_file` (`BC_Hex_10km2_...` → `10km2Hex`), which keeps
the output names predictable before anything is opened — `kelp-hex inspect`
prints them. A layer named some other way has its hexagons measured at run time
instead, and a name that disagrees with what the layer actually holds logs a
warning rather than quietly mislabelling the result. Set `hex_label` under
`[sensors.<name>]` to name the outputs yourself.

**Shapefiles rename the columns.** `--format .shp` is available, but a DBF
header allows field names of only 10 characters, so `nKelp_Sum_<year>` is
written as `nKelp_<year>` and `maxKelpCount` as `maxKelpCou`. The rename is
logged on every run. Left to GDAL the truncation happens from the right, which
would drop the years and leave `nKelp_Sum_`, `nKelp_Su_1`, `nKelp_Su_2`... —
identifiable only by column order. Any other format keeps the full names.

**Units.** `nKelp_Sum_<year>` is kelp area in square metres: summed pixel cover
multiplied by the sensor's area-per-unit-cover factor. For Planet the "cover" is
each pixel's detection rate, so the figure is proxy area, the same as Landsat's
(see below). For Sentinel-2 it is still binary: the number of present pixels ×
100 m².

For Landsat that is *detection-scaled* ("proxy") area, the method adopted for
Kelp Explorer in December 2025: each pixel contributes 900 m² × the share of the
quarter's clear looks that saw kelp, taking each pixel's highest quarter of the
year ("max extent", preferred for BC). Every clear look counts toward max extent,
including those in quarters that failed coverage. The peak-quarter figure is the
other way to summarise a year: the hexagon's total for each quarter, then the
best of the quarters that passed. The detected count is neither — every pixel
with any detection counted as a whole pixel — and is there to compare against
earlier releases.

The Landsat years start at 1984 (`first_year` in `sensors.toml`): the product
has a single quarter each for 1982 and 1983, and those are left out of
everything, `maxKelpCount` included.

## Sentinel-2 and Planet: detections, not composites

Neither goes through the mean composite. Both ship integer counts in pairs —
Planet one pair per region per year, S2 (from v3 on) one BC-wide pair per year:

| File | Meaning |
|---|---|
| `2024q3_North_Coast_kelp_detections_cog.tif` | times kelp was detected in that pixel |
| `2024q3_Haida_Gwaii_observations_cog.tif` | times that pixel was looked at |
| `2024q3_BC_s2l2a_kelp_detections_cog.tif` | the same, for Sentinel-2 |
| `2024q3_BC_s2l2a_observations_cog.tif` | |

A pixel holds kelp in a year when it was detected at least **3** times, giving a
binary presence layer that is streamed rather than written. From it:

- **`maxKelpCount`** = pixels that cleared the bar in *any* year — a pixel-wise
  OR across years, not an average, so a single good year is enough.
- **Annual area**, for Planet, is proxy area: every pixel contributes
  detections ÷ observations that year × 9 m², whether or not it reached the
  bar. The detections raster is paired with the observations raster of the
  same region and year, and the two must share a grid. A pixel with no looks
  contributes nothing.
- **Annual area**, for S2, is still pixels that cleared the bar *that* year ×
  100 m². Sub-pixel cover is discarded, so presence is binary. Setting
  `proxy_area = true` under `[sensors.s2]` moves it onto Planet's rule.
- **Coverage** comes from the observations rasters: a pixel counts as observed
  only if it was looked at at least **3** times. A pixel seen fewer times could
  never reach 3 detections, so counting it would let a thin image stack read as
  "looked at, no kelp" instead of as missing data. The usual 75 % rule then
  applies against `maxKelpCount`.
- **Eligibility**: 750 pixels for a 1 km² Planet hexagon, 338 for a 5 km² S2
  one — the same 0.675% of the hexagon that Landsat's 75 represents. See
  [The eligibility floor](#the-eligibility-floor).

Planet moved to proxy area in December 2026. Under the whole-pixel rule, kelp
area grew with the number of clear looks a year happened to get: BC-wide it
rose 44% each time the number of looks doubled, in every region. Proxy area
cuts that to +4%. It also fits the 26 ACO surveys slightly better (Planet at
1.9× ACO area rather than 2.2×, R² 0.76 rather than 0.73). And where Planet
changed by at least 20%, S2 moved the same way 72% of the time rather than 60%.
`maxKelpCount`, eligibility and the coverage screening still use the
detection and observation thresholds below.

These thresholds live per sensor in `sensors.toml`:

```toml
[sensors.planet]
min_detections = 3         # optional, defaults to 3
min_observations = 3       # optional, defaults to 3
observations_dir = "..."   # defaults to the annual dir
proxy_area = true          # Planet's default; false counts whole pixels
```

The two S2 thresholds are carried over from Planet rather than derived for
Sentinel-2, which sees a BC pixel a few dozen times in a q3 season — worth
revisiting against the observation rasters.

Landsat still composites percent cover as before, and so does S2 if you point it
at the v1/v2 `*frequency*` rasters, which need three settings as well as a path:

```toml
[sensors.s2]
quarterly_dir = ".../quarterly_kelp_maps/v1"
annual_dir = "..."                  # v1/v2 have no annual product of their own
file_pattern = "*frequency*"
presence_from_detections = false
composite_scale = 100.0             # fractions (0-1) read as percent
```

## How it maps to the ArcPy notebook

| Notebook step | Here |
|---|---|
| `arcpy.env.extent = "MAXOF"` | `Grid.union` — union of input extents, snapped to the first raster's pixel grid |
| `CellStatistics(..., "MEAN")` | `composite.mean_composite`, streamed via rioxarray + dask |
| `CellStatistics(..., "MAXIMUM")` | `composite.max_composite` (Landsat annual maxima) |
| `Int(raster)` | truncation toward zero, then int16 |
| `ZonalStatisticsAsTable` | `zonal.zonal_stats` — zones rasterised on the value raster's grid using the cell-centre rule, accumulated with `np.bincount` |
| `Con(raster, 1, 0, "VALUE>0")` + zonal SUM | `zonal.positive` (`maxKelpCount`; Landsat counts `zonal.observed` instead) |
| The `_Masks` folder + zonal SUM | `zonal.observed`, computed on the fly — no mask rasters are written |
| Planet's mean raster + mask routine | replaced outright by `zonal.at_least` on the detection and observation counts |
| `SetRasterProperties(nodata=-128)` | applied on read; source files are never modified |
| Band-2 extraction to `merged_2b` | band selected by description on read (`extract-band` if you want files) |
| `Select` + `JoinField` + `CopyFeatures` | `hexagons.write_hexagons` |

Three notebook steps write nothing to disk here: the nodata fix, the mask rasters,
and the band extraction. All three are applied as read-time behaviour instead,
which leaves the source data untouched and removes an entire intermediate folder.

## Deliberate differences from the notebook

1. **Zero is no longer written as blank.** The notebook's CSV writer used
   `results[grid_id].get(y, '') or ''`, which turned a genuine kelp area of `0`
   into an empty cell — indistinguishable from a screened-out year. Here a blank
   means "no usable data" and `0` means "observed, no kelp".
2. **Rasters sharing a year are summed, not overwritten.** The notebook looped
   over regional rasters writing `annual_results[grid][year] = ...`, so for a
   sensor tiled into regions the last file processed won. Hexagons straddling a
   tile boundary lost the other tile's contribution. Tiles are now aggregated.
3. **Inputs are never mutated.** See the table above.
4. **Planet and Sentinel-2 no longer composite at all.** The notebook averaged
   the fraction rasters, scaled to 0-100, wrote mask rasters and thresholded the
   result. Both now threshold detection counts directly (≥ 3) and take coverage
   from the observations rasters.
5. **The eligibility floor is a share of the hexagon, not a pixel count.** See
   [The eligibility floor](#the-eligibility-floor) below.

Landsat follows `KelpExplorer_landsat_hex_annual_v2.py`, the October 2026
revision of the notebook for the LSM45789v02 data, in three more ways:

6. **`maxKelpCount` is the habitat, not the kelp.** It counts the pixels with a
   clear look in at least one quarter, not those whose mean cover is above
   zero. Coverage counts clear pixels, so the 75% rule now compares like with
   like; before, it measured every clear pixel in the hexagon against only the
   kelp pixels, which let a hexagon pass on clear water alone. The 75-pixel
   floor therefore asks for 75 pixels of habitat, and hexagons with habitat
   but no kelp are kept, reporting `0`.
7. **A quarter with no clear pixel fails.** See
   [Behaviour worth knowing](#behaviour-worth-knowing).
8. **Two more annual figures**, the peak quarter and the unscaled detected
   count, beside max extent (`nKelp_Sum_<year>`). See [Outputs](#outputs).

Everything else — the 75% coverage rule, the July rule, the
scaling factors, cell-centre zone assignment — is unchanged. The Landsat
screening is verified against a verbatim port of the v2 script's algorithm on
randomised inputs (`tests/test_passfail.py`).

## The eligibility floor

Hexagons that showed kelp in too little of their area are dropped from the
outputs. The notebook applied `maxKelpCount >= 75` to every sensor, but 75 was
derived from Landsat: 0.675% of the 11,111 pixels a 10 km² hexagon holds at
30 m. Here that **0.675%** is the setting (`min_kelp_fraction`), and each run
turns it into a pixel count from the hexagon layer it was given and the pixel
size of the rasters it read:

| Sensor | Hexagon | Pixel | px/hexagon | floor |
|---|---|---|---|---|
| Landsat | 10 km² | 30 m | 11,111 | 75 |
| Sentinel-2 | 5 km² | 10 m | 50,000 | 338 |
| Planet | 1 km² | 3 m | 111,111 | 750 |

Nothing has to be recomputed when a sensor is pointed at another grid — the
whole table is one division — and the same command against 10 km² hexagons asks
S2 for 675 and Planet for 7,500, which is the same habitat density in all six
cases. Both `run` (in the log) and `inspect` print the floor they arrived at,
with the hexagon and pixel size it came from.

A pixel count cannot do that, which is why it is no longer how this is
configured: 75 px is 0.0675% of a 10 km² hexagon at 10 m — a filter ten times
looser — and 6.75% at Planet's 3 m, ten times stricter, culling good habitat
purely because the grid got finer. Holding the *absolute* area constant
(75 × 900 m² = 67,500 m²) has exactly the same problem.

To pin an exact count anyway, set `min_max_kelp_count` under a sensor; it
overrides the share, and the run says so in the log alongside what the share
would have asked for.

## Regional tiles and the mean composite

Planet ships one raster per region per year — `2023q3_Haida_Gwaii_...`, `2023q3_Salish_Sea_...`, and so on — because a single BC-wide raster would be unmanageable at 3 m. The union of those regions spans the entire coast, so compositing them into one file would mean a **67 Gpx / 134 GB** raster. Sentinel-2 does ship BC-wide, at 6 Gpx per raster, and Landsat at 30 m is only 0.7 Gpx and composites fine.

The mean composite exists solely to compute `maxKelpCount`, and the hexagons cover under 5% of that bounding box. So when the union grid is too large, the pipeline skips writing the composite and streams `maxKelpCount` directly off the raster stack instead: each tile is reduced in memory, thresholded, accumulated per hexagon, and discarded. Tiles that miss every hexagon, or every raster, are never read at all — for a six-region stack that is 40 tiles out of 40,183.

Planet and Sentinel-2 always take the streaming route, since presence is a per-year threshold rather than an average and there is no composite to write. `--composite` therefore has no effect on them.

For the sensors that do composite, both routes are verified to produce identical counts (`tests/test_zonal.py`), including the truncation to int16 that decides borderline pixels. Control it with:

```bash
--composite auto     # default: skip once the grid exceeds ~2 Gpx or the stack 32 rasters
--composite always   # force the file, whatever the size
--composite never    # always stream
```

A **deep** stack is skipped for a different reason than a wide one. The composite
folds every input into a single dask graph, so each raster contributes a
chunk-sized buffer per output block in flight and peak memory tracks the *number*
of rasters, not their size — roughly `threads × rasters × chunk² × 4 bytes`, or
about 100 MB per raster at the defaults. The full Landsat archive is 169 quarterly
rasters over a grid of only 0.5 Gpx: comfortably under the pixel ceiling, and
still enough to need ~28 GB. So `auto` streams past 32 rasters as well.

An existing composite is only reused if its CRS, size and transform match the
analysis grid; one left over from a different extent is rebuilt rather than
silently believed. Composites are written to a `.partial.tif` and renamed on
success, so a run that is interrupted or killed part-way leaves nothing behind
for the next run to pick up.

`kelp-hex inspect` reports each raster's CRS, dimensions, pixel size and nodata, plus the resulting union grid and whether it can be written — worth checking before a first run on a new dataset. Regional rasters **must share a CRS and pixel size**; `inspect` will say so if they do not.

## Behaviour worth knowing

A quarter in which a hexagon saw **no** valid pixel counts as 0 pixels observed,
so it fails. ArcGIS emits no zonal-statistics row for an all-nodata zone, and the
original notebook took the missing row as a quarter it had nothing to say about.
A hexagon 100% clouded in July therefore **passed**, while one 60% clouded
**failed**. The v2 script fixed that, and so does this pipeline. The fix only
applies to quarters the data hold: 1984 has no Q1 raster, so nothing fails for
lacking one, and a year whose data hold a single quarter needs only that quarter
to pass.

Rasters may be stored **south-up** — rows running north, a positive
`transform.e`, as the S2 v5 products are. `rasterio`'s bounding box names its
corners for a north-up raster, so such a raster reports a "bottom" above its
"top"; taken at face value the union extent comes out inside out and collapses
to a single row of pixels that intersects nothing, and the run stops with "No
hexagon reached the minimum maxKelpCount". Extents are ordered before use
(`grid.oriented_bounds`), the analysis grid is always north-up, and the warper
reads flipped sources into it the right way up. A run says which of its inputs
are stored that way.

## Performance

Full run over the real 6,354-hexagon 10 km² layer with eight 24 Mpx quarterly
rasters: ~6 s, ~1 GB peak RSS on 8 cores.

The full Landsat archive — 169 quarterly rasters over the same layer — is ~11 min
and ~2.5 GB peak RSS on 24 cores, streaming rather than compositing.

Memory does **not** scale with raster size — both the composite and the zonal
statistics stream in tiles. It *does* scale with the number of rasters when the
composite is written, which is why `auto` streams past 32 of them; see
[Regional tiles and the mean composite](#regional-tiles-and-the-mean-composite).
Otherwise peak usage is dominated by GDAL's block cache, so cap it if you are
memory constrained:

```bash
GDAL_CACHEMAX=256 uv run kelp-hex run --sensor landsat
```

## Tests

```bash
uv run pytest
```

149 tests covering grid alignment, zonal statistics (against a brute-force
reference), detection thresholding, the eligibility floor, the screening logic
(against the ported v2 script algorithm), configuration, and end-to-end runs for
every sensor.

## Layout

```
src/kelp_hexagons/
  config.py      sensor settings, TOML loading, analysis constants
  rasters.py     raster discovery, filename parsing, band/nodata selection
  grid.py        the shared analysis grid
  composite.py   mean/max composites (rioxarray + dask)
  zonal.py       blockwise zonal statistics (rasterio + dask + polars)
  hexagons.py    hexagon I/O and the spatial index
  passfail.py    data-quality screening
  pipeline.py    orchestration
  extent.py      kelp extent polygons (GeoParquet)
  cli.py         the kelp-hex command
```
