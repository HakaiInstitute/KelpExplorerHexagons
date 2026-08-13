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
| File filter | all GeoTIFFs | `*frequency*` | `*detections*` |
| Pixel values | percent cover (0-100) | fraction (0-1) | detection count (integer) |
| Kelp presence | mean composite > 0 | mean composite > 0 | detected ≥ 3 times |
| Nodata | forced to -128 | from the file | from the file |
| Area per unit cover | 9 m² (30 m pixel) | 100 m² (10 m pixel) | 9 m² per present pixel |
| Quality screening | per quarter | per year | per year, from `*observations*` |
| Annual rasters | built from the quarterly stack | supplied | same files as input |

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

Sub-directories follow the notebook's conventions (`LSMerged_Quarterly`,
`Annual_Max`, `v1`), so `base_dir` is usually all you need. Anything can be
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

Changing a sensor's hexagon size means revisiting its `min_max_kelp_count` in
the same table — the eligibility floor counts pixels, so it tracks hexagon size.
`kelp-hex inspect --sensor <name>` prints the layer that resolved, so it is
worth a look after editing.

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
`maxKelpCount` from the hexagon layer rather than recomputing it), `--hex-file`
and `--hex-dir` (aggregate into a different hexagon layer), `--workers`,
`--block`, `--chunk`.

`extract-band` is available if you want the two-band merged Landsat rasters
materialised as single-band files, as the notebook did. It is not required — the
pipeline reads the `classification` band directly from multi-band inputs.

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
min_max_kelp_count = 15           # 0.675% of 2 km2 at 30 m, not 10 km2's 75
```

Revisit `min_max_kelp_count` whenever you do this — the floor counts pixels, so
it has to track the new hexagon size. The grids are anchored to the search
area's own extent, so a new layer will not line up hexagon-for-hexagon with the
supplied ones even at a matching size.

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
| `Landsat_Kelp_10km2Hex_max_kelp_count.csv` | `maxKelpCount` for the hexagons that cleared the cutoff |
| `Landsat_Kelp_10km2Hex_yearly_pass_fail.csv` | 1 = year usable, 0 = screened out, one column per year |
| `Landsat_Kelp_10km2Hex_annual_filtered.csv` | `nKelp_Sum_<year>` = kelp area in m², blank where the year failed |
| `Landsat_Kelp_10km2Hex.gpkg` | The above joined to the hexagon geometries |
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
binary, so the figure is the number of present pixels × 9 m².

## Planet: presence from detection counts

Planet does not go through the mean composite at all. Its rasters are integer
counts, one pair per region per year:

| File | Meaning |
|---|---|
| `2024q3_North_Coast_kelp_detections_cog.tif` | times kelp was detected in that pixel |
| `2024q3_Haida_Gwaii_observations_cog.tif` | times that pixel was looked at |

A pixel holds kelp in a year when it was detected at least **3** times, giving a
binary presence layer that is streamed rather than written. From it:

- **`maxKelpCount`** = pixels that cleared the bar in *any* year — a pixel-wise
  OR across years, not an average, so a single good year is enough.
- **Annual area** = pixels that cleared the bar *that* year × 9 m². Sub-pixel
  cover is deliberately discarded; presence is binary.
- **Coverage** comes from the observations rasters: a pixel counts as observed
  only if it was looked at at least **3** times. A pixel seen fewer times could
  never reach 3 detections, so counting it would let a thin image stack read as
  "looked at, no kelp" instead of as missing data. The usual 75 % rule then
  applies against `maxKelpCount`.
- **Eligibility**: hexagons need `maxKelpCount >= 750` at Planet's 3 m pixel —
  the same 0.675 % of the hexagon that Landsat's 75 represents. See
  [Deliberate differences](#deliberate-differences-from-the-notebook).

These thresholds live per sensor in `sensors.toml`:

```toml
[sensors.planet]
min_detections = 3         # optional, defaults to 3
min_observations = 3       # optional, defaults to 3
min_max_kelp_count = 750   # required, no default; see below
observations_dir = "..."   # defaults to the annual dir
```

`min_max_kelp_count` is **required** and has no fallback. It counts pixels, so a
value inherited from another sensor is not merely unset but silently wrong —
Landsat's 75 would make the filter ten times looser at Planet's 3 m pixel — so
`load_config` raises rather than guess.

Landsat and Sentinel-2 are untouched by this and still composite fractional or
percent cover as before.

## How it maps to the ArcPy notebook

| Notebook step | Here |
|---|---|
| `arcpy.env.extent = "MAXOF"` | `Grid.union` — union of input extents, snapped to the first raster's pixel grid |
| `CellStatistics(..., "MEAN")` | `composite.mean_composite`, streamed via rioxarray + dask |
| `CellStatistics(..., "MAXIMUM")` | `composite.max_composite` (Landsat annual maxima) |
| `Int(raster)` | truncation toward zero, then int16 |
| `ZonalStatisticsAsTable` | `zonal.zonal_stats` — zones rasterised on the value raster's grid using the cell-centre rule, accumulated with `np.bincount` |
| `Con(raster, 1, 0, "VALUE>0")` + zonal SUM | `zonal.positive` (`maxKelpCount`) |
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
4. **Planet no longer composites at all.** The notebook averaged the fraction
   rasters, scaled to 0-100, wrote mask rasters and thresholded the result.
   Planet now thresholds detection counts directly (≥ 3) and takes coverage from
   the observations rasters. Landsat and Sentinel-2 keep the notebook's logic.
5. **The eligibility floor scales with the grid, and is configuration.** The
   notebook applied its `maxKelpCount >= 75` to every sensor, but 75 was derived
   from Landsat's 30 m pixel in a 10 km² hexagon. Each sensor now sets
   `min_max_kelp_count` in `sensors.toml` to the count holding the same
   **0.675%** of the hexagon, so the filter keeps its selectivity:

   | Sensor | Hexagon | Pixel | px/hexagon | `min_max_kelp_count` |
   |---|---|---|---|---|
   | Landsat | 10 km² | 30 m | 11,111 | 75 |
   | Sentinel-2 | 5 km² | 10 m | 50,000 | 338 |
   | Planet | 1 km² | 3 m | 111,111 | 750 |

   Each row tracks the `hex_file` that sensor is pointed at, so the floor has to
   be recomputed whenever the grid changes — `test_config` derives it from the
   configured layer and fails if the two drift apart.

   Holding the *absolute* area constant instead (75 × 900 m² = 67,500 m²) would
   demand 6.75% of a Planet hexagon — ten times Landsat's kelp density — and cull
   perfectly good habitat purely because the grid got finer.

Everything else — the 75% coverage rule, the July rule, the
scaling factors, cell-centre zone assignment — is unchanged. The screening logic
is verified against a verbatim port of the notebook's algorithm on randomised
inputs (`tests/test_passfail.py`).

## Regional tiles and the mean composite

Sentinel-2 and Planet ship one raster per region per year — `2023q3_Haida_Gwaii_...`, `2023q3_Salish_Sea_...`, and so on — because a single BC-wide raster would be unmanageable. The union of those regions spans the entire coast, so compositing them into one file would mean a **67 Gpx / 134 GB** raster at 3 m. Landsat, at 30 m, is only 0.7 Gpx and composites fine.

The mean composite exists solely to compute `maxKelpCount`, and the hexagons cover under 5% of that bounding box. So when the union grid is too large, the pipeline skips writing the composite and streams `maxKelpCount` directly off the raster stack instead: each tile is reduced in memory, thresholded, accumulated per hexagon, and discarded. Tiles that miss every hexagon, or every raster, are never read at all — for a six-region stack that is 40 tiles out of 40,183.

Planet always takes the streaming route, since presence is a per-year threshold rather than an average and there is no composite to write. `--composite` therefore has no effect on it.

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

A quarter in which a hexagon saw **no** valid pixel does not count as a failure.
ArcGIS emits no zonal-statistics row for an all-nodata zone, so such quarters were
invisible to the notebook's logic, and that is reproduced here. The practical
effect is counterintuitive: a hexagon that is 100% cloud in July **passes**, while
one that is 60% cloud **fails**. Only partially observed quarters can fail a
hexagon-year. This is faithful to the original, but it is worth deciding whether
it is what you want.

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

82 tests covering grid alignment, zonal statistics (against a brute-force
reference), Planet's detection thresholding, the screening logic (against the
ported notebook algorithm), configuration, and end-to-end runs for every sensor.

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
  cli.py         the kelp-hex command
```
