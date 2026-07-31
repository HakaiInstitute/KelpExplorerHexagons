# Kelp Explorer hexagon aggregation

Aggregates per-pixel kelp rasters into the Kelp Explorer hexagon grids. This is an
open-source replacement for `arc_example.ipynb`: no ArcGIS, no `arcpy`, no file
geodatabases. It reads the hexagon layers from `data/*.json` (EPSG:3005 GeoJSON)
and writes CSVs plus a joined hexagon layer.

Supports all three sensors from the original notebook: **Landsat**, **Sentinel-2**
and **PlanetScope**.

| | Landsat | Sentinel-2 | Planet |
|---|---|---|---|
| Hexagons | `BC_Hex_10km2` | `BC_Hex_4km2` | `BC_Hex_1km2` |
| File filter | all GeoTIFFs | `*frequency*` | `*fraction*` |
| Pixel values | percent cover (0-100) | fraction (0-1) | fraction (0-1) |
| Nodata | forced to -128 | from the file | from the file |
| Area per unit cover | 9 m² (30 m pixel) | 100 m² (10 m pixel) | 9 m² (3 m pixel) |
| Quality screening | per quarter | per year | per year |
| Annual rasters | built from the quarterly stack | supplied | same files as input |

## Install

```bash
uv sync
```

## Configure

Raster locations live in `sensors.toml`, which assumes the geospatial share is
mounted at `/mnt/geospatial` — the same root the DVC remote uses, and the Linux
equivalent of the old `H:` drive. The hexagon layers already resolve to `data/`.

```toml
[sensors.landsat]
base_dir = "/mnt/geospatial/Internal/OngoingProjects/Kelp_Explorer/MVP/Landsat_CentralCoast_Inputs/BritishColumbia_quarterly_GeoTIFF_outputs_v01"
```

Sub-directories follow the notebook's conventions (`LSMerged_Quarterly`,
`Annual_Max`, `v1`), so `base_dir` is usually all you need. Anything can be
overridden per-run on the command line.

## Use

```bash
# See which rasters would be used and how their dates were parsed - always do this first
uv run kelp-hex inspect --sensor landsat

# Run the aggregation
uv run kelp-hex run --sensor landsat
uv run kelp-hex run --sensor s2     --format .gpkg --format .geojson
uv run kelp-hex run --sensor planet --quarterly-dir /mnt/planet --annual-dir /mnt/planet
```

Useful flags: `--overwrite` (rebuild composites instead of reusing them),
`--annual-max-dir` (write derived Landsat annual maxima somewhere other than the
source share, e.g. when it is read-only), `--reuse-max-kelp-count` (take
`maxKelpCount` from the hexagon layer rather than recomputing it), `--workers`,
`--block`, `--chunk`.

`extract-band` is available if you want the two-band merged Landsat rasters
materialised as single-band files, as the notebook did. It is not required — the
pipeline reads the `classification` band directly from multi-band inputs.

## Outputs

Written to `outputs/` (configurable):

| File | Contents |
|---|---|
| `mean_<sensor>_int.tif` | Mean composite over all input rasters, percent cover, int16 (skipped for large grids — see below) |
| `<sensor>_max_kelp_count.csv` | `maxKelpCount` for the hexagons that cleared the cutoff |
| `<sensor>_yearly_pass_fail.csv` | 1 = year usable, 0 = screened out, one column per year |
| `<sensor>_annual_kelp_filtered.csv` | `nKelp_Sum_<year>` = kelp area in m², blank where the year failed |
| `<sensor>_Kelp_Hexagons_AnnualKelp.gpkg` | The above joined to the hexagon geometries |

**Units.** `nKelp_Sum_<year>` is kelp area in square metres: summed pixel cover
multiplied by the sensor's area-per-unit-cover factor.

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

Everything else — thresholds (75 pixels, 75% coverage), the July rule, the
scaling factors, cell-centre zone assignment — is unchanged. The screening logic
is verified against a verbatim port of the notebook's algorithm on randomised
inputs (`tests/test_passfail.py`).

## Regional tiles and the mean composite

Planet (and potentially S2) ships one raster per region per year — `2023q3_Haida_Gwaii_kelp_fraction_cog.tif`, `2023q3_Salish_Sea_...`, and so on — because a single BC-wide raster would be unmanageable. The union of those regions spans the entire coast, so compositing them into one file would mean a **67 Gpx / 134 GB** raster at 3 m. Landsat, at 30 m, is only 0.7 Gpx and composites fine.

The mean composite exists solely to compute `maxKelpCount`, and the hexagons cover under 5% of that bounding box. So when the union grid is too large, the pipeline skips writing the composite and streams `maxKelpCount` directly off the raster stack instead: each tile is averaged in memory, thresholded, accumulated per hexagon, and discarded. Tiles that miss every hexagon, or every raster, are never read at all — for a six-region Planet stack that is 40 tiles out of 40,183.

Both routes are verified to produce identical counts (`tests/test_zonal.py`), including the truncation to int16 that decides borderline pixels. Control it with:

```bash
--composite auto     # default: skip once the grid exceeds ~2 Gpx
--composite always   # force the file, whatever the size
--composite never    # always stream
```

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

Memory does **not** scale with raster size — both the composite and the zonal
statistics stream in tiles. Peak usage is dominated by GDAL's block cache, so cap
it if you are memory constrained:

```bash
GDAL_CACHEMAX=256 uv run kelp-hex run --sensor landsat
```

## Tests

```bash
uv run pytest
```

66 tests covering grid alignment, zonal statistics (against a brute-force
reference), the screening logic (against the ported notebook algorithm),
configuration, and end-to-end runs for every sensor.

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
