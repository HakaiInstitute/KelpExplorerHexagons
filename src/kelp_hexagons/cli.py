"""Command line interface: ``kelp-hex``."""

import argparse
import logging
import sys
from pathlib import Path

import rasterio
from rasterio.errors import RasterioIOError

from kelp_hexagons import rasters
from kelp_hexagons.config import load_config, load_paths, sensor_names
from kelp_hexagons.extent import DEFAULT_TILE, ExtentOptions, build_extent
from kelp_hexagons.grid import Grid
from kelp_hexagons.hexagons import hex_area_km2, read_hexagons
from kelp_hexagons.hexgrid import make_grid, output_name
from kelp_hexagons.pipeline import (
    MAX_COMPOSITE_PIXELS,
    MAX_COMPOSITE_RASTERS,
    RunOptions,
    run,
)
from kelp_hexagons.preprocess import extract_band

log = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("sensors.toml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kelp-hex",
        description="Aggregate kelp rasters into the Kelp Explorer hexagon grids.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Run the full aggregation for one sensor."
    )
    _add_config_args(run_parser)
    run_parser.add_argument(
        "--output-dir", type=Path, help="Where the CSVs and hexagon layers are written."
    )
    run_parser.add_argument(
        "--format",
        dest="output_formats",
        action="append",
        choices=[".gpkg", ".geojson", ".parquet", ".fgb", ".shp"],
        help="Output vector format; repeat for several (default: .gpkg).",
    )
    run_parser.add_argument(
        "--annual-max-dir",
        type=Path,
        help="Where derived Landsat annual maxima go (default: the annual dir).",
    )
    run_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild composites even when the output files already exist.",
    )
    run_parser.add_argument(
        "--reuse-max-kelp-count",
        action="store_true",
        help="Take maxKelpCount from the hexagon layer instead of recomputing it.",
    )
    run_parser.add_argument(
        "--all-hexagons",
        action="store_true",
        help=(
            "Summarise every hexagon in the layer instead of only those "
            "clearing the min_max_kelp_count floor. maxKelpCount is still "
            "counted - the coverage screening measures against it - but nothing "
            "is dropped, not for falling short of the floor and not for lying "
            "outside the rasters; a hexagon no raster reached is reported null."
        ),
    )
    run_parser.add_argument(
        "--composite",
        choices=["auto", "always", "never"],
        default="auto",
        help=(
            "Write the mean composite to disk. 'auto' skips it when the union "
            "grid is too large (e.g. Planet's regional stack). maxKelpCount is "
            "the same either way."
        ),
    )
    run_parser.add_argument(
        "--block", type=int, default=1024, help="Zonal statistics tile size in pixels."
    )
    run_parser.add_argument(
        "--chunk", type=int, default=1024, help="Composite dask chunk size in pixels."
    )
    run_parser.add_argument(
        "--workers", type=int, help="Worker threads (default: dask's choice)."
    )
    run_parser.set_defaults(func=_cmd_run)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="List the rasters a run would use and how their dates were parsed.",
    )
    _add_config_args(inspect_parser)
    inspect_parser.set_defaults(func=_cmd_inspect)

    extent_parser = subparsers.add_parser(
        "extent",
        help="Polygonize the kelp extent into a GeoParquet layer.",
        description=(
            "Trace the kelp pixels as polygons, across every region at once. A "
            "pixel holds kelp in a year when it was detected at least "
            "min_detections times (Planet, S2) or showed cover in some quarter "
            "(Landsat). By default a pixel counts when it held kelp in any year; "
            "--annual writes one set of polygons per year instead, with a year "
            "column."
        ),
    )
    _add_config_args(extent_parser)
    extent_parser.add_argument(
        "--annual",
        action="store_true",
        help="Write the extent per year rather than across all years.",
    )
    extent_parser.add_argument(
        "--output-dir", type=Path, help="Where the GeoParquet is written."
    )
    extent_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file, name and all (default: <output-dir>/"
        "<Sensor>_Kelp_Extent[_Annual].parquet).",
    )
    extent_parser.add_argument(
        "--tile",
        type=int,
        default=DEFAULT_TILE,
        help=f"Polygonizing tile size in pixels (default: {DEFAULT_TILE}).",
    )
    extent_parser.add_argument(
        "--workers", type=int, help="Worker processes (default: one per CPU)."
    )
    extent_parser.set_defaults(func=_cmd_extent)

    grid_parser = subparsers.add_parser(
        "make-grid",
        help="Build a hexagon layer covering the kelp search area.",
        description=(
            "Tessellate the kelp search area's extent with regular hexagons of "
            "the given size, drop the ones that miss the search area, and write "
            "the result to the configured hexagon directory as a FlatGeobuf."
        ),
    )
    grid_parser.add_argument(
        "area", type=float, help="Area of each hexagon, in square kilometres."
    )
    grid_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"TOML file supplying hex_dir and ksa_file (default: {DEFAULT_CONFIG}).",
    )
    grid_parser.add_argument(
        "--ksa", type=Path, help="Kelp search area layer; overrides ksa_file."
    )
    grid_parser.add_argument(
        "--hex-dir",
        type=Path,
        help="Write the layer to this directory instead of hex_dir, keeping the name.",
    )
    grid_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file, name and all (default: <hex-dir>/"
        "BC_Hex_<area>km2_PotentialKelpArea.fgb).",
    )
    grid_parser.add_argument(
        "--overwrite", action="store_true", help="Replace the output file if it exists."
    )
    grid_parser.set_defaults(func=_cmd_make_grid)

    prep = subparsers.add_parser(
        "extract-band",
        help="Write the named band of multi-band rasters as single-band GeoTIFFs.",
    )
    prep.add_argument("--src-dir", type=Path, required=True)
    prep.add_argument("--dest-dir", type=Path, required=True)
    prep.add_argument("--band-name", default="classification")
    prep.add_argument("--pattern", help="fnmatch pattern for input file names.")
    prep.add_argument(
        "--force-nodata", type=float, help="Nodata value to stamp on the outputs."
    )
    prep.add_argument("--overwrite", action="store_true")
    prep.set_defaults(func=_cmd_extract_band)

    return parser


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sensor", required=True, choices=sensor_names(), help="Sensor to process."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"TOML file describing raster locations (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--hex-file",
        type=Path,
        help="Override the hexagon layer; relative to --hex-dir unless absolute.",
    )
    parser.add_argument(
        "--hex-dir", type=Path, help="Override the directory the layers live in."
    )
    parser.add_argument("--base-dir", type=Path, help="Override the sensor base dir.")
    parser.add_argument(
        "--quarterly-dir", type=Path, help="Override the quarterly raster dir."
    )
    parser.add_argument(
        "--annual-dir", type=Path, help="Override the annual raster dir."
    )
    parser.add_argument(
        "--first-year",
        type=int,
        help="Leave out rasters dated before this year.",
    )


def _config_path(args: argparse.Namespace) -> Path | None:
    """The config TOML to read, or ``None`` to fall back to the built-in defaults.

    A missing file is an error when it was asked for by name, but not when it is
    merely the default that happens not to be there.
    """
    config_path = args.config if args.config and Path(args.config).exists() else None
    if args.config and config_path is None and args.config != DEFAULT_CONFIG:
        raise FileNotFoundError(f"Config file not found: {args.config}")
    return config_path


def _config_from_args(args: argparse.Namespace):
    return load_config(
        args.sensor,
        _config_path(args),
        overrides={
            "hex_file": args.hex_file,
            "hex_dir": args.hex_dir,
            "base_dir": args.base_dir,
            "quarterly_dir": args.quarterly_dir,
            "annual_dir": args.annual_dir,
            "first_year": args.first_year,
            "output_dir": getattr(args, "output_dir", None),
        },
    )


def _cmd_run(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    options = RunOptions(
        block=args.block,
        chunk=args.chunk,
        workers=args.workers,
        output_formats=tuple(args.output_formats or [".gpkg"]),
        reuse_intermediates=not args.overwrite,
        reuse_max_kelp_count=args.reuse_max_kelp_count,
        all_hexagons=args.all_hexagons,
        annual_max_dir=args.annual_max_dir,
        composite=args.composite,
    )
    run(config, options)
    return 0


def _cmd_extent(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    options = ExtentOptions(
        annual=args.annual,
        output=args.output,
        tile=args.tile,
        workers=args.workers,
    )
    frame = build_extent(config, options)
    print(f"Wrote {len(frame)} kelp polygons")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    print(f"sensor            {config.name}")
    print(f"hexagons          {config.hex_path}")
    print(f"quarterly dir     {config.quarterly_dir}")
    print(f"annual dir        {config.annual_dir}")
    print(f"output dir        {config.output_dir}")
    if config.hex_label:
        print(f"output names      {config.output_stem}_*")
    else:
        print(
            f"output names      {config.output_stem}_* plus the hexagon size, "
            f"which is measured from the layer at run time"
        )
    print(f"file pattern      {config.file_pattern or '(all GeoTIFFs)'}")
    print(f"forced nodata     {config.force_nodata}")
    print(f"composite scale   {config.composite_scale}")
    print(f"pixel scaling     {config.px_scaling_factor} m2 per unit cover")
    print(f"quarterly QA      {config.quarterly_pass_fail}")
    if config.first_year is not None or config.last_year is not None:
        print(
            f"years             {config.first_year or '...'}-{config.last_year or '...'}"
        )
    if config.max_kelp_from_footprint:
        print("maxKelpCount      pixels with a clear look in any raster")
    print(f"eligibility floor {_floor_summary(config)}")

    listings = [
        ("quarterly", config.quarterly_dir, config.file_pattern),
        ("annual", config.annual_dir, config.annual_pattern),
    ]
    if config.presence_from_detections:
        print(f"kelp present at   >= {config.min_detections} detections")
        print(f"observed at       >= {config.min_observations} observations")
        if config.observations_dir is not None:
            listings.append(
                ("observation", config.observations_dir, config.observations_pattern)
            )

    for label, directory, pattern in listings:
        print(f"\n{label} rasters in {directory}:")
        if not directory.exists():
            print("  (directory does not exist)")
            continue
        found = config.list_rasters(directory, pattern)
        if not found:
            print("  (none matched)")
        for path in found:
            year = rasters.extract_year(path.name)
            quarter = rasters.extract_year_quarter(path.name)
            stamp = f"{quarter[0]} {quarter[1]}" if quarter else f"{year}"
            print(f"  {path.name}  ->  {stamp}{_grid_summary(path)}")

    _report_union_grid(config)
    return 0


def _floor_summary(config) -> str:
    """The eligibility floor, worked out the way the run will work it out.

    A run derives the floor from the layer it is handed and the rasters it
    finds, so the honest preview reads both here too rather than quoting the
    fraction and leaving the reader to do the arithmetic. Either can be missing
    - inspect is often the command you reach for when they are - so the share
    alone is a fine answer.
    """
    share = f"{config.min_kelp_fraction * 100:g}% of each hexagon"
    if config.min_max_kelp_count is not None:
        return (
            f">= {config.min_max_kelp_count} maxKelpCount pixels, pinned in "
            f"the config (the shared floor is {share})"
        )

    sizes = _hexagon_and_pixel(config)
    if sizes is None:
        return f"{share}, in pixels once the hexagons and the rasters are read"
    area_km2, pixel_m = sizes
    floor = config.kelp_count_floor(area_km2, pixel_m**2)
    return (
        f">= {floor} maxKelpCount pixels ({share}: {area_km2:g} km2 at {pixel_m:g} m)"
    )


def _hexagon_and_pixel(config) -> tuple[float, float] | None:
    """Hexagon size in km2 and pixel size in metres, or ``None`` if unreadable."""
    try:
        area_km2 = hex_area_km2(read_hexagons(config.hex_path))
        paths = config.list_rasters(config.quarterly_dir, config.file_pattern)
        if not paths:
            return None
        with rasterio.open(paths[0]) as src:
            if src.crs is not None and src.crs.is_geographic:
                return None
            return area_km2, abs(src.transform.a)
    except OSError, RasterioIOError, ValueError, KeyError:
        return None


def _grid_summary(path: Path) -> str:
    """CRS, size and pixel size of one raster, for the inspect listing."""
    try:
        with rasterio.open(path) as src:
            epsg = src.crs.to_epsg() if src.crs else None
            crs = f"EPSG:{epsg}" if epsg else str(src.crs)
            return (
                f"  [{crs}, {src.width}x{src.height}, "
                f"{abs(src.transform.a):g} m, nodata={src.nodata}]"
            )
    except RasterioIOError as error:  # pragma: no cover - unreadable input
        return f"  [unreadable: {error}]"


def _report_union_grid(config) -> None:
    """Report the combined analysis grid, and whether it can be written out."""
    if not config.quarterly_dir.exists():
        return
    paths = config.list_rasters(config.quarterly_dir, config.file_pattern)
    if not paths:
        return

    print("\nanalysis grid (union of the source rasters):")
    try:
        grid = Grid.union(paths)
    except ValueError as error:
        print(f"  cannot be built: {error}")
        return

    pixels = grid.width * grid.height
    print(f"  {grid.width} x {grid.height} px = {pixels / 1e9:.1f} Gpx, {grid.crs}")
    if config.presence_from_detections:
        print("  no composite is built; presence is streamed from the detections.")
    elif pixels > MAX_COMPOSITE_PIXELS:
        print(
            f"  too large to write as one composite (~{pixels * 2 / 1e9:.0f} GB "
            f"as int16); maxKelpCount will be streamed from the source rasters."
        )
    elif len(paths) > MAX_COMPOSITE_RASTERS:
        print(
            f"  {len(paths)} rasters is too deep a stack to composite in one "
            f"pass (the limit is {MAX_COMPOSITE_RASTERS}); maxKelpCount will be "
            f"streamed from the source rasters instead."
        )
    else:
        print(f"  mean composite would be ~{pixels * 2 / 1e9:.1f} GB as int16.")


def _cmd_make_grid(args: argparse.Namespace) -> int:
    paths = load_paths(_config_path(args))
    # Written into hex_dir, not beside the search area, so a new layer lands
    # where the sensors look for their hexagons and only hex_file has to change.
    # --hex-dir moves the output alone: it reads as "write it here", so letting
    # it also relocate the search area would only lose track of the input.
    hex_dir = args.hex_dir or paths.hex_dir
    path, frame = make_grid(
        args.area,
        ksa_path=args.ksa or paths.ksa_path,
        output_path=args.output or hex_dir / output_name(args.area),
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(frame)} hexagons of {args.area:g} km2 to {path}")
    return 0


def _cmd_extract_band(args: argparse.Namespace) -> int:
    written = extract_band(
        args.src_dir,
        args.dest_dir,
        band_name=args.band_name,
        pattern=args.pattern,
        force_nodata=args.force_nodata,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(written)} raster(s) to {args.dest_dir}")
    return 0


def _lift_descriptor_limit() -> None:
    """Raise the open-file soft limit to the hard limit, where that is allowed.

    Streaming a deep raster stack holds one handle open per raster per worker
    thread, which runs to a few thousand files. Linux almost always ships a
    soft limit of 1024 against a hard limit in the hundreds of thousands, and
    raising your own soft limit needs no privileges - so take the headroom
    rather than making the caller remember `ulimit -n`. Failing is fine: the
    zonal stage caps its own thread count against whatever limit it ends up
    with, and merely runs narrower.
    """
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
            log.debug("Raised the open-file limit from %s to %s", soft, hard)
    except ImportError, AttributeError, OSError, ValueError:
        log.debug("Could not raise the open-file limit", exc_info=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    _lift_descriptor_limit()
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
