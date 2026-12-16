"""Sensor configuration for the kelp hexagon aggregation pipeline.

Mirrors the ``sensor_config`` dictionary of the original ArcPy notebook, but the
raster locations live in a TOML file (see ``sensors.toml``) so the code does not
have to be edited to point at new data.
"""

import re
import tomllib
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Any

from kelp_hexagons.rasters import extract_year, extract_year_quarter, list_rasters

# --- Analysis constants (values taken from the original ArcPy notebook) -----

#: The eligibility floor - hexagons showing kelp in too little of their area are
#: dropped from the outputs - as a share of the hexagon rather than a pixel
#: count. The original ArcPy notebook used 75 "ever kelp" pixels, which on its
#: 10 km2 Landsat grid (11,111 pixels of 30 m) is 0.675% of the hexagon.
#:
#: Kept as the fraction because a pixel count means something different on every
#: grid: those same 75 pixels are 0.0675% of a 10 km2 hexagon at S2's 10 m, a
#: filter ten times looser, and 6.75% at Planet's 3 m, ten times stricter -
#: culling good habitat purely because the grid got finer. The count is derived
#: per run from the hexagon size and the pixel size, both of which the run
#: already knows; see :meth:`SensorConfig.kelp_count_floor`.
MIN_KELP_FRACTION = 0.00675

#: A hexagon-year passes QA when its observed-pixel count reaches this fraction
#: of the hexagon's ``maxKelpCount``.
GOOD_DATA_FRACTION = 0.75

#: A pixel counts toward ``maxKelpCount`` when the mean composite exceeds this.
KELP_PRESENCE_THRESHOLD = 0

#: Detections a Planet pixel needs before kelp counts as present there.
MIN_DETECTIONS = 3

#: Times a Planet pixel must have been looked at before it counts as observed.
#: A pixel seen fewer times than :data:`MIN_DETECTIONS` could never qualify as
#: kelp, so counting it as observed would read as "looked at, no kelp".
MIN_OBSERVATIONS = 3

#: Field holding the hexagon identifier in the hexagon layers.
ZONE_FIELD = "GRID_ID"

#: Directory holding the hexagon layers and the kelp search area, when the
#: config TOML does not say otherwise.
DEFAULT_HEX_DIR = "data"

#: Where the CSVs and joined hexagon layers go, when the TOML does not say.
DEFAULT_OUTPUT_DIR = "outputs"

#: Kelp search area layer, resolved against ``hex_dir``. ``make-grid``
#: tessellates its extent.
DEFAULT_KSA_FILE = "ksa.fgb"


@dataclass(frozen=True)
class SensorDefaults:
    """Per-sensor settings that are properties of the sensor, not of the machine."""

    hex_file: str
    #: ``fnmatch`` pattern applied to raster file names; ``None`` keeps every GeoTIFF.
    file_pattern: str | None
    #: Nodata value to assume when reading, overriding whatever the file declares.
    #: The notebook rewrote Landsat nodata to -128 in place; we apply it on read.
    force_nodata: float | None
    #: Multiplies the per-hexagon annual sums; converts pixel cover to square metres.
    px_scaling_factor: int
    #: Multiplies the mean composite. Landsat stores percent (0-100) already;
    #: S2/Planet store fractions (0-1) and are scaled to percent for comparability.
    composite_scale: float
    #: Landsat derives pass/fail from quarterly coverage; S2/Planet use annual coverage.
    quarterly_pass_fail: bool
    #: Landsat builds annual-maximum rasters from its quarterly stack.
    derive_annual_max: bool
    #: Sub-directory of ``base_dir`` holding the quarterly rasters ("" means base_dir).
    quarterly_subdir: str
    #: Sub-directory of ``base_dir`` holding the annual rasters.
    #: ``None`` means there is no convention and ``annual_dir`` must be given.
    annual_subdir: str | None
    #: Band description preferred when a raster has more than one band.
    preferred_band: str | None = None
    #: Planet reads integer detection counts and calls a pixel kelp when it was
    #: detected at least :data:`MIN_DETECTIONS` times, rather than compositing
    #: fractional cover. Coverage then comes from companion observation rasters.
    presence_from_detections: bool = False
    #: ``fnmatch`` pattern for those observation rasters; unused otherwise.
    observations_pattern: str | None = None
    #: Count ``maxKelpCount`` as the pixels with a valid (clear) look in any
    #: raster of the stack - the habitat the coverage screening is measured
    #: against - rather than the pixels whose mean cover is above zero.
    max_kelp_from_footprint: bool = False
    #: Report annual area as detection-scaled ("proxy") area: each pixel
    #: contributes its detections / observations that year times its area,
    #: rather than a whole pixel once it reaches :data:`MIN_DETECTIONS`. Only
    #: meaningful with ``presence_from_detections``; ``maxKelpCount`` and the
    #: coverage screening keep the detection threshold either way.
    proxy_area: bool = False


SENSOR_DEFAULTS: dict[str, SensorDefaults] = {
    "landsat": SensorDefaults(
        hex_file="BC_Hex_10km2_PotentialKelpArea.fgb",
        file_pattern=None,
        force_nodata=-128,
        px_scaling_factor=9,  # 30 m pixel = 900 m^2; percent cover / 100 * 900
        composite_scale=1.0,
        quarterly_pass_fail=True,
        derive_annual_max=True,
        quarterly_subdir="LSMerged_Quarterly",
        annual_subdir="Annual_Max",
        preferred_band="classification",
        # The coverage rule compares clear pixels against maxKelpCount, so both
        # count the same pixels: every pixel the time series ever saw clearly.
        max_kelp_from_footprint=True,
    ),
    "s2": SensorDefaults(
        hex_file="BC_Hex_5km2_PotentialKelpArea.fgb",
        # From v3 on, S2 ships the same three products as Planet - integer
        # detection counts, observation counts and fractional cover - and is
        # read the same way: presence is a detection threshold, coverage comes
        # from the observation rasters, and the annual rasters are the quarterly
        # ones (one q3 composite per year). The v1/v2 layout was different
        # (*frequency* rasters averaged into a composite); a run against those
        # still works by setting file_pattern, composite_scale and
        # presence_from_detections = false in the config TOML.
        file_pattern="*detections*",
        force_nodata=None,
        px_scaling_factor=100,  # 10 m pixel = 100 m^2 per present pixel
        composite_scale=1.0,  # detections are counts, not fractions
        quarterly_pass_fail=False,
        derive_annual_max=False,
        quarterly_subdir="v5",
        annual_subdir="v5",  # the same rasters serve as the annual inputs
        presence_from_detections=True,
        observations_pattern="*observations*",
    ),
    "planet": SensorDefaults(
        hex_file="BC_Hex_1km2_PotentialKelpArea.fgb",
        file_pattern="*detections*",
        force_nodata=None,
        px_scaling_factor=9,  # 3 m pixel = 9 m^2 at a detection rate of 1
        composite_scale=1.0,  # detections are counts, not fractions
        quarterly_pass_fail=False,
        derive_annual_max=False,
        quarterly_subdir="",
        annual_subdir="",  # Planet reuses the same rasters as annual inputs
        presence_from_detections=True,
        observations_pattern="*observations*",
        # Counting a pixel whole once it reached 3 detections made area grow
        # with the number of clear looks a year happened to get (+44% per
        # doubling, BC-wide); scaling by the detection rate removes most of it.
        proxy_area=True,
    ),
}


def sensor_names() -> list[str]:
    """Names of the sensors this pipeline supports."""
    return list(SENSOR_DEFAULTS)


@dataclass(frozen=True)
class SensorConfig:
    """Fully resolved settings for one pipeline run."""

    name: str
    hex_path: Path
    quarterly_dir: Path
    annual_dir: Path
    output_dir: Path
    file_pattern: str | None
    annual_pattern: str | None
    force_nodata: float | None
    px_scaling_factor: int
    composite_scale: float
    quarterly_pass_fail: bool
    derive_annual_max: bool
    preferred_band: str | None
    #: Eligibility floor in pixels, when it is pinned in the config TOML.
    #: ``None`` - the usual case - derives it from :attr:`min_kelp_fraction`,
    #: which is what keeps the filter equally strict on every grid.
    min_max_kelp_count: int | None = None
    #: Share of a hexagon that has to have shown kelp for it to be eligible.
    min_kelp_fraction: float = MIN_KELP_FRACTION
    presence_from_detections: bool = False
    observations_dir: Path | None = None
    observations_pattern: str | None = None
    min_detections: int = MIN_DETECTIONS
    min_observations: int = MIN_OBSERVATIONS
    max_kelp_from_footprint: bool = False
    proxy_area: bool = False
    #: Inclusive range of years read; rasters dated outside it are ignored
    #: everywhere, including in ``maxKelpCount``. ``None`` leaves that end open.
    first_year: int | None = None
    last_year: int | None = None
    #: Hexagon size the output names carry, e.g. ``10km2Hex``. Read off
    #: ``hex_file`` where it follows the naming convention; ``None`` means the
    #: pipeline measures it from the layer instead. See :func:`hex_label`.
    hex_label: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def output_stem(self) -> str:
        """Shared stem of every hexagon-derived output, e.g. ``Landsat_Kelp_10km2Hex``.

        The hexagon size is part of it because the same sensor aggregated into a
        different grid is a different result, not a newer one - without it, a
        5 km2 run silently overwrites the 10 km2 CSVs it should sit beside.
        """
        parts = [self.name.capitalize(), "Kelp"]
        if self.hex_label:
            parts.append(self.hex_label)
        return "_".join(parts)

    @property
    def mean_raster_path(self) -> Path:
        #: Deliberately unlabelled: the composite is a reduction over the source
        #: rasters and does not depend on the hexagons at all, so labelling it
        #: would rebuild an identical raster for every grid size.
        return self.output_dir / f"mean_{self.name}_int.tif"

    @property
    def max_kelp_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_max_kelp_count.csv"

    @property
    def pass_fail_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_yearly_pass_fail.csv"

    @property
    def annual_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_annual_filtered.csv"

    @property
    def peak_quarter_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_annual_peak_quarter.csv"

    @property
    def peak_quarter_which_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_annual_peak_quarter_which.csv"

    @property
    def detected_count_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_annual_detected_count.csv"

    @property
    def quarterly_coverage_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_quarterly_coverage.csv"

    def in_years(self, paths: list[Path]) -> list[Path]:
        """``paths`` without the rasters dated outside ``first_year``..``last_year``."""
        if self.first_year is None and self.last_year is None:
            return paths
        low = self.first_year if self.first_year is not None else -10_000
        high = self.last_year if self.last_year is not None else 10_000
        kept = []
        for path in paths:
            dated = extract_year_quarter(path.name)
            year = dated[0] if dated else extract_year(path.name)
            if year is None or low <= year <= high:
                kept.append(path)
        return kept

    def list_rasters(self, directory: Path, pattern: str | None) -> list[Path]:
        """GeoTIFFs in ``directory`` matching ``pattern``, within the year range."""
        return self.in_years(list_rasters(directory, pattern))

    def output_vector_path(self, suffix: str) -> Path:
        return self.output_dir / f"{self.output_stem}{suffix}"

    def kelp_count_floor(self, hex_area_km2: float, pixel_area_m2: float) -> int:
        """Eligibility floor in pixels for this hexagon size and pixel size.

        ``min_kelp_fraction`` of the pixels a hexagon holds, rounded up so the
        floor is never zero: 75 for a 10 km2 hexagon at 30 m, 338 for a 5 km2
        hexagon at 10 m, 750 for a 1 km2 hexagon at 3 m. The derivation only -
        a ``min_max_kelp_count`` pinned in the config overrides it, which the
        pipeline and ``inspect`` handle where they report the floor they used.
        """
        if pixel_area_m2 <= 0:
            raise ValueError(f"[{self.name}] pixel area must be positive")
        pixels = self.min_kelp_fraction * hex_area_km2 * 1e6 / pixel_area_m2
        # Rounded before the ceiling, or a hexagon measured at 10.000000000000007
        # km2 would ask for 76 pixels where the round number asks for 75. Three
        # decimals is far below any real difference between two grids and far
        # above the noise in measuring a polygon's area.
        return ceil(round(pixels, 3))

    def check_inputs(self) -> None:
        """Fail early, with an actionable message, on missing input locations."""
        if not self.hex_path.exists():
            raise FileNotFoundError(f"Hexagon layer not found: {self.hex_path}")

        required = [("quarterly_dir", self.quarterly_dir)]
        # For Landsat the annual rasters are derived, so that directory is an
        # output and is created on demand.
        if not self.derive_annual_max:
            required.append(("annual_dir", self.annual_dir))
        if self.presence_from_detections and self.observations_dir is not None:
            required.append(("observations_dir", self.observations_dir))

        for label, path in required:
            if not path.exists():
                raise FileNotFoundError(
                    f"[{self.name}] {label} does not exist: {path}\n"
                    f"Set it in your config TOML under [sensors.{self.name}] or pass "
                    f"--{label.replace('_', '-')}."
                )


#: Hexagon size in a layer name: the ``10km2`` of
#: ``BC_Hex_10km2_PotentialKelpArea.fgb``, which is what ``make-grid`` writes.
#: The decimal point may be an underscore, as in ``BC_Hex_0_5km2_...``: read
#: without it, that name says 5 km2 and the outputs are labelled for a grid ten
#: times coarser than the one they came from.
_HEX_SIZE = re.compile(r"(\d+(?:[._]\d+)?)\s*km2", re.IGNORECASE)


def hex_size_from_name(hex_path: Path | str) -> float | None:
    """The hexagon size in km2 a layer's file name carries, if it carries one."""
    match = _HEX_SIZE.search(Path(hex_path).stem)
    return float(match.group(1).replace("_", ".")) if match else None


def hex_label(area_km2: float) -> str:
    """Output-name fragment for a hexagon size, e.g. ``10km2Hex``."""
    return f"{round(area_km2, 3):g}km2Hex"


def hex_label_from_name(hex_path: Path | str) -> str | None:
    """Read the hexagon size off a layer's file name, if it carries one.

    Preferred over measuring the geometry because it costs no I/O, which keeps
    the output paths knowable before the layer is opened - ``inspect`` can print
    them, and a run's outputs do not depend on what it finds inside the file.
    Layers named some other way fall back to measurement in the pipeline.
    """
    size = hex_size_from_name(hex_path)
    return None if size is None else hex_label(size)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _resolve(base: Path, value: str | Path) -> Path:
    """Resolve ``value`` against ``base`` unless it is already absolute."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path)


@dataclass(frozen=True)
class Paths:
    """Locations shared by every command, independent of which sensor is run.

    ``make-grid`` needs these without naming a sensor: it builds a hexagon layer
    rather than reading one, so it has no ``min_max_kelp_count`` and no rasters.
    """

    #: Directory the relative paths in the TOML were resolved against - the
    #: file's own directory, or the working directory when there is no file.
    root: Path
    hex_dir: Path
    output_dir: Path
    ksa_path: Path

    def hex_path(self, hex_file: str | Path) -> Path:
        """Resolve one hexagon layer name against the configured ``hex_dir``."""
        return _resolve(self.hex_dir, hex_file)


def _read_doc(config_path: Path | None) -> tuple[dict[str, Any], Path]:
    """Parse the config TOML, and give back the directory paths resolve against."""
    if config_path is None:
        return {}, Path.cwd()

    config_path = Path(config_path).expanduser()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return tomllib.loads(config_path.read_text()), config_path.parent.resolve()


def _picker(doc: dict[str, Any], sensor: str | None, overrides: dict[str, Any] | None):
    """Build the lookup applying the precedence rules of :func:`load_config`."""
    shared = dict(doc.get("defaults", {}))
    settings = dict(doc.get("sensors", {}).get(sensor, {})) if sensor else {}
    supplied = {k: v for k, v in (overrides or {}).items() if v is not None}

    def pick(name: str, fallback: Any = None) -> Any:
        if name in supplied:
            return supplied[name]
        if name in settings:
            return settings[name]
        if name in shared:
            return shared[name]
        return fallback

    return pick, settings


def _paths(root: Path, pick) -> Paths:
    hex_dir = _resolve(root, pick("hex_dir", DEFAULT_HEX_DIR))
    return Paths(
        root=root,
        hex_dir=hex_dir,
        output_dir=_resolve(root, pick("output_dir", DEFAULT_OUTPUT_DIR)),
        ksa_path=_resolve(hex_dir, pick("ksa_file", DEFAULT_KSA_FILE)),
    )


def load_paths(
    config_path: Path | None = None,
    *,
    sensor: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Paths:
    """Resolve the shared hexagon, search area and output locations.

    Reads the same ``[defaults]`` table :func:`load_config` does, so a
    ``hex_dir`` set there moves both the layers a run reads and the layers
    ``make-grid`` writes. Naming a ``sensor`` lets that sensor's table override
    the shared values, as everywhere else.
    """
    doc, root = _read_doc(config_path)
    pick, _ = _picker(doc, sensor.lower() if sensor else None, overrides)
    return _paths(root, pick)


def load_config(
    sensor: str,
    config_path: Path | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> SensorConfig:
    """Build a :class:`SensorConfig` from sensor defaults, TOML and CLI overrides.

    Precedence, lowest to highest: :data:`SENSOR_DEFAULTS`, the ``[defaults]``
    and ``[sensors.<name>]`` tables of the TOML file, then ``overrides``.
    """
    key = sensor.lower()
    if key not in SENSOR_DEFAULTS:
        raise ValueError(
            f"Unknown sensor {sensor!r}. Valid options: {sorted(SENSOR_DEFAULTS)}"
        )
    defaults = SENSOR_DEFAULTS[key]

    doc, root = _read_doc(config_path)
    pick, settings = _picker(doc, key, overrides)

    paths = _paths(root, pick)
    hex_path = paths.hex_path(pick("hex_file", defaults.hex_file))

    base_dir_value = pick("base_dir")
    base_dir = _resolve(root, base_dir_value) if base_dir_value else None

    def sub_dir(explicit: str | None, subdir: str | None, label: str) -> Path:
        if explicit is not None:
            return _resolve(root, explicit)
        if base_dir is None or subdir is None:
            raise ValueError(
                f"[{key}] {label} is not configured. Set sensors.{key}.{label} "
                f"(or sensors.{key}.base_dir) in the config TOML, or pass "
                f"--{label.replace('_', '-')}."
            )
        return base_dir / subdir if subdir else base_dir

    file_pattern = pick("file_pattern", defaults.file_pattern)
    annual_dir = sub_dir(pick("annual_dir"), defaults.annual_subdir, "annual_dir")

    # Left as None unless it was asked for by name: the floor counts pixels, so
    # a count is only meaningful next to the grid it was worked out on, and the
    # run derives one from min_kelp_fraction that suits the grid it is given.
    min_max_kelp_count = pick("min_max_kelp_count")

    presence_from_detections = bool(
        pick("presence_from_detections", defaults.presence_from_detections)
    )
    # The observation rasters sit beside the annual detections unless told otherwise.
    observations_dir_value = pick("observations_dir")
    observations_dir = (
        _resolve(root, observations_dir_value)
        if observations_dir_value
        else (annual_dir if presence_from_detections else None)
    )

    proxy_area = bool(pick("proxy_area", defaults.proxy_area))
    if proxy_area and not presence_from_detections:
        raise ValueError(
            f"[{key}] proxy_area needs presence_from_detections: the detection "
            f"rate is read from the detections and observations rasters."
        )

    return SensorConfig(
        name=key,
        hex_path=hex_path,
        quarterly_dir=sub_dir(
            pick("quarterly_dir"), defaults.quarterly_subdir, "quarterly_dir"
        ),
        annual_dir=annual_dir,
        output_dir=paths.output_dir,
        file_pattern=file_pattern,
        annual_pattern=pick("annual_pattern", file_pattern),
        force_nodata=pick("force_nodata", defaults.force_nodata),
        px_scaling_factor=int(pick("px_scaling_factor", defaults.px_scaling_factor)),
        composite_scale=float(pick("composite_scale", defaults.composite_scale)),
        quarterly_pass_fail=bool(
            pick("quarterly_pass_fail", defaults.quarterly_pass_fail)
        ),
        derive_annual_max=bool(pick("derive_annual_max", defaults.derive_annual_max)),
        preferred_band=pick("preferred_band", defaults.preferred_band),
        presence_from_detections=presence_from_detections,
        observations_dir=observations_dir,
        observations_pattern=pick(
            "observations_pattern", defaults.observations_pattern
        ),
        min_detections=int(pick("min_detections", MIN_DETECTIONS)),
        min_observations=int(pick("min_observations", MIN_OBSERVATIONS)),
        max_kelp_from_footprint=bool(
            pick("max_kelp_from_footprint", defaults.max_kelp_from_footprint)
        ),
        proxy_area=proxy_area,
        first_year=_optional_int(pick("first_year")),
        last_year=_optional_int(pick("last_year")),
        min_max_kelp_count=(
            None if min_max_kelp_count is None else int(min_max_kelp_count)
        ),
        min_kelp_fraction=float(pick("min_kelp_fraction", MIN_KELP_FRACTION)),
        hex_label=pick("hex_label", hex_label_from_name(hex_path)),
        extras={k: v for k, v in settings.items() if k.startswith("x_")},
    )
