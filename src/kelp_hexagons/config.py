"""Sensor configuration for the kelp hexagon aggregation pipeline.

Mirrors the ``sensor_config`` dictionary of the original ArcPy notebook, but the
raster locations live in a TOML file (see ``sensors.toml``) so the code does not
have to be edited to point at new data.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Analysis constants (values taken from the original ArcPy notebook) -----

#: The eligibility floor - hexagons with fewer than N "ever kelp" pixels are
#: dropped from the outputs - is deliberately *not* here. It counts pixels, so
#: it has to track pixel and hexagon size, which makes it a property of the
#: dataset rather than of the algorithm. It lives per sensor in ``sensors.toml``
#: as ``min_max_kelp_count`` and is required; see that file for the derivation.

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


SENSOR_DEFAULTS: dict[str, SensorDefaults] = {
    "landsat": SensorDefaults(
        hex_file="BC_Hex_10km2_PotentialKelpArea.json",
        file_pattern=None,
        force_nodata=-128,
        px_scaling_factor=9,  # 30 m pixel = 900 m^2; percent cover / 100 * 900
        composite_scale=1.0,
        quarterly_pass_fail=True,
        derive_annual_max=True,
        quarterly_subdir="LSMerged_Quarterly",
        annual_subdir="Annual_Max",
        preferred_band="classification",
    ),
    "s2": SensorDefaults(
        hex_file="BC_Hex_4km2_PotentialKelpArea.json",
        file_pattern="*frequency*",
        force_nodata=None,
        px_scaling_factor=100,  # 10 m pixel = 100 m^2; fraction * 100
        composite_scale=100.0,
        quarterly_pass_fail=False,
        derive_annual_max=False,
        quarterly_subdir="v1",
        annual_subdir=None,
    ),
    "planet": SensorDefaults(
        hex_file="BC_Hex_1km2_PotentialKelpAreaV2.fgb",
        file_pattern="*detections*",
        force_nodata=None,
        px_scaling_factor=9,  # 3 m pixel = 9 m^2 per present pixel
        composite_scale=1.0,  # detections are counts, not fractions
        quarterly_pass_fail=False,
        derive_annual_max=False,
        quarterly_subdir="",
        annual_subdir="",  # Planet reuses the same rasters as annual inputs
        presence_from_detections=True,
        observations_pattern="*observations*",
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
    #: Eligibility floor in pixels; required, and set per sensor in the config
    #: TOML because it has to track pixel and hexagon size.
    min_max_kelp_count: int
    presence_from_detections: bool = False
    observations_dir: Path | None = None
    observations_pattern: str | None = None
    min_detections: int = MIN_DETECTIONS
    min_observations: int = MIN_OBSERVATIONS
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_raster_path(self) -> Path:
        return self.output_dir / f"mean_{self.name}_int.tif"

    @property
    def pass_fail_csv(self) -> Path:
        return self.output_dir / f"{self.name}_yearly_pass_fail.csv"

    @property
    def annual_csv(self) -> Path:
        return self.output_dir / f"{self.name}_annual_kelp_filtered.csv"

    def output_vector_path(self, suffix: str) -> Path:
        return self.output_dir / f"{self.name}_Kelp_Hexagons_AnnualKelp{suffix}"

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


def _resolve(base: Path, value: str | Path) -> Path:
    """Resolve ``value`` against ``base`` unless it is already absolute."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path)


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

    doc: dict[str, Any] = {}
    root = Path.cwd()
    if config_path is not None:
        config_path = Path(config_path).expanduser()
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        doc = tomllib.loads(config_path.read_text())
        root = config_path.parent.resolve()

    shared = dict(doc.get("defaults", {}))
    settings = dict(doc.get("sensors", {}).get(key, {}))
    supplied = {k: v for k, v in (overrides or {}).items() if v is not None}

    def pick(name: str, fallback: Any = None) -> Any:
        if name in supplied:
            return supplied[name]
        if name in settings:
            return settings[name]
        if name in shared:
            return shared[name]
        return fallback

    hex_dir = _resolve(root, pick("hex_dir", "data"))
    output_dir = _resolve(root, pick("output_dir", "outputs"))
    hex_path = _resolve(hex_dir, pick("hex_file", defaults.hex_file))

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

    # No fallback on purpose. The floor counts pixels, so a value borrowed from
    # another sensor is silently wrong rather than merely unset - inheriting
    # Landsat's 75 would make the filter ten times looser at Planet's 3 m pixel.
    min_max_kelp_count = pick("min_max_kelp_count")
    if min_max_kelp_count is None:
        raise ValueError(
            f"[{key}] min_max_kelp_count is not configured. Set "
            f"sensors.{key}.min_max_kelp_count in the config TOML. It is the "
            f"eligibility floor in pixels, so it depends on this sensor's pixel "
            f"and hexagon size - see the derivation in sensors.toml."
        )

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

    return SensorConfig(
        name=key,
        hex_path=hex_path,
        quarterly_dir=sub_dir(
            pick("quarterly_dir"), defaults.quarterly_subdir, "quarterly_dir"
        ),
        annual_dir=annual_dir,
        output_dir=output_dir,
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
        min_max_kelp_count=int(min_max_kelp_count),
        extras={k: v for k, v in settings.items() if k.startswith("x_")},
    )
