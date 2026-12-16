"""Raster discovery, file-name parsing and band selection."""

import fnmatch
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import rasterio

log = logging.getLogger(__name__)

RASTER_SUFFIXES = (".tif", ".tiff")

#: Landsat quarterly rasters are named ``..._YYYY-MM-DD.tif``; the start month of
#: each quarter maps to a quarter label.
_MONTH_TO_QUARTER = {1: "Q1", 4: "Q2", 7: "Q3", 10: "Q4"}

_YEAR_RE = re.compile(r"(\d{4})")


def list_rasters(
    directory: Path, pattern: str | None = None, first_year: int | None = None
) -> list[Path]:
    """GeoTIFFs in ``directory``, optionally filtered by an ``fnmatch`` pattern.

    Non-recursive and sorted, matching ``arcpy.ListRasters`` in the original
    notebook. ``first_year`` drops rasters dated before it; a name with no year
    in it is kept, to be reported by whatever labels it.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    found = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in RASTER_SUFFIXES
    ]
    if pattern:
        found = [p for p in found if fnmatch.fnmatch(p.name, pattern)]
    if first_year is not None:
        found = [p for p in found if (extract_year(p.name) or first_year) >= first_year]
    return sorted(found)


def extract_year(filename: str) -> int | None:
    """Year encoded in a raster file name.

    Reproduces the notebook's heuristic: the third underscore-separated token if
    it parses as an integer, otherwise the first four-digit run in the name.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) > 2:
        try:
            return int(parts[2])
        except ValueError:
            pass
    match = _YEAR_RE.search(stem)
    return int(match.group(1)) if match else None


def extract_year_quarter(filename: str) -> tuple[int, str] | None:
    """``(year, quarter)`` for a Landsat quarterly raster named ``..._YYYY-MM-DD.tif``."""
    token = Path(filename).stem.split("_")[-1]
    try:
        # A calendar date parsed out of a file name; time zone is meaningless here.
        date = datetime.strptime(token, "%Y-%m-%d")  # noqa: DTZ007
    except ValueError:
        return None
    quarter = _MONTH_TO_QUARTER.get(date.month)
    return (date.year, quarter) if quarter else None


@dataclass(frozen=True)
class RasterRef:
    """A raster together with the time period it represents."""

    path: Path
    year: int
    quarter: str | None = None

    @property
    def period(self) -> str:
        return f"{self.year}_{self.quarter}" if self.quarter else str(self.year)


def label_by_year(paths: list[Path]) -> list[RasterRef]:
    """Attach a year to each raster, dropping (and logging) unparseable names."""
    refs = []
    for path in paths:
        year = extract_year(path.name)
        if year is None:
            log.warning("Could not extract year from %s - skipping", path.name)
            continue
        refs.append(RasterRef(path=path, year=year))
    return refs


def label_by_quarter(paths: list[Path]) -> list[RasterRef]:
    """Attach a year and quarter to each raster, dropping unparseable names."""
    refs = []
    for path in paths:
        parsed = extract_year_quarter(path.name)
        if parsed is None:
            log.warning("Could not parse year/quarter from %s - skipping", path.name)
            continue
        year, quarter = parsed
        refs.append(RasterRef(path=path, year=year, quarter=quarter))
    return refs


def group_by_year(refs: list[RasterRef]) -> dict[int, list[RasterRef]]:
    """Group raster references by year, preserving order within each year."""
    grouped: dict[int, list[RasterRef]] = defaultdict(list)
    for ref in refs:
        grouped[ref.year].append(ref)
    return dict(sorted(grouped.items()))


def select_band(dataset: rasterio.DatasetReader, preferred: str | None = None) -> int:
    """1-based index of the band to analyse.

    Some merged Landsat rasters carry a second band; the original workflow kept
    the band described as ``classification``. Falls back to band 1.
    """
    if preferred and dataset.count > 1:
        for index, description in enumerate(dataset.descriptions, start=1):
            if description and description.strip().lower() == preferred.lower():
                return index
        log.warning(
            "%s has %d bands but no band named %r; using band 1",
            Path(dataset.name).name,
            dataset.count,
            preferred,
        )
    return 1


def effective_nodata(
    dataset: rasterio.DatasetReader, force_nodata: float | None
) -> float | None:
    """Nodata value to honour when reading, applying any configured override.

    The notebook rewrote Landsat nodata to -128 on disk; overriding on read has
    the same effect without mutating the source files.
    """
    return force_nodata if force_nodata is not None else dataset.nodata


#: The token that tells a detections raster from its observations companion:
#: ``2024q3_North_Coast_kelp_detections_cog.tif`` and
#: ``2024q3_North_Coast_observations_cog.tif`` for Planet,
#: ``2024q3_BC_s2l2a_kelp_detections_cog.tif`` and ``..._observations_cog.tif``
#: for Sentinel-2.
_PAIR_TOKEN = re.compile(r"(kelp_)?detections|observations", re.IGNORECASE)


def pair_key(path: Path) -> str:
    """A raster's name with its detections/observations token taken out."""
    return _PAIR_TOKEN.sub("", Path(path).name).lower()


def pair_observations(
    detections: list[Path], observations: list[Path]
) -> dict[Path, Path]:
    """Map each detections raster to the observations raster of the same scene.

    Pairs are matched on the name with the detections/observations token
    removed, so region and year have to agree. A detections raster with no
    partner is an error: its detection rate cannot be worked out, and leaving it
    out would silently drop a region from that year's area.
    """
    by_key = {pair_key(path): path for path in observations}
    pairs = {}
    missing = []
    for path in detections:
        partner = by_key.get(pair_key(path))
        if partner is None:
            missing.append(path.name)
        else:
            pairs[path] = partner
    if missing:
        raise FileNotFoundError(
            "No observations raster pairs with " + ", ".join(sorted(missing))
        )
    return pairs
