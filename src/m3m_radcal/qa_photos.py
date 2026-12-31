"""Reads calibrated photos once and keeps the small summaries the QA report needs."""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio

from m3m_radcal.io_geotiff import NODATA, read_reflectance
from m3m_radcal.irradiance import is_attitude_suspect
from m3m_radcal.metadata import M3MImageMetadata, read_metadata_batch_lenient

log = logging.getLogger(__name__)

BAND_ORDER: tuple[str, ...] = ("Green", "Red", "RedEdge", "NIR")
NDVI_THRESHOLD = 0.20

_GRID = (27, 36)  # averaging blocks per photo, 72 x 72 px at full size
_HIST_RANGE = (-0.05, 1.05)
_HIST_BINS = 110
_METRES_PER_DEGREE = 111_320.0
# A capture holds four bands in memory at once, so fewer threads than calibration.
_WORKERS = 4


@dataclass(frozen=True, slots=True)
class Photo:
    """One calibrated photo, reduced to block means."""

    name: str
    band: str
    time: datetime
    east: float  # metres from the middle of the flight
    north: float
    height: float  # above take-off, metres
    yaw: float  # degrees clockwise from north that the top of the photo faces
    pitch: float  # gimbal, -90 is straight down
    focal_px: float
    size_px: tuple[int, int]  # rows, columns
    irradiance: float
    attitude_suspect: bool
    mode: str | None  # as written into the file by the calibration
    rho: float | None
    dtype: str
    median: float
    blocks: np.ndarray  # mean reflectance per block, NaN where empty


@dataclass(slots=True)
class Running:
    """Mean and standard deviation of values that arrive in pieces."""

    n: int = 0
    total: float = 0.0
    squares: float = 0.0

    def add(self, values: np.ndarray) -> None:
        v = values.astype(np.float64)
        self.n += v.size
        self.total += float(v.sum())
        self.squares += float(np.square(v).sum())

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else math.nan

    @property
    def std(self) -> float:
        if not self.n:
            return math.nan
        return math.sqrt(max(self.squares / self.n - self.mean**2, 0.0))


@dataclass(slots=True)
class BandValues:
    """Distribution of the sampled pixels of one band."""

    edges: np.ndarray = field(
        default_factory=lambda: np.linspace(*_HIST_RANGE, _HIST_BINS + 1)
    )
    counts: np.ndarray = field(
        default_factory=lambda: np.zeros(_HIST_BINS, dtype=np.int64)
    )
    pixels: Running = field(default_factory=Running)
    n_photos: int = 0
    n_below: int = 0
    n_above: int = 0

    @property
    def pct_below(self) -> float:
        return 100.0 * self.n_below / self.pixels.n if self.pixels.n else 0.0

    @property
    def pct_above(self) -> float:
        return 100.0 * self.n_above / self.pixels.n if self.pixels.n else 0.0


@dataclass(slots=True)
class CoverValues:
    """Per-band reflectance of plants and of everything else, split by NDVI."""

    plants: dict[str, Running] = field(
        default_factory=lambda: {b: Running() for b in BAND_ORDER}
    )
    other: dict[str, Running] = field(
        default_factory=lambda: {b: Running() for b in BAND_ORDER}
    )
    n_captures: int = 0

    @property
    def plant_pct(self) -> float:
        n = self.plants["NIR"].n
        total = n + self.other["NIR"].n
        return 100.0 * n / total if total else math.nan


@dataclass(slots=True)
class FlightPhotos:
    photos: list[Photo] = field(default_factory=list)  # in time order
    values: dict[str, BandValues] = field(default_factory=dict)
    cover: CoverValues = field(default_factory=CoverValues)
    unreadable: list[str] = field(default_factory=list)

    def of_band(self, band: str) -> list[Photo]:
        return [p for p in self.photos if p.band == band]


def find_calibrated(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in {".tif", ".tiff"} and p.stem.endswith("_REFL")
    )


def read_flight(
    calibrated_dir: Path,
    *,
    only: Collection[str] | None = None,
    sample_every: int = 5,
) -> FlightPhotos:
    """Read every calibrated photo in a folder (Float32 or UInt16).

    ``only`` limits this to the named files, so that files left over from an
    earlier run stay out of the report. Pixel distributions use every
    ``sample_every``-th capture; block means are kept for all of them.
    """
    paths = [
        p for p in find_calibrated(calibrated_dir) if only is None or p.name in only
    ]
    metadata, problems = read_metadata_batch_lenient(paths)
    for path, reason in problems:
        log.warning("Not in the report: %s (%s)", path.name, reason)
    flight = FlightPhotos(unreadable=[p.name for p, _ in problems])
    metadata = [m for m in metadata if m.band_name in BAND_ORDER]
    if not metadata:
        return flight

    lat0 = float(np.mean([m.gps_lat for m in metadata]))
    lon0 = float(np.mean([m.gps_lon for m in metadata]))
    captures: dict[str, list[M3MImageMetadata]] = defaultdict(list)
    for m in sorted(metadata, key=lambda m: m.utc_at_exposure):
        captures[m.capture_uuid].append(m)

    def read(job: tuple[int, list[M3MImageMetadata]]) -> FlightPhotos:
        index, group = job
        return _read_capture(group, lat0, lon0, index % max(1, sample_every) == 0)

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for part in pool.map(read, enumerate(captures.values())):
            _merge(flight, part)
    flight.photos.sort(key=lambda p: p.time)
    return flight


def _read_capture(
    group: Sequence[M3MImageMetadata], lat0: float, lon0: float, sampled: bool
) -> FlightPhotos:
    part = FlightPhotos()
    images: dict[str, np.ndarray] = {}
    for md in group:
        try:
            image = read_reflectance(md.file_path)
            photo = _summarise(md, image, lat0, lon0)
        except (rasterio.errors.RasterioError, OSError, ValueError) as exc:
            log.warning("Not in the report: %s (%s)", md.file_path.name, exc)
            part.unreadable.append(md.file_path.name)
            continue
        part.photos.append(photo)
        if sampled:
            images[md.band_name] = image
            part.values[md.band_name] = _band_values(image, photo.dtype)
    if "NIR" in images and "Red" in images:
        part.cover = _cover_values(images)
    return part


def _summarise(
    md: M3MImageMetadata, image: np.ndarray, lat0: float, lon0: float
) -> Photo:
    with rasterio.open(md.file_path) as src:
        dtype = str(src.dtypes[0])
        xmp = (src.tags(ns="xml:XMP") or {}).get("xml:XMP", "")
    rho = _own_tag(xmp, "Rho")
    valid = image[image != NODATA]
    if valid.size == 0:
        raise ValueError("no valid pixels")
    return Photo(
        name=md.file_path.name,
        band=md.band_name,
        time=md.utc_at_exposure,
        east=(md.gps_lon - lon0) * _METRES_PER_DEGREE * math.cos(math.radians(lat0)),
        north=(md.gps_lat - lat0) * _METRES_PER_DEGREE,
        height=md.relative_altitude_m,
        # Looking straight down, yaw and roll turn about the same axis, and DJI
        # writes one direction either as (yaw, 0) or as (yaw - 180, roll 180).
        yaw=(md.gimbal_yaw + md.gimbal_roll) % 360.0,
        pitch=md.gimbal_pitch,
        focal_px=md.calibrated_focal_length_px,
        size_px=(image.shape[0], image.shape[1]),
        irradiance=md.irradiance,
        attitude_suspect=is_attitude_suspect(md),
        mode=_own_tag(xmp, "Mode"),
        rho=float(rho) if rho else None,
        dtype=dtype,
        median=float(np.median(valid)),
        blocks=_block_means(image),
    )


def _own_tag(xmp: str, name: str) -> str | None:
    """A value that write_calibrated_image put into the file's XMP."""
    found = re.search(rf"<m3m_radcal:{name}>([^<]*)<", xmp)
    return found.group(1).strip() if found else None


def _block_means(image: np.ndarray) -> np.ndarray:
    rows, cols = _GRID
    bh, bw = image.shape[0] // rows, image.shape[1] // cols
    if not bh or not bw:
        raise ValueError(f"image too small: {image.shape}")
    # Centred, so that any trimmed edge is the same on both sides.
    top = (image.shape[0] - bh * rows) // 2
    left = (image.shape[1] - bw * cols) // 2
    cut = image[top : top + bh * rows, left : left + bw * cols]
    blocks = cut.reshape(rows, bh, cols, bw)
    valid = blocks != NODATA
    n = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0.0).sum(axis=(1, 3), dtype=np.float64)
    return np.asarray(np.where(n > 0, total / np.maximum(n, 1), np.nan))


def _band_values(image: np.ndarray, dtype: str) -> BandValues:
    values = BandValues(n_photos=1)
    pixels = image[image != NODATA]
    values.pixels.add(pixels)
    values.n_below = int(np.count_nonzero(pixels < 0.0))
    # UInt16 files are clipped, so anything that was above 1 sits exactly at 1.
    over = pixels >= 1.0 if dtype == "uint16" else pixels > 1.0
    values.n_above = int(np.count_nonzero(over))
    values.counts = np.histogram(np.clip(pixels, *_HIST_RANGE), bins=values.edges)[0]
    return values


def _cover_values(images: dict[str, np.ndarray]) -> CoverValues:
    # Every other pixel is plenty for a mean.
    small = {band: image[::2, ::2] for band, image in images.items()}
    nir, red = small["NIR"], small["Red"]
    cover = CoverValues(n_captures=1)
    if nir.shape != red.shape:
        return CoverValues()
    valid = (nir > 0) & (red > 0)
    ndvi = np.where(valid, (nir - red) / np.where(valid, nir + red, 1.0), -1.0)
    for band, image in small.items():
        if image.shape != nir.shape:
            continue
        ok = valid & (image != NODATA)
        cover.plants[band].add(image[ok & (ndvi > NDVI_THRESHOLD)])
        cover.other[band].add(image[ok & (ndvi <= NDVI_THRESHOLD)])
    return cover


def _merge(into: FlightPhotos, part: FlightPhotos) -> None:
    into.photos += part.photos
    into.unreadable += part.unreadable
    for band, new in part.values.items():
        have = into.values.setdefault(band, BandValues())
        have.counts = have.counts + new.counts
        have.n_photos += new.n_photos
        have.n_below += new.n_below
        have.n_above += new.n_above
        _add(have.pixels, new.pixels)
    into.cover.n_captures += part.cover.n_captures
    for band in BAND_ORDER:
        _add(into.cover.plants[band], part.cover.plants[band])
        _add(into.cover.other[band], part.cover.other[band])


def _add(into: Running, new: Running) -> None:
    into.n += new.n
    into.total += new.total
    into.squares += new.squares
