"""Whole-flight processing shared by the CLI and the GUI.

Reads all metadata in one exiftool call, checks the flight before any long run,
then calibrates images in parallel threads (NumPy and GDAL release the GIL).
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path

import numpy as np

from m3m_radcal.calibration import (
    CalibrationMode,
    CalibrationResult,
    calibrate_image,
    rho_endpoints,
)
from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.io_geotiff import read_raw_image
from m3m_radcal.irradiance import is_attitude_suspect
from m3m_radcal.metadata import M3MImageMetadata, read_metadata_batch_lenient
from m3m_radcal.panel import (
    PanelCapture,
    PanelCertificate,
    _polygon_mask,
    _sidecar_path,
    compute_rho,
    extract_panel_roi,
)

logger = logging.getLogger(__name__)

BANDS: tuple[str, ...] = ("Green", "Red", "RedEdge", "NIR")
DEFAULT_WORKERS: int = min(8, max(1, os.cpu_count() or 1))

# Float32 LZW + UInt16 LZW output, rounded up, for the disk-space check.
_BYTES_PER_IMAGE = 22_000_000
_BYTES_PER_UINT16 = 13_000_000
# 12-bit full scale in a 16-bit container; at or above this a pixel is clipped.
_SATURATED_DN = 65_520
_DRIFT_WARN_PCT = 5.0
_DRIFT_BAD_PCT = 10.0
_PANEL_CV_WARN = 0.10


class VignetteCenter(StrEnum):
    """Which of the two centres stored in every M3M file to use for Eq. 7-8."""

    OPTICAL = "optical"  # drone-dji:CalibratedOpticalCenter — DJI guide wording
    CAMERA = "camera"  # Camera:VignettingCenter — what ODM uses


class Level(StrEnum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True, slots=True)
class Check:
    level: Level
    text: str


@dataclass(slots=True)
class PanelSet:
    """Panel captures of one session, plus panel photos that still need a ROI."""

    captures: dict[str, PanelCapture] = field(default_factory=dict)
    metadata: dict[Path, M3MImageMetadata] = field(default_factory=dict)
    missing_roi: list[Path] = field(default_factory=list)
    problems: list[tuple[Path, str]] = field(default_factory=list)


@dataclass(slots=True)
class Flight:
    """Everything needed to check and calibrate one flight."""

    images: list[M3MImageMetadata]
    problems: list[tuple[Path, str]]
    mode: CalibrationMode
    certificate: PanelCertificate | None = None
    pre: PanelSet = field(default_factory=PanelSet)
    post: PanelSet = field(default_factory=PanelSet)

    @property
    def needs_panel(self) -> bool:
        return self.mode is not CalibrationMode.DLS_ONLY


@dataclass(frozen=True, slots=True)
class Outcome:
    """One finished image: a result, or the reason it failed."""

    path: Path
    result: CalibrationResult | None
    error: str = ""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def find_tiffs(directory: Path) -> list[Path]:
    """Raw TIFFs in a directory, any extension case, skipping our own output."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in {".tif", ".tiff"} and not p.stem.endswith("_REFL")
    )


def output_path(output_dir: Path, raw_path: Path) -> Path:
    return output_dir / (raw_path.stem + "_REFL" + raw_path.suffix)


def apply_vignette_center(
    metadata: M3MImageMetadata, center: VignetteCenter
) -> M3MImageMetadata:
    """Return metadata using the chosen vignetting centre."""
    if center is VignetteCenter.OPTICAL:
        return metadata
    if metadata.camera_vignetting_center is None:
        raise CalibrationError(
            f"{metadata.file_path.name} has no Camera:VignettingCenter tag; "
            "use the 'optical' vignetting centre."
        )
    x, y = metadata.camera_vignetting_center
    return replace(metadata, vignetting_center_x=x, vignetting_center_y=y)


def load_panels(
    directory: Path, center: VignetteCenter = VignetteCenter.OPTICAL
) -> PanelSet:
    """Load every outlined panel photo in a folder (one per band is used)."""
    good, problems = read_metadata_batch_lenient(find_tiffs(directory))
    panels = PanelSet(problems=problems)
    for md in good:
        if not _sidecar_path(md.file_path).exists():
            panels.missing_roi.append(md.file_path)
            continue
        md = apply_vignette_center(md, center)
        capture = extract_panel_roi(md.file_path, metadata=md)
        panels.captures[capture.band] = capture
        panels.metadata[md.file_path] = md
    return panels


def load_flight(
    input_dir: Path,
    mode: CalibrationMode,
    certificate: PanelCertificate | None = None,
    panel_pre: Path | None = None,
    panel_post: Path | None = None,
    bands: set[str] | None = None,
    center: VignetteCenter = VignetteCenter.OPTICAL,
) -> Flight:
    """Read a flight folder and its panel folders."""
    images, problems = read_metadata_batch_lenient(find_tiffs(input_dir))
    wanted = bands or set(BANDS)
    flight = Flight(
        images=[
            apply_vignette_center(m, center) for m in images if m.band_name in wanted
        ],
        problems=problems,
        mode=mode,
        certificate=certificate,
    )
    if flight.needs_panel:
        if panel_pre is not None:
            flight.pre = load_panels(panel_pre, center)
        if panel_post is not None:
            flight.post = load_panels(panel_post, center)
    return flight


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------


def check_flight(
    flight: Flight, output_dir: Path | None = None, *, uint16: bool = False
) -> list[Check]:
    """Return everything worth knowing before a long run, worst problems as FAIL."""
    if not flight.images:
        return [
            Check(
                Level.FAIL, "No readable Mavic 3M photos found in the flight folder."
            ),
            *_problem_checks(flight.problems),
        ]
    checks = [
        *_image_checks(flight.images),
        *_problem_checks(flight.problems),
        *_sun_sensor_checks(flight),
    ]
    if flight.needs_panel:
        checks += _certificate_checks(flight.certificate)
        checks += _panel_checks(flight)
    if output_dir is not None:
        checks += _output_checks(flight.images, output_dir, uint16)
    return checks


def _problem_checks(problems: list[tuple[Path, str]]) -> list[Check]:
    if not problems:
        return []
    names = ", ".join(p.name for p, _ in problems[:3])
    more = f" and {len(problems) - 3} more" if len(problems) > 3 else ""
    return [
        Check(
            Level.WARN,
            f"{len(problems)} file(s) could not be read and will be skipped: "
            f"{names}{more} ({problems[0][1]})",
        )
    ]


def _image_checks(images: Sequence[M3MImageMetadata]) -> list[Check]:
    counts = Counter(m.band_name for m in images)
    summary = ", ".join(f"{b} {counts[b]}" for b in BANDS if counts[b])
    checks = [Check(Level.OK, f"{len(images)} flight photos ({summary}).")]
    present = set(counts)
    by_capture: dict[str, set[str]] = defaultdict(set)
    for m in images:
        by_capture[m.capture_uuid].add(m.band_name)
    partial = sum(1 for got in by_capture.values() if got != present)
    if partial:
        checks.append(
            Check(Level.WARN, f"{partial} capture(s) are missing one or more bands.")
        )
    return checks


def _sun_sensor_checks(flight: Flight) -> list[Check]:
    if flight.mode is CalibrationMode.PANEL_ONLY:
        return []
    checks: list[Check] = []
    panel_md = [*flight.pre.metadata.values(), *flight.post.metadata.values()]
    everything = [*flight.images, *panel_md]
    invalid = sum(1 for m in everything if m.ls_status == 0 or m.irradiance <= 0)
    if invalid:
        checks.append(
            Check(
                Level.FAIL,
                f"The sun sensor was not valid for {invalid} photo(s). DJI reports "
                "this when a USB dongle is plugged in. Use Panel-only mode for "
                "this flight.",
            )
        )
    suspect = sum(1 for m in flight.images if is_attitude_suspect(m))
    if suspect:
        pct = 100 * suspect / len(flight.images)
        checks.append(
            Check(
                Level.WARN,
                f"{suspect} photo(s) ({pct:.0f}%) were taken with the drone tilted "
                "enough to affect the sun sensor.",
            )
        )
    if not checks:
        checks.append(Check(Level.OK, "Sun sensor readings look valid."))
    return checks


def _certificate_checks(cert: PanelCertificate | None) -> list[Check]:
    if cert is None:
        return [Check(Level.FAIL, "No panel certificate values were given.")]
    checks: list[Check] = []
    if "REPLACE" in cert.panel_serial.upper():
        checks.append(
            Check(
                Level.FAIL,
                "The panel file still holds the template's example values. "
                "Enter the values from your panel's certificate.",
            )
        )
    bad = [b for b, v in cert.reflectance.items() if not 0.0 < v <= 1.0]
    if bad:
        checks.append(
            Check(
                Level.FAIL,
                f"Panel reflectance must be between 0 and 1 (check {', '.join(bad)}).",
            )
        )
    try:
        issued = date.fromisoformat(cert.calibration_date)
    except ValueError:
        checks.append(
            Check(Level.WARN, "The panel's calibration date is not readable.")
        )
    else:
        age_years = (datetime.now(tz=UTC).date() - issued).days / 365.25
        if age_years > 2:
            checks.append(
                Check(
                    Level.WARN,
                    f"The panel certificate is {age_years:.1f} years old; "
                    "recalibration is due every 2 years.",
                )
            )
    return checks


def _panel_checks(flight: Flight) -> list[Check]:
    checks: list[Check] = []
    needed = {m.band_name for m in flight.images}
    for label, panels in (("before", flight.pre), ("after", flight.post)):
        missing = sorted(needed - set(panels.captures))
        if missing:
            todo = len(panels.missing_roi)
            hint = f" ({todo} photo(s) still need an outline)" if todo else ""
            checks.append(
                Check(
                    Level.FAIL,
                    f"Panel photos from {label} the flight are missing for "
                    f"{', '.join(missing)}{hint}.",
                )
            )
        checks += _panel_quality_checks(label, panels)
    if any(c.level is Level.FAIL for c in checks) or flight.certificate is None:
        return checks

    starts = [flight.pre.captures[b].capture_time for b in needed]
    ends = [flight.post.captures[b].capture_time for b in needed]
    if max(starts) >= min(ends):
        return [
            *checks,
            Check(
                Level.FAIL,
                "The 'after' panel photos were taken before the 'before' ones. "
                "The two panel folders are probably swapped.",
            ),
        ]
    outside = sum(
        1
        for m in flight.images
        if not (
            flight.pre.captures[m.band_name].capture_time
            <= m.utc_at_exposure
            <= flight.post.captures[m.band_name].capture_time
        )
    )
    if outside:
        checks.append(
            Check(
                Level.WARN,
                f"{outside} flight photo(s) fall outside the time between the two "
                "panel sessions. They will use the nearest panel value. "
                "Check that the panel photos belong to this flight.",
            )
        )
    return [*checks, _drift_check(flight, needed)]


def _panel_quality_checks(label: str, panels: PanelSet) -> list[Check]:
    checks: list[Check] = []
    for band, cap in sorted(panels.captures.items()):
        raw = read_raw_image(cap.image_path)
        roi = raw[_polygon_mask(raw.shape, cap.roi_polygon)]
        clipped = float(np.mean(roi >= _SATURATED_DN))
        if clipped > 0.001:
            checks.append(
                Check(
                    Level.FAIL,
                    f"The {band} panel photo from {label} the flight is overexposed "
                    f"({clipped:.0%} of the outline).",
                )
            )
        # Measured before outlier rejection, which would hide background pixels.
        signal = roi.astype(np.float64) - panels.metadata[cap.image_path].black_level
        cv = float(signal.std() / max(signal.mean(), 1.0))
        if cv > _PANEL_CV_WARN:
            checks.append(
                Check(
                    Level.WARN,
                    f"The {band} panel outline from {label} the flight is uneven "
                    f"({cv:.0%} variation). It may include background or shadow.",
                )
            )
    return checks


def _drift_check(flight: Flight, needed: set[str]) -> Check:
    assert flight.certificate is not None
    drift: dict[str, float] = {}
    for band in sorted(needed):
        try:
            pre = compute_rho(flight.pre.captures[band], flight.certificate)
            post = compute_rho(flight.post.captures[band], flight.certificate)
        except CalibrationError as exc:
            return Check(Level.FAIL, str(exc))
        drift[band] = abs(post - pre) / pre * 100
    worst = max(drift, key=lambda b: drift[b])
    text = (
        f"Before/after panel readings differ by at most {drift[worst]:.1f}% ({worst})."
    )
    if drift[worst] > _DRIFT_BAD_PCT:
        return Check(Level.WARN, text + " That is large: check light and outlines.")
    if drift[worst] > _DRIFT_WARN_PCT:
        return Check(Level.WARN, text + " Light changed somewhat during the flight.")
    return Check(Level.OK, text)


def _output_checks(
    images: Sequence[M3MImageMetadata], output_dir: Path, uint16: bool
) -> list[Check]:
    if output_dir.resolve() == images[0].file_path.parent.resolve():
        return [
            Check(Level.FAIL, "Choose an output folder other than the flight folder.")
        ]
    existing = next((p for p in [output_dir, *output_dir.parents] if p.exists()), None)
    if existing is None:
        return [Check(Level.FAIL, f"The output location does not exist: {output_dir}")]
    need = len(images) * (_BYTES_PER_IMAGE + (_BYTES_PER_UINT16 if uint16 else 0))
    free = shutil.disk_usage(existing).free
    if need > free:
        return [
            Check(
                Level.FAIL,
                f"Not enough disk space: about {need / 1e9:.1f} GB needed, "
                f"{free / 1e9:.1f} GB free.",
            )
        ]
    return [Check(Level.OK, f"About {need / 1e9:.1f} GB will be written.")]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def calibrate_flight(
    flight: Flight,
    output_dir: Path,
    *,
    uint16_dir: Path | None = None,
    workers: int = DEFAULT_WORKERS,
    cancel: threading.Event | None = None,
    calibrate: Callable[..., CalibrationResult] = calibrate_image,
) -> Iterator[Outcome]:
    """Calibrate every image, yielding each outcome as it finishes.

    One failed image never stops the rest.  Setting ``cancel`` finishes the
    images in progress and starts no new ones.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoints: dict[str, tuple[float, float]] = {}
    if flight.needs_panel:
        if flight.certificate is None:
            raise CalibrationError("panel_certificate is required")
        known = {**flight.pre.metadata, **flight.post.metadata}
        for band in {m.band_name for m in flight.images}:
            pre, post = flight.pre.captures.get(band), flight.post.captures.get(band)
            if pre is not None and post is not None:
                endpoints[band] = rho_endpoints(
                    flight.mode, pre, post, flight.certificate, known
                )

    def one(md: M3MImageMetadata) -> Outcome:
        try:
            result = calibrate(
                raw_image_path=md.file_path,
                output_path=output_path(output_dir, md.file_path),
                mode=flight.mode,
                panel_certificate=flight.certificate,
                panel_pre=flight.pre.captures.get(md.band_name),
                panel_post=flight.post.captures.get(md.band_name),
                metadata=md,
                rho_endpoints=endpoints.get(md.band_name),
                uint16_path=(
                    output_path(uint16_dir, md.file_path) if uint16_dir else None
                ),
            )
        except Exception as exc:
            logger.debug("Failed %s", md.file_path, exc_info=True)
            return Outcome(md.file_path, None, str(exc))
        return Outcome(md.file_path, result)

    queue = iter(flight.images)
    pending: set[Future[Outcome]] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while True:
            # Keep the backlog short so a cancel takes effect quickly.
            while len(pending) < workers + 2 and not (cancel and cancel.is_set()):
                md = next(queue, None)
                if md is None:
                    break
                pending.add(pool.submit(one, md))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                yield fut.result()
