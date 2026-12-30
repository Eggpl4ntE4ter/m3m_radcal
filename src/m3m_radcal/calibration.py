from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.exposure import normalize_to_radiance
from m3m_radcal.interpolation import interpolate_rho
from m3m_radcal.io_geotiff import NODATA, read_raw_image, write_calibrated_image
from m3m_radcal.irradiance import is_attitude_suspect, normalize_by_irradiance
from m3m_radcal.metadata import M3MImageMetadata, read_metadata
from m3m_radcal.panel import (
    PanelCapture,
    PanelCertificate,
    _mad_filter,
    _polygon_mask,
    compute_rho,
)
from m3m_radcal.vignette import apply_vignette_center, apply_vignetting

logger = logging.getLogger(__name__)


class CalibrationMode(StrEnum):
    PANEL_ONLY = "panel-only"
    DLS_ONLY = "dls-only"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Per-image calibration diagnostics for QA aggregation."""

    input_path: Path
    output_path: Path
    band: str
    capture_time: datetime
    mode: CalibrationMode
    rho_used: float
    mean_reflectance: float
    std_reflectance: float
    attitude_suspect: bool
    success: bool


def calibrate_image(
    raw_image_path: Path,
    output_path: Path | None,
    mode: CalibrationMode,
    panel_certificate: PanelCertificate | None = None,
    panel_pre: PanelCapture | None = None,
    panel_post: PanelCapture | None = None,
    *,
    metadata: M3MImageMetadata | None = None,
    rho_endpoints: tuple[float, float] | None = None,
    uint16_path: Path | None = None,
) -> CalibrationResult:
    """Apply full calibration to one M3M image and write output GeoTIFF.

    Modes:
      panel-only  Steps 1-4 (no DLS2), rho from panels re-derived without DLS2.
                  Requires panel_certificate, panel_pre, panel_post.
      dls-only    Steps 1-5, rho=1.0. Output is relative reflectance, NOT absolute.
      hybrid      Steps 1-5, rho interpolated from pre/post panel captures.
                  Requires panel_certificate, panel_pre, panel_post.

    Batch callers can pass metadata (already read) and rho_endpoints
    (from rho_endpoints(), computed once per band) to avoid repeating that work
    for every image, and uint16_path to write a UInt16 version for
    WebODM. output_path=None then skips the Float32 one.
    """
    written = output_path or uint16_path
    if written is None:
        raise CalibrationError("No output file was given.")
    _validate_args(mode, panel_certificate, panel_pre, panel_post)

    metadata = metadata or apply_vignette_center(read_metadata(raw_image_path))
    raw = read_raw_image(raw_image_path)
    suspect = is_attitude_suspect(metadata)

    if suspect:
        logger.warning(
            "%s: DLS2 attitude suspect (roll=%.1f deg  pitch=%.1f deg)",
            raw_image_path.name,
            metadata.sun_sensor_roll,
            metadata.sun_sensor_pitch,
        )

    # Steps 1-3: black level, exposure/gain, vignetting (always applied)
    radiance = normalize_to_radiance(raw, metadata)
    image = apply_vignetting(radiance, metadata)

    if mode is CalibrationMode.PANEL_ONLY:
        # Step 4 only: pCam — skip DLS2 irradiance (Step 5)
        image = image * np.float32(metadata.sensor_gain_adjustment)
        # mypy: _validate_args guarantees these are not None for PANEL_ONLY
        assert panel_pre is not None
        assert panel_post is not None
        assert panel_certificate is not None
        _check_band(metadata.band_name, panel_pre, panel_post)
        rho = _rho_panel_only(
            panel_pre, panel_post, panel_certificate, metadata.utc_at_exposure,
            rho_endpoints,
        )

    elif mode is CalibrationMode.DLS_ONLY:
        # Steps 4+5: pCam + DLS2 irradiance, no panel correction
        image = normalize_by_irradiance(image, metadata)
        rho = 1.0
        logger.warning(
            "%s: dls-only output is relative reflectance, NOT absolute.",
            raw_image_path.name,
        )

    else:  # HYBRID
        # Steps 4+5: pCam + DLS2 irradiance, panel-anchored absolute scale
        image = normalize_by_irradiance(image, metadata)
        assert panel_pre is not None
        assert panel_post is not None
        assert panel_certificate is not None
        _check_band(metadata.band_name, panel_pre, panel_post)
        rho = _rho_hybrid(
            panel_pre, panel_post, panel_certificate, metadata.utc_at_exposure,
            rho_endpoints,
        )

    reflectance = image * np.float32(rho)

    cal_info: dict[str, Any] = {
        "Mode": mode.value,
        "Rho": f"{rho:.6f}",
        "AttitudeSuspect": str(suspect).lower(),
        "VignettingCenterUsed": (
            f"{metadata.vignetting_center_x:.3f},{metadata.vignetting_center_y:.3f}"
        ),
    }
    write_calibrated_image(output_path, reflectance, metadata, cal_info, uint16_path)

    valid = reflectance[reflectance != NODATA]
    mean_r = float(np.mean(valid)) if valid.size > 0 else 0.0
    std_r = float(np.std(valid)) if valid.size > 0 else 0.0

    logger.info(
        "%s -> %s | mode=%s rho=%.4f mean_refl=%.4f",
        raw_image_path.name,
        written.name,
        mode.value,
        rho,
        mean_r,
    )

    return CalibrationResult(
        input_path=raw_image_path,
        output_path=written,
        band=metadata.band_name,
        capture_time=metadata.utc_at_exposure,
        mode=mode,
        rho_used=rho,
        mean_reflectance=mean_r,
        std_reflectance=std_r,
        attitude_suspect=suspect,
        success=True,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _validate_args(
    mode: CalibrationMode,
    panel_certificate: PanelCertificate | None,
    panel_pre: PanelCapture | None,
    panel_post: PanelCapture | None,
) -> None:
    if mode not in (CalibrationMode.PANEL_ONLY, CalibrationMode.HYBRID):
        return
    if panel_certificate is None:
        raise CalibrationError(
            f"panel_certificate is required for {mode.value} mode"
        )
    if panel_pre is None:
        raise CalibrationError(f"panel_pre is required for {mode.value} mode")
    if panel_post is None:
        raise CalibrationError(f"panel_post is required for {mode.value} mode")


def _check_band(
    image_band: str,
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
) -> None:
    if panel_pre.band != panel_post.band:
        raise CalibrationError(
            f"panel_pre.band ({panel_pre.band!r}) != "
            f"panel_post.band ({panel_post.band!r})"
        )
    if panel_pre.band != image_band:
        raise CalibrationError(
            f"Panel band ({panel_pre.band!r}) != image band ({image_band!r}). "
            "Pass the correct band-matched panel captures."
        )


def rho_endpoints(
    mode: CalibrationMode,
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
    panel_certificate: PanelCertificate,
    metadata: dict[Path, M3MImageMetadata] | None = None,
) -> tuple[float, float]:
    """Return (rho_pre, rho_post) for one band.

    Panel-only mode re-derives the panel means without DLS2 so that panel and
    flight images skip it consistently.  metadata, keyed by panel image path,
    saves re-reading the panel files' tags.
    """
    if mode is not CalibrationMode.PANEL_ONLY:
        return (
            compute_rho(panel_pre, panel_certificate),
            compute_rho(panel_post, panel_certificate),
        )
    band = panel_pre.band
    if band not in panel_certificate.reflectance:
        raise CalibrationError(f"Band {band!r} not in panel certificate")
    r_panel = panel_certificate.reflectance[band]
    known = metadata or {}
    return (
        r_panel / _exposure_only_mean(panel_pre, known.get(panel_pre.image_path)),
        r_panel / _exposure_only_mean(panel_post, known.get(panel_post.image_path)),
    )


def _rho_hybrid(
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
    panel_certificate: PanelCertificate,
    t_image: datetime,
    endpoints: tuple[float, float] | None = None,
) -> float:
    """Interpolate rho between pre/post panel captures (hybrid mode)."""
    pre, post = endpoints or rho_endpoints(
        CalibrationMode.HYBRID, panel_pre, panel_post, panel_certificate
    )
    return interpolate_rho(
        pre, panel_pre.capture_time, post, panel_post.capture_time, t_image
    )


def _rho_panel_only(
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
    panel_certificate: PanelCertificate,
    t_image: datetime,
    endpoints: tuple[float, float] | None = None,
) -> float:
    """Interpolate rho for panel-only mode (Steps 1-4, no DLS2)."""
    pre, post = endpoints or rho_endpoints(
        CalibrationMode.PANEL_ONLY, panel_pre, panel_post, panel_certificate
    )
    return interpolate_rho(
        pre, panel_pre.capture_time, post, panel_post.capture_time, t_image
    )


def _exposure_only_mean(
    panel_capture: PanelCapture, metadata: M3MImageMetadata | None = None
) -> float:
    """Re-derive panel mean using Steps 1-4 only (no DLS2 irradiance).

    Used by panel-only mode to keep panel and flight processing consistent.
    """
    md = metadata or apply_vignette_center(
        read_metadata(panel_capture.image_path)
    )
    raw = read_raw_image(panel_capture.image_path)
    radiance = normalize_to_radiance(raw, md)
    devigged = apply_vignetting(radiance, md)
    # Step 4: pCam only — intentionally skip divide-by-Irradiance
    image = devigged * np.float32(md.sensor_gain_adjustment)

    mask = _polygon_mask(image.shape, panel_capture.roi_polygon)
    roi_pixels = image[mask]

    if roi_pixels.size == 0:
        raise CalibrationError(
            f"Panel ROI contains no pixels in {panel_capture.image_path.name}"
        )
    keep = _mad_filter(roi_pixels)
    clean = roi_pixels[keep]

    if clean.size == 0:
        raise CalibrationError(
            f"All panel ROI pixels rejected in {panel_capture.image_path.name}"
        )
    return float(np.mean(clean))
