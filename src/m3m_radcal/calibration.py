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
from m3m_radcal.metadata import read_metadata
from m3m_radcal.panel import (
    PanelCapture,
    PanelCertificate,
    _mad_filter,
    _polygon_mask,
    compute_rho,
)
from m3m_radcal.vignette import apply_vignetting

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
    output_path: Path,
    mode: CalibrationMode,
    panel_certificate: PanelCertificate | None = None,
    panel_pre: PanelCapture | None = None,
    panel_post: PanelCapture | None = None,
) -> CalibrationResult:
    """Apply full calibration to one M3M image and write output GeoTIFF.

    Modes:
      panel-only  Steps 1-4 (no DLS2), rho from panels re-derived without DLS2.
                  Requires panel_certificate, panel_pre, panel_post.
      dls-only    Steps 1-5, rho=1.0. Output is relative reflectance, NOT absolute.
      hybrid      Steps 1-5, rho interpolated from pre/post panel captures.
                  Requires panel_certificate, panel_pre, panel_post.
    """
    _validate_args(mode, panel_certificate, panel_pre, panel_post)

    metadata = read_metadata(raw_image_path)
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
            panel_pre, panel_post, panel_certificate, metadata.utc_at_exposure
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
            panel_pre, panel_post, panel_certificate, metadata.utc_at_exposure
        )

    reflectance = image * np.float32(rho)

    cal_info: dict[str, Any] = {
        "Mode": mode.value,
        "Rho": f"{rho:.6f}",
        "AttitudeSuspect": str(suspect).lower(),
    }
    write_calibrated_image(output_path, reflectance, metadata, cal_info)

    valid = reflectance[reflectance != NODATA]
    mean_r = float(np.mean(valid)) if valid.size > 0 else 0.0
    std_r = float(np.std(valid)) if valid.size > 0 else 0.0

    logger.info(
        "%s -> %s | mode=%s rho=%.4f mean_refl=%.4f",
        raw_image_path.name,
        output_path.name,
        mode.value,
        rho,
        mean_r,
    )

    return CalibrationResult(
        input_path=raw_image_path,
        output_path=output_path,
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


def _rho_hybrid(
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
    panel_certificate: PanelCertificate,
    t_image: datetime,
) -> float:
    """Interpolate rho between pre/post panel captures (hybrid mode)."""
    rho_pre = compute_rho(panel_pre, panel_certificate)
    rho_post = compute_rho(panel_post, panel_certificate)
    return interpolate_rho(
        rho_pre,
        panel_pre.capture_time,
        rho_post,
        panel_post.capture_time,
        t_image,
    )


def _rho_panel_only(
    panel_pre: PanelCapture,
    panel_post: PanelCapture,
    panel_certificate: PanelCertificate,
    t_image: datetime,
) -> float:
    """Compute rho for panel-only mode.

    Re-derives exposure-only mean (Steps 1-4, no DLS2) from each panel image,
    so both panel and flight images skip DLS2 consistently.
    """
    band = panel_pre.band
    if band not in panel_certificate.reflectance:
        raise CalibrationError(
            f"Band {band!r} not in panel certificate"
        )
    r_panel = panel_certificate.reflectance[band]

    mean_pre = _exposure_only_mean(panel_pre)
    mean_post = _exposure_only_mean(panel_post)

    rho_pre = r_panel / mean_pre
    rho_post = r_panel / mean_post
    return interpolate_rho(
        rho_pre,
        panel_pre.capture_time,
        rho_post,
        panel_post.capture_time,
        t_image,
    )


def _exposure_only_mean(panel_capture: PanelCapture) -> float:
    """Re-derive panel mean using Steps 1-4 only (no DLS2 irradiance).

    Used by panel-only mode to keep panel and flight processing consistent.
    """
    md = read_metadata(panel_capture.image_path)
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
