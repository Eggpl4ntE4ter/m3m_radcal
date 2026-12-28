from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from functools import lru_cache

import numpy as np

from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.metadata import M3MImageMetadata


class VignetteCenter(StrEnum):
    """Which of the two centres stored in every M3M file to use for DJI Eq. 7-8."""

    PER_BAND = "per-band"  # the better-fitting one for each band, see BAND_CENTERS
    OPTICAL = "optical"  # drone-dji:CalibratedOpticalCenter — DJI guide wording
    CAMERA = "camera"  # Camera:VignettingCenter — what ODM uses


# Each band has its own lens. On two full flights of one Mavic 3M (2025-07-04 and
# 2025-08-01) these were the stored centres nearest the best fit; see SPEC §10.
# The DJI guide names only the optical centre, so RedEdge and NIR deviate from it.
BAND_CENTERS: dict[str, VignetteCenter] = {
    "Green": VignetteCenter.OPTICAL,
    "Red": VignetteCenter.OPTICAL,
    "RedEdge": VignetteCenter.CAMERA,
    "NIR": VignetteCenter.CAMERA,
}


def apply_vignette_center(
    metadata: M3MImageMetadata, center: VignetteCenter = VignetteCenter.PER_BAND
) -> M3MImageMetadata:
    """Return freshly read metadata using the chosen vignetting centre."""
    if center is VignetteCenter.PER_BAND:
        center = BAND_CENTERS.get(metadata.band_name, VignetteCenter.OPTICAL)
    if center is VignetteCenter.OPTICAL:
        return metadata
    if metadata.camera_vignetting_center is None:
        raise CalibrationError(
            f"{metadata.file_path.name} has no Camera:VignettingCenter tag; "
            "use the 'optical' vignetting centre for every flight you compare."
        )
    x, y = metadata.camera_vignetting_center
    return replace(metadata, vignetting_center_x=x, vignetting_center_y=y)


def compute_vignetting_correction(metadata: M3MImageMetadata) -> np.ndarray:
    """Return a (height, width) float32 array of per-pixel correction factors.

    Implements DJI Eq. 7–8.  Multiply against a normalised image to de-vignette.
    The centre pixel's factor is exactly 1.0; corner factors are > 1.0.
    """
    return _correction_matrix(
        height=metadata.height,
        width=metadata.width,
        center_x=metadata.vignetting_center_x,
        center_y=metadata.vignetting_center_y,
        coefficients=metadata.vignetting_coefficients,
    )


@lru_cache(maxsize=16)
def _correction_matrix(
    height: int,
    width: int,
    center_x: float,
    center_y: float,
    coefficients: tuple[float, ...],
) -> np.ndarray:
    """Compute and cache the vignetting correction matrix.

    Cached by the full parameter set so that a 600-image flight from one camera
    model computes this exactly once.  Uses float64 internally for numerical
    stability across the r^6 term, then downcasts to float32.
    """
    k = coefficients

    # Distance of each pixel from the vignetting centre — DJI Eq. 8
    xx, yy = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    r = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)

    # Polynomial correction factor — DJI Eq. 7
    # V(r) = k[5]·r^6 + k[4]·r^5 + k[3]·r^4 + k[2]·r^3 + k[1]·r^2 + k[0]·r + 1.0
    # Evaluated via Horner's method for numerical stability:
    #   V(r) = 1 + r·(k[0] + r·(k[1] + r·(k[2] + r·(k[3] + r·(k[4] + r·k[5])))))
    v = 1.0 + r * (k[0] + r * (k[1] + r * (k[2] + r * (k[3] + r * (k[4] + r * k[5])))))

    return v.astype(np.float32)


def apply_vignetting(image: np.ndarray, metadata: M3MImageMetadata) -> np.ndarray:
    """Apply vignetting correction to a normalised image.  DJI Eq. 7.

    Equivalent to image * compute_vignetting_correction(metadata).
    Input and output are float32.
    """
    correction = compute_vignetting_correction(metadata)
    result: np.ndarray = image.astype(np.float32) * correction
    return result
