from __future__ import annotations

from functools import lru_cache

import numpy as np

from m3m_radcal.metadata import M3MImageMetadata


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

    # Pixel coordinate grids — DJI Eq. 7
    xx, yy = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    r = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)

    # Polynomial correction factor — DJI Eq. 8
    # V(r) = k[5]·r^6 + k[4]·r^5 + k[3]·r^4 + k[2]·r^3 + k[1]·r^2 + k[0]·r + 1.0
    # Evaluated via Horner's method for numerical stability:
    #   V(r) = 1 + r·(k[0] + r·(k[1] + r·(k[2] + r·(k[3] + r·(k[4] + r·k[5])))))
    v = 1.0 + r * (k[0] + r * (k[1] + r * (k[2] + r * (k[3] + r * (k[4] + r * k[5])))))

    return v.astype(np.float32)


def apply_vignetting(image: np.ndarray, metadata: M3MImageMetadata) -> np.ndarray:
    """Apply vignetting correction to a normalised image.  DJI Eq. 8.

    Equivalent to image * compute_vignetting_correction(metadata).
    Input and output are float32.
    """
    correction = compute_vignetting_correction(metadata)
    result: np.ndarray = image.astype(np.float32) * correction
    return result
