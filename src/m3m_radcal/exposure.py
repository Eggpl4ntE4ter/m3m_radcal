from __future__ import annotations

import numpy as np

from m3m_radcal.metadata import M3MImageMetadata


def normalize_to_radiance(
    raw_image: np.ndarray,
    metadata: M3MImageMetadata,
) -> np.ndarray:
    """Black level subtraction, normalization, and exposure/gain correction.

    Returns a float32 array proportional to spectral radiance (DJI Eq. 9).
    Vignetting correction is NOT applied here — call vignette.apply_vignetting()
    separately.  Because both corrections are multiplicative, order does not
    affect the final result.

    Pixels whose raw DN is below BlackLevel are clamped to zero.
    """
    # Step 1: black level subtraction and normalization — DJI §3.1
    # I_normalized = max(I_raw - BlackLevel, 0) / 2^BitsPerSample
    black = np.float32(metadata.black_level)
    divisor = np.float32(2 ** metadata.bits_per_sample)
    i_norm = np.maximum(raw_image.astype(np.float32) - black, np.float32(0.0)) / divisor

    # Step 3: exposure and gain normalization — DJI Eq. 9
    # I_radiance = I_devignetted / (SensorGain × ExposureTime_s)
    exposure_s = np.float32(metadata.exposure_time_us / 1e6)
    gain = np.float32(metadata.sensor_gain)
    result: np.ndarray = i_norm / (gain * exposure_s)
    return result
