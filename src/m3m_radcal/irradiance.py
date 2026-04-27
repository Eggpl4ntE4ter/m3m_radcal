from __future__ import annotations

import numpy as np

from m3m_radcal.metadata import M3MImageMetadata


def normalize_by_irradiance(
    radiance_image: np.ndarray,
    metadata: M3MImageMetadata,
) -> np.ndarray:
    """Apply SensorGainAdjustment (pCam) and divide by DLS2 irradiance.

    Implements DJI Eq. 4 (last two steps):
      I_camera    = I_radiance × SensorGainAdjustment   (pCam per-band factor)
      I_rel_refl  = I_camera   / Irradiance             (DLS2 normalisation)

    Returns a float32 array of relative reflectance — proportional to true
    surface reflectance but still missing the absolute scaling factor ρ,
    which is supplied by panel.py.
    """
    # DJI Eq. 4: I_camera = I_radiance × pCam
    p_cam = np.float32(metadata.sensor_gain_adjustment)
    # DJI Eq. 4: I_rel_refl = I_camera / Irradiance
    irradiance = np.float32(metadata.irradiance)
    return radiance_image.astype(np.float32) * p_cam / irradiance


def is_attitude_suspect(
    metadata: M3MImageMetadata,
    roll_threshold_deg: float = 15.0,
    pitch_threshold_deg: float = 20.0,
) -> bool:
    """Return True if aircraft attitude makes the DLS2 irradiance unreliable.

    The DLS2 has a cosine response; tilting the sensor away from the sky
    attenuates the reading.  Images flagged here are still processed —
    the caller (calibration.py) decides what to do based on the chosen mode.

    DLS2 reports attitude relative to level flight (0° = level).
    Roll baseline is near zero during straight cruise, so 15° is a tight
    limit.  Pitch is typically 10-20° nose-down during forward cruise, so
    the pitch threshold is looser at 20°.
    """
    return (
        abs(metadata.sun_sensor_roll) > roll_threshold_deg
        or abs(metadata.sun_sensor_pitch) > pitch_threshold_deg
    )
