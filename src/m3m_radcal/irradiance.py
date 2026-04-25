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
    threshold_deg: float = 15.0,
) -> bool:
    """Return True if aircraft attitude makes the DLS2 irradiance unreliable.

    The DLS2 has a cosine response; tilting the sensor away from the sky
    attenuates the reading.  Images flagged here are still processed —
    the caller (calibration.py) decides what to do based on the chosen mode.

    Check: |sun_sensor_roll| > threshold  OR  |sun_sensor_pitch| > threshold.

    SPEC DISCREPANCY: §3.5 writes the pitch check as |Pitch - 90°| and §5.4
    writes it as |sun_sensor_pitch + 90|.  Both formulas yield values > 90°
    for all realistic attitudes (sample data: SunSensorPitch = 15.5°, giving
    |15.5 + 90| = 105.5°) and would flag every image.  The physically correct
    check is |sun_sensor_pitch| — deviation from the sensor's upward-facing
    nominal (0°).  Using that here; see SPEC §10 open question.
    """
    return (
        abs(metadata.sun_sensor_roll) > threshold_deg
        or abs(metadata.sun_sensor_pitch) > threshold_deg
    )
