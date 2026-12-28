from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

DATA_DIR = Path(__file__).parent / "data"

# The sample NIR TIFF from a real M3M flight, used for integration tests.
# Source: DJI Mavic 3M, NIR band, nadir pointing, RTK GPS.
SAMPLE_NIR_TIFF = DATA_DIR / "INF-C NIR (nadir).TIF"


@pytest.fixture
def sample_nir_tiff() -> Path:
    if not SAMPLE_NIR_TIFF.exists():
        pytest.skip(f"Sample TIFF not found: {SAMPLE_NIR_TIFF}")
    return SAMPLE_NIR_TIFF


# A minimal metadata dict matching what exiftool -G1 actually returns for the
# sample NIR TIFF.
# Key format: all XMP namespaces collapse to "XMP:" under -G1.
# UTCAtExposure is reformatted by exiftool to "YYYY:MM:DD HH:MM:SS.ffffff".
# Some numeric fields come back as strings when they have an explicit sign
# (e.g. "+53.5...").
SAMPLE_EXIFTOOL_DICT: dict[str, Any] = {
    "SourceFile": str(SAMPLE_NIR_TIFF),
    "XMP:DroneModel": "M3M",
    "XMP:CaptureUUID": "48a7261f4f6b4c36a15f84f36cf844cc",
    "XMP:BandName": "NIR",
    "XMP:SensorIndex": 4,
    "XMP:CentralWavelength": 860,
    "XMP:WavelengthFWHM": 26,
    "XMP:UTCAtExposure": "2025:06:11 22:00:46.781925",  # exiftool date format, not ISO
    "XMP:GPSLatitude": "+53.511824198",   # string with explicit sign
    "XMP:GPSLongitude": -112.100223301,
    "XMP:AbsoluteAltitude": "+659.594",   # string with explicit sign
    "XMP:RelativeAltitude": "+41.951",    # string with explicit sign
    "XMP:RtkFlag": 16,
    "XMP:GimbalRollDegree": "+0.00",      # string with explicit sign
    "XMP:GimbalPitchDegree": -89.9,
    "XMP:GimbalYawDegree": -177.4,
    "XMP:FlightRollDegree": -4.9,
    "XMP:FlightPitchDegree": "+5.50",     # string with explicit sign
    "XMP:FlightYawDegree": -177.3,
    "EXIF:BitsPerSample": 16,
    "XMP:BlackLevel": 3200,
    "XMP:SensorGain": 1.31,
    "XMP:SensorGainAdjustment": 0.809563,
    "XMP:ExposureTime": 1953,             # microseconds (XMP), not EXIF (s)
    "EXIF:ExposureTime": 0.002,           # seconds — must NOT be used
    "XMP:Irradiance": 10481.659,
    "XMP:SunSensorYaw": -177.300003,
    "XMP:SunSensorPitch": 15.5,
    "XMP:SunSensorRoll": -4.9,
    "XMP:CalibratedOpticalCenterX": 1296.0,
    "XMP:CalibratedOpticalCenterY": 972.0,
    "XMP:VignettingCenter": [1333.960327, 915.049927],
    "XMP:VignettingData": (
        "-0.000098762, 1.647501e-06, -4.299094e-09, "
        "6.719721e-12, -4.892132e-15, 1.369491e-18"
    ),
    "XMP:CalibratedFocalLength": 2170.0,
    "XMP:DewarpData": (
        "2024-07-17;2197.750000000000,2191.909912109375,5.420043945312,"
        "-28.703002929688,-0.001599070034,-0.037867199630,"
        "-0.001132759964,-0.000210950006,0.000000000000"
    ),
    "EXIF:ImageWidth": 2592,
    "EXIF:ImageHeight": 1944,
}
