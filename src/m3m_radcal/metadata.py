from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import exiftool

from m3m_radcal.exceptions import MetadataError

logger = logging.getLogger(__name__)

_EXPECTED_MODEL = "M3M"

# pyexiftool -G1 key names for every field we read.
# All XMP namespaces (drone-dji, Camera, etc.) collapse to the "XMP:" group prefix
# under -G1, so keys are simply "XMP:FieldName" regardless of the XMP sub-namespace.
# EXIF / File group prefixes remain distinct (e.g. "EXIF:BitsPerSample").
#
# NOTE: VignettingCenter discrepancy observed in sample data:
#   XMP:CalibratedOpticalCenterX/Y = 1296.0 / 972.0  (exact geometric centre of sensor)
#   XMP:VignettingCenter           = [1333.96, 915.05] (Pix4D-calibrated optical centre)
# Per spec, we use CalibratedOpticalCenter (drone-dji namespace).
# If vignetting results look wrong, try XMP:VignettingCenter instead (see SPEC §10).
_F = {
    # identity
    "model":            "XMP:DroneModel",
    "capture_uuid":     "XMP:CaptureUUID",
    "band_name":        "XMP:BandName",
    "sensor_index":     "XMP:SensorIndex",
    # band optics
    "central_wl":       "XMP:CentralWavelength",
    "fwhm":             "XMP:WavelengthFWHM",
    # timing
    "utc_at_exposure":  "XMP:UTCAtExposure",
    # geolocation — drone-dji namespace, decimal degrees with explicit sign
    "gps_lat":          "XMP:GPSLatitude",
    "gps_lon":          "XMP:GPSLongitude",
    "abs_alt":          "XMP:AbsoluteAltitude",
    "rel_alt":          "XMP:RelativeAltitude",
    "rtk_flag":         "XMP:RtkFlag",
    # attitude
    "gimbal_roll":      "XMP:GimbalRollDegree",
    "gimbal_pitch":     "XMP:GimbalPitchDegree",
    "gimbal_yaw":       "XMP:GimbalYawDegree",
    "flight_roll":      "XMP:FlightRollDegree",
    "flight_pitch":     "XMP:FlightPitchDegree",
    "flight_yaw":       "XMP:FlightYawDegree",
    # radiometric — CRITICAL: XMP:ExposureTime is microseconds,
    # EXIF:ExposureTime is seconds
    "bits_per_sample":  "EXIF:BitsPerSample",
    "black_level":      "XMP:BlackLevel",
    "sensor_gain":      "XMP:SensorGain",
    "sensor_gain_adj":  "XMP:SensorGainAdjustment",
    "exposure_time_us": "XMP:ExposureTime",
    "irradiance":       "XMP:Irradiance",
    # sun sensor attitude
    "sun_yaw":          "XMP:SunSensorYaw",
    "sun_pitch":        "XMP:SunSensorPitch",
    "sun_roll":         "XMP:SunSensorRoll",
    # vignetting
    "vig_cx":           "XMP:CalibratedOpticalCenterX",
    "vig_cy":           "XMP:CalibratedOpticalCenterY",
    "vig_data":         "XMP:VignettingData",
    "vig_center_cam":   "XMP:VignettingCenter",
    # sun sensor health: 0 invalid, 1 valid, 2 valid and compensating
    "ls_status":        "XMP:LS_status",
    # lens / dewarp
    "focal_length_px":  "XMP:CalibratedFocalLength",
    "dewarp_data":      "XMP:DewarpData",
    # image dimensions
    "width":            "EXIF:ImageWidth",
    "height":           "EXIF:ImageHeight",
}


@dataclass(frozen=True, slots=True)
class M3MImageMetadata:
    # Identity
    file_path: Path
    capture_uuid: str
    band_name: str
    sensor_index: int
    central_wavelength_nm: int
    bandwidth_fwhm_nm: int

    # Timing
    utc_at_exposure: datetime

    # Geolocation
    gps_lat: float
    gps_lon: float
    gps_altitude_m: float
    relative_altitude_m: float
    rtk_flag: int | None  # absent on some pre-flight panel captures; not used in math

    # Attitude (NED, ZYX)
    gimbal_roll: float
    gimbal_pitch: float
    gimbal_yaw: float
    flight_roll: float
    flight_pitch: float
    flight_yaw: float

    # Radiometric parameters
    bits_per_sample: int
    black_level: int
    sensor_gain: float
    sensor_gain_adjustment: float
    exposure_time_us: int
    irradiance: float
    sun_sensor_yaw: float
    sun_sensor_pitch: float
    sun_sensor_roll: float

    # Vignetting
    vignetting_center_x: float
    vignetting_center_y: float
    vignetting_coefficients: tuple[float, ...]  # length 6, k[0]..k[5]

    # Lens distortion
    calibrated_focal_length_px: float
    dewarp_data: str

    # Image dimensions
    width: int
    height: int

    # Optional diagnostics (absent in some firmware; never needed for the math)
    camera_vignetting_center: tuple[float, float] | None = None
    ls_status: int | None = None


def _require(d: dict[str, Any], key: str, label: str) -> Any:
    val = d.get(key)
    if val is None:
        raise MetadataError(f"Required field missing: {label} ({key!r})")
    return val


def _parse_utc_at_exposure(raw: str) -> datetime:
    """Parse drone-dji:UTCAtExposure string to an aware UTC datetime.

    exiftool reformats the ISO XMP value to "YYYY:MM:DD HH:MM:SS.ffffff"
    (colons in the date portion, space instead of T).  We normalise to ISO
    before handing off to fromisoformat().
    """
    raw = raw.strip()
    # Detect exiftool's format "2025:06:11 22:00:46.781925" by colons in the date part.
    if len(raw) >= 10 and raw[4] == ":" and raw[7] == ":":
        raw = raw[:10].replace(":", "-") + "T" + raw[11:]
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise MetadataError(f"Cannot parse UTCAtExposure {raw!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _parse_vignetting_data(raw: str | list[Any]) -> tuple[float, ...]:
    """Parse VignettingData from comma-separated string or list to a 6-tuple."""
    if isinstance(raw, (list, tuple)):
        parts = [str(x) for x in raw]
    else:
        parts = [p.strip() for p in str(raw).split(",")]

    if len(parts) != 6:
        raise MetadataError(
            f"VignettingData must have 6 coefficients, got {len(parts)}: {raw!r}"
        )
    try:
        return tuple(float(p) for p in parts)
    except ValueError as exc:
        raise MetadataError(f"Non-numeric vignetting coefficient: {exc}") from exc


def _optional_int(
    d: dict[str, Any], key: str, label: str, path: Path
) -> int | None:
    val = d.get(key)
    if val is None:
        logger.warning("%s: optional field missing: %s (%r)", path.name, label, key)
        return None
    return int(val)


def _parse_raw(d: dict[str, Any], path: Path) -> M3MImageMetadata:
    """Build M3MImageMetadata from a raw exiftool metadata dict."""

    # Validate drone model
    model = d.get(_F["model"]) or d.get("EXIF:Model") or ""
    if str(model).strip() != _EXPECTED_MODEL:
        raise MetadataError(
            f"{path.name}: DroneModel is {model!r}, expected {_EXPECTED_MODEL!r}"
        )

    def req(key: str) -> Any:
        return _require(d, _F[key], key)

    return M3MImageMetadata(
        file_path=path,
        capture_uuid=str(req("capture_uuid")),
        band_name=str(req("band_name")),
        sensor_index=int(req("sensor_index")),
        central_wavelength_nm=int(req("central_wl")),
        bandwidth_fwhm_nm=int(req("fwhm")),
        utc_at_exposure=_parse_utc_at_exposure(str(req("utc_at_exposure"))),
        gps_lat=float(req("gps_lat")),
        gps_lon=float(req("gps_lon")),
        gps_altitude_m=float(req("abs_alt")),
        relative_altitude_m=float(req("rel_alt")),
        rtk_flag=_optional_int(d, _F["rtk_flag"], "rtk_flag", path),
        gimbal_roll=float(req("gimbal_roll")),
        gimbal_pitch=float(req("gimbal_pitch")),
        gimbal_yaw=float(req("gimbal_yaw")),
        flight_roll=float(req("flight_roll")),
        flight_pitch=float(req("flight_pitch")),
        flight_yaw=float(req("flight_yaw")),
        bits_per_sample=int(req("bits_per_sample")),
        black_level=int(req("black_level")),
        sensor_gain=float(req("sensor_gain")),
        sensor_gain_adjustment=float(req("sensor_gain_adj")),
        exposure_time_us=int(req("exposure_time_us")),
        irradiance=float(req("irradiance")),
        sun_sensor_yaw=float(req("sun_yaw")),
        sun_sensor_pitch=float(req("sun_pitch")),
        sun_sensor_roll=float(req("sun_roll")),
        vignetting_center_x=float(req("vig_cx")),
        vignetting_center_y=float(req("vig_cy")),
        vignetting_coefficients=_parse_vignetting_data(req("vig_data")),
        calibrated_focal_length_px=float(req("focal_length_px")),
        dewarp_data=str(req("dewarp_data")),
        width=int(req("width")),
        height=int(req("height")),
        camera_vignetting_center=_parse_center(d.get(_F["vig_center_cam"])),
        ls_status=int(d[_F["ls_status"]]) if _F["ls_status"] in d else None,
    )


def _parse_center(raw: Any) -> tuple[float, float] | None:
    """Parse the optional Camera:VignettingCenter pair; None if absent/odd."""
    parts = raw if isinstance(raw, (list, tuple)) else str(raw or "").split(",")
    try:
        x, y = (float(p) for p in parts)
    except (TypeError, ValueError):
        return None
    return x, y


def read_metadata(path: Path) -> M3MImageMetadata:
    """Parse XMP and EXIF from an M3M multispectral TIFF.

    Raises FileNotFoundError if the file does not exist.
    Raises MetadataError if any required field is missing, malformed, or the
    drone model is not M3M.
    """
    if not path.exists():
        raise FileNotFoundError(path)

    with exiftool.ExifToolHelper() as et:
        results = et.get_metadata([str(path)], params=["-G1"])

    if not results:
        raise MetadataError(f"{path.name}: exiftool returned no metadata")

    return _parse_raw(results[0], path)


def read_metadata_batch(paths: Sequence[Path]) -> list[M3MImageMetadata]:
    """Parse metadata from multiple TIFFs in a single exiftool invocation.

    Significantly faster than calling read_metadata() in a loop for large flights.
    """
    path_list = list(paths)
    if not path_list:
        return []

    missing = [p for p in path_list if not p.exists()]
    if missing:
        raise FileNotFoundError(missing[0])

    with exiftool.ExifToolHelper() as et:
        results = et.get_metadata([str(p) for p in path_list], params=["-G1"])

    return [_parse_raw(d, p) for d, p in zip(results, path_list, strict=True)]


def read_metadata_batch_lenient(
    paths: Sequence[Path],
) -> tuple[list[M3MImageMetadata], list[tuple[Path, str]]]:
    """Like read_metadata_batch, but one unreadable file does not fail the flight.

    Returns (metadata for good files, [(path, reason) for the rest]).
    """
    path_list = list(paths)
    if not path_list:
        return [], []

    # -XMP:all and these EXIF tags are all _parse_raw reads.
    params = ["-G1", "-XMP:all", "-EXIF:BitsPerSample", "-EXIF:ImageWidth",
              "-EXIF:ImageHeight", "-EXIF:Model"]
    good: list[M3MImageMetadata] = []
    bad = [(p, "file not found") for p in path_list if not p.exists()]
    existing = [p for p in path_list if p.exists()]
    if not existing:
        return good, bad

    with exiftool.ExifToolHelper(check_execute=False) as et:
        raw = et.get_metadata([str(p) for p in existing], params=params)
    by_path = {Path(d["SourceFile"]): d for d in raw if "SourceFile" in d}

    for p in existing:
        try:
            good.append(_parse_raw(by_path.get(p, {}), p))
        except (MetadataError, TypeError, ValueError) as exc:
            bad.append((p, str(exc)))
    return good, bad
