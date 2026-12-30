"""A small simulated survey flight, written as calibrated files.

The ground is a made-up field. Tags come from the sample NIR photo (see conftest.py),
with position, heading, time and light replaced for each photo.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio

from m3m_radcal.io_geotiff import NODATA, NODATA_UINT16, to_uint16

ROWS, COLS = 108, 144
_FOCAL = 2170.0 * COLS / 2592  # same view as the real camera with fewer pixels
_HEIGHT = 42.0
_LAT, _LON = 53.5118, -112.1002
_LEVELS = {  # (bare soil, dense plants)
    "Green": (0.12, 0.07),
    "Red": (0.18, 0.04),
    "RedEdge": (0.22, 0.25),
    "NIR": (0.27, 0.50),
}
_SUFFIX = {"Green": "G", "Red": "R", "RedEdge": "RE", "NIR": "NIR"}
START = datetime.fromisoformat("2025-06-11T22:00:46.781925")

# (minutes into flight, line number, band) -> factor on the true reflectance
Fault = Callable[[float, int, str], float]


def ground(band: str, east: np.ndarray, north: np.ndarray) -> np.ndarray:
    plants = 0.5 + 0.5 * np.sin(east / 7.0) * np.cos(north / 5.0)
    soil, dense = _LEVELS[band]
    return soil + (dense - soil) * plants


def write_flight(
    folder: Path,
    sample: Path,
    *,
    fault: Fault = lambda minute, line, band: 1.0,
    sun_slope: float = 0.0,
    camera_slope: float = 0.0,
    lines: int = 6,
    per_line: int = 7,
    uint16: bool = False,
    mode: str = "hybrid",
) -> list[Path]:
    """Fly ``lines`` parallel lines in alternating directions; return the files.

    The slopes brighten each photo from edge to edge by that fraction, towards the
    east on the ground (sun) or towards the right of the frame (camera).
    """
    folder.mkdir(parents=True, exist_ok=True)
    with rasterio.open(sample) as src:
        template = src.tags(ns="xml:XMP")["xml:XMP"]
    rng = np.random.default_rng(1)
    pixel = _HEIGHT / _FOCAL
    right = (np.arange(COLS) - (COLS - 1) / 2) * pixel
    ahead = ((ROWS - 1) / 2 - np.arange(ROWS))[:, None] * pixel
    paths = []
    for shot in range(lines * per_line):
        line, step = divmod(shot, per_line)
        up = line % 2 == 0
        yaw = 0.0 if up else 180.0
        east0 = line * 15.0
        north0 = (step if up else per_line - 1 - step) * 10.0
        minute = shot * 0.25
        flipped = not up
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        east = east0 + right * c + ahead * s
        north = north0 - right * s + ahead * c
        for band, suffix in _SUFFIX.items():
            image = ground(band, east, north) * fault(minute, line, band)
            image = image * (1 + sun_slope * (east - east0) / np.ptp(right))
            image = image * (1 + camera_slope * right / np.ptp(right))
            image = (image + rng.normal(0, 0.004, image.shape)).astype(np.float32)
            image[0, 0] = NODATA
            tags = {
                "BandName": band,
                "CaptureUUID": f"capture{shot:04d}",
                "UTCAtExposure": (START + timedelta(minutes=minute)).isoformat(),
                "GpsLatitude": f"{_LAT + north0 / 111_320:.9f}",
                "GpsLongitude": (
                    f"{_LON + east0 / 111_320 / math.cos(math.radians(_LAT)):.9f}"
                ),
                # DJI writes some headings turned by 180 degrees with roll 180.
                "GimbalYawDegree": f"{0.0 if flipped else yaw:.2f}",
                "GimbalRollDegree": f"{180.0 if flipped else 0.0:.2f}",
                "CalibratedFocalLength": f"{_FOCAL:.6f}",
                "Irradiance": f"{10000 * (1 + 0.1 * math.sin(minute)):.3f}",
            }
            path = folder / f"DJI_{shot:04d}_MS_{suffix}_REFL.TIF"
            _write(path, image, _set_tags(template, tags, mode, minute), uint16)
            paths.append(path)
    return paths


def _set_tags(xmp: str, tags: dict[str, str], mode: str, minute: float) -> str:
    for name, value in tags.items():
        xmp, n = re.subn(
            rf'(:{name}(?:="|>))[^"<]*', lambda m, v=value: m.group(1) + v, xmp
        )
        assert n, f"{name} is not in the sample's XMP"
    own = (
        f"<m3m_radcal:Mode>{mode}</m3m_radcal:Mode>"
        f"<m3m_radcal:Rho>{16.0 - 0.05 * minute:.6f}</m3m_radcal:Rho>"
    )
    ns = '<rdf:Description xmlns:m3m_radcal="http://ns.m3m_radcal/1.0/"'
    xmp = xmp.replace("<rdf:Description", ns, 1)
    return xmp.replace("</rdf:Description>", own + "</rdf:Description>", 1)


def _write(path: Path, image: np.ndarray, xmp: str, uint16: bool) -> None:
    data = to_uint16(image) if uint16 else image
    with rasterio.open(
        path, "w", driver="GTiff", height=ROWS, width=COLS, count=1,
        dtype=data.dtype, nodata=NODATA_UINT16 if uint16 else NODATA,
    ) as dst:
        dst.write(data, 1)
        dst.update_tags(ns="xml:XMP", **{"xml:XMP": xmp})
