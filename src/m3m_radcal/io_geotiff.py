from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from m3m_radcal.exif import ExifCopyError, copy_exif
from m3m_radcal.metadata import M3MImageMetadata

logger = logging.getLogger(__name__)

NODATA: float = -9999.0

# UInt16 copies for native Windows WebODM: 0.0-1.0 -> 0-65535, nodata -> 0.
SCALE_FACTOR: int = 65535
NODATA_UINT16: int = 0


def to_uint16(reflectance: np.ndarray) -> np.ndarray:
    """Clip reflectance to [0, 1] and scale to UInt16 (NODATA becomes 0)."""
    clipped = np.clip(reflectance.astype(np.float32), 0.0, 1.0)
    return (clipped * SCALE_FACTOR).astype(np.uint16)


def read_raw_image(path: Path) -> np.ndarray:
    """Read a single-band 16-bit M3M TIFF as uint16 numpy array."""
    with rasterio.open(path) as src:
        return src.read(1)  # type: ignore[no-any-return]


def read_reflectance(path: Path) -> np.ndarray:
    """Read a calibrated Float32 or UInt16 photo as float32 reflectance.

    Missing pixels are NODATA in both cases.  In UInt16 files 0 is the missing
    value, so a true reflectance of 0 is also returned as missing.
    """
    with rasterio.open(path) as src:
        data = src.read(1)
        nodata = src.nodata
    image: np.ndarray = data.astype(np.float32)
    if data.dtype == np.uint16:
        image /= SCALE_FACTOR
    if nodata is not None:
        image[data == nodata] = NODATA
    return image


def write_calibrated_image(
    output_path: Path | None,
    reflectance_image: np.ndarray,
    source_metadata: M3MImageMetadata,
    calibration_info: dict[str, Any],
    uint16_path: Path | None = None,
) -> None:
    """Write reflectance as a Float32 GeoTIFF, a UInt16 one, or both.

    Pixel data is written by rasterio (LZW-compressed, nodata=-9999).
    If uint16_path is given, a UInt16 version for native Windows WebODM is written
    in the same pass; it is identical to running export-uint16 afterwards.
    output_path may be None to write only that one.

    XMP is copied from the source in a single rasterio pass and the
    m3m_radcal:Calibrated tag is injected into the raw XMP string.

    DJI M3M TIFFs embed multispectral tags (BandName, Irradiance, etc.) in a
    second XMP packet that exiftool's -tagsfromfile skips and that exiftool
    considers non-writable. The rasterio xml:XMP domain reads both packets and
    raw string injection avoids the exiftool tag-database constraint entirely.
    """
    source_path = source_metadata.file_path
    image = reflectance_image.astype(np.float32)

    with rasterio.open(source_path) as src:
        crs = src.crs
        transform = src.transform
        xmp_str = (src.tags(ns="xml:XMP") or {}).get("xml:XMP", "")

    xmp_out = _inject_calibration_xmp(xmp_str, calibration_info) if xmp_str else xmp_str

    outputs: list[tuple[Path, np.ndarray, float]] = []
    if output_path is not None:
        outputs.append((output_path, image, NODATA))
    if uint16_path is not None:
        outputs.append((uint16_path, to_uint16(image), NODATA_UINT16))

    for path, data, nodata in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            mode="w",
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            compress="lzw",
        ) as dst:
            dst.write(data, 1)
            if xmp_out:
                dst.update_tags(ns="xml:XMP", **{"xml:XMP": xmp_out})
        _copy_exif_gps(source_path, path)
        logger.debug("Wrote calibrated GeoTIFF: %s", path)


def _copy_exif_gps(src: Path, dst: Path) -> None:
    """Copy EXIF (GPS, focal length, camera, time) from src to dst.

    ODM reads GPS from the EXIF GPS IFD, not from XMP, and rasterio does not
    copy EXIF IFDs.  The in-process copy handles DJI's files; exiftool is only
    started for layouts it does not recognise.
    """
    try:
        copy_exif(src, dst)
        return
    except (ExifCopyError, OSError) as exc:
        logger.debug("In-process EXIF copy not possible for %s: %s", src.name, exc)
    try:
        subprocess.run(
            ["exiftool", "-TagsFromFile", str(src),
             "-GPS:All", "-overwrite_original", str(dst)],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("Could not copy EXIF GPS from %s", src.name)


def _inject_calibration_xmp(
    xmp_str: str,
    calibration_info: dict[str, Any],
) -> str:
    """Inject m3m_radcal:Calibrated and calibration_info into a raw XMP string."""
    ns_decl = 'xmlns:m3m_radcal="http://ns.m3m_radcal/1.0/"'
    if ns_decl not in xmp_str:
        xmp_str = re.sub(
            r"(<rdf:Description\b)",
            f"\\1 {ns_decl}",
            xmp_str,
            count=1,
        )

    tags_xml = "\n   <m3m_radcal:Calibrated>true</m3m_radcal:Calibrated>"
    for key, value in calibration_info.items():
        tags_xml += f"\n   <m3m_radcal:{key}>{value}</m3m_radcal:{key}>"

    return xmp_str.replace(
        "</rdf:Description>",
        tags_xml + "\n  </rdf:Description>",
        1,
    )
