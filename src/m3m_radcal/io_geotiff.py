from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import exiftool
import numpy as np
import rasterio

from m3m_radcal.metadata import M3MImageMetadata

logger = logging.getLogger(__name__)

NODATA: float = -9999.0


def read_raw_image(path: Path) -> np.ndarray:
    """Read a single-band 16-bit M3M TIFF as uint16 numpy array."""
    with rasterio.open(path) as src:
        return src.read(1)  # type: ignore[no-any-return]


def write_calibrated_image(
    output_path: Path,
    reflectance_image: np.ndarray,
    source_metadata: M3MImageMetadata,
    calibration_info: dict[str, Any],
) -> None:
    """Write a 32-bit float GeoTIFF with reflectance values.

    Step 1: rasterio writes pixel data + spatial reference (LZW-compressed).
    Step 2: exiftool copies all XMP from source and adds m3m_radcal fields.
    nodata=-9999 marks pixels that failed calibration (e.g. pre-clamp).
    """
    source_path = source_metadata.file_path
    image = reflectance_image.astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source_path) as src:
        crs = src.crs
        transform = src.transform

    with rasterio.open(
        output_path,
        mode="w",
        driver="GTiff",
        height=image.shape[0],
        width=image.shape[1],
        count=1,
        dtype=np.float32,
        crs=crs,
        transform=transform,
        nodata=NODATA,
        compress="lzw",
    ) as dst:
        dst.write(image, 1)

    _copy_xmp(source_path, output_path, calibration_info)
    logger.debug("Wrote calibrated GeoTIFF: %s", output_path)


def _copy_xmp(
    source_path: Path,
    output_path: Path,
    calibration_info: dict[str, Any],
) -> None:
    """Copy all XMP from source TIFF and write m3m_radcal calibration tags."""
    params: list[str] = [
        "-tagsfromfile", str(source_path),
        "-XMP:all",
        "-XMP-m3m_radcal:Calibrated=true",
    ]
    for key, value in calibration_info.items():
        params.append(f"-XMP-m3m_radcal:{key}={value}")
    params += ["-overwrite_original", str(output_path)]

    with exiftool.ExifToolHelper() as et:
        et.execute(*params)
