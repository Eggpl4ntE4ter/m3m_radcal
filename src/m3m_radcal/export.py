from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import rasterio

from m3m_radcal.io_geotiff import (
    NODATA_UINT16,
    SCALE_FACTOR,
    _copy_exif_gps,
    to_uint16,
)

__all__ = [
    "NODATA_UINT16",
    "SCALE_FACTOR",
    "export_one_uint16",
    "export_uint16_batch",
    "split_orthomosaic_bands",
]

logger = logging.getLogger(__name__)


def export_one_uint16(input_path: Path, output_path: Path) -> None:
    """Convert one Float32 reflectance GeoTIFF to UInt16.

    Scaling: 0.0-1.0 -> 0-65535. Values outside [0, 1] are clipped first.
    NODATA (-9999) maps to 0. CRS, transform, GCPs, and XMP are preserved.

    This conversion is lossy (quantisation ~0.0015%). Use only when the
    downstream tool cannot handle Float32 (e.g. native Windows WebODM).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
        data = src.read(1)
        xmp = (src.tags(ns="xml:XMP") or {}).get("xml:XMP", "")
        gcps, gcps_crs = src.gcps

    uint16 = to_uint16(data)

    profile.update(dtype="uint16", nodata=NODATA_UINT16, compress="lzw")

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(uint16, 1)
        if gcps:
            dst.gcps = (gcps, gcps_crs)
        if xmp:
            dst.update_tags(ns="xml:XMP", **{"xml:XMP": xmp})

    _copy_exif_gps(input_path, output_path)
    logger.debug("Exported UInt16: %s -> %s", input_path.name, output_path.name)


def export_uint16_batch(
    input_dir: Path,
    output_dir: Path,
    workers: int = 4,
) -> tuple[int, int]:
    """Convert all *_REFL.TIF files in input_dir to UInt16, writing to output_dir.

    Returns (succeeded, failed).
    """
    tiffs = sorted(input_dir.glob("*_REFL.TIF"))
    if not tiffs:
        tiffs = sorted(input_dir.glob("*_REFL.tif"))

    if not tiffs:
        logger.warning("No *_REFL.TIF files found in %s", input_dir)
        return 0, 0

    output_dir.mkdir(parents=True, exist_ok=True)

    succeeded = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(export_one_uint16, p, output_dir / p.name): p for p in tiffs
        }
        for fut in as_completed(futures):
            path = futures[fut]
            try:
                fut.result()
                succeeded += 1
            except Exception:
                logger.exception("Failed to export %s", path.name)
                failed += 1

    return succeeded, failed


def split_orthomosaic_bands(
    input_path: Path,
    band_names: list[str],
    output_dir: Path,
) -> list[Path]:
    """Split a multi-band orthomosaic into named single-band GeoTIFFs.

    Each output file is named <input_stem>_<band_name>.tif and preserves the
    CRS, transform, nodata, and compression of the source.

    Args:
        input_path: Multi-band GeoTIFF (e.g. a WebODM orthomosaic).
        band_names: One name per band in band order (e.g. ["NIR", "Red", "RedEdge"]).
        output_dir: Directory for output files (created if absent).

    Raises:
        ValueError: if len(band_names) != number of bands in the source file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        if len(band_names) != src.count:
            raise ValueError(
                f"Provided {len(band_names)} band name(s) "
                f"but orthomosaic has {src.count} band(s)"
            )
        profile = src.profile.copy()
        profile.update(count=1, compress="lzw")

        outputs: list[Path] = []
        for band_idx, name in enumerate(band_names, start=1):
            data = src.read(band_idx)
            out_path = output_dir / f"{input_path.stem}_{name}.tif"
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
            logger.debug("Wrote band %d as %s", band_idx, out_path.name)
            outputs.append(out_path)

    return outputs
