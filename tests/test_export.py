from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from m3m_radcal.export import (
    NODATA_UINT16,
    SCALE_FACTOR,
    export_one_uint16,
    export_uint16_batch,
)

_SHAPE = (32, 32)


def _write_float32_tiff(
    path: Path,
    data: np.ndarray | None = None,
    crs: CRS | None = None,
    transform: rasterio.transform.Affine | None = None,
    xmp: str | None = None,
) -> Path:
    if data is None:
        data = np.full(_SHAPE, 0.5, dtype=np.float32)
    kwargs: dict[str, object] = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "float32",
        "nodata": -9999.0,
    }
    if crs is not None:
        kwargs["crs"] = crs
    if transform is not None:
        kwargs["transform"] = transform
    with rasterio.open(path, "w", **kwargs) as dst:
        dst.write(data, 1)
        if xmp:
            dst.update_tags(ns="xml:XMP", **{"xml:XMP": xmp})
    return path


# ---------------------------------------------------------------------------
# export_one_uint16
# ---------------------------------------------------------------------------


class TestExportOneUint16:
    def test_output_file_created(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "out" / "src_REFL.TIF"
        export_one_uint16(src, out)
        assert out.exists()

    def test_output_dtype_uint16(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.dtypes[0] == "uint16"

    def test_nodata_is_zero(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.nodata == NODATA_UINT16

    def test_max_reflectance_maps_to_max_uint16(self, tmp_path: Path) -> None:
        data = np.full(_SHAPE, 1.0, dtype=np.float32)
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", data=data)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert int(dst.read(1).max()) == SCALE_FACTOR

    def test_zero_reflectance_maps_to_zero(self, tmp_path: Path) -> None:
        data = np.full(_SHAPE, 0.0, dtype=np.float32)
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", data=data)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert int(dst.read(1).max()) == 0

    def test_nodata_input_maps_to_zero(self, tmp_path: Path) -> None:
        data = np.full(_SHAPE, -9999.0, dtype=np.float32)
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", data=data)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert int(dst.read(1).max()) == 0

    def test_above_one_clipped_to_max_uint16(self, tmp_path: Path) -> None:
        data = np.full(_SHAPE, 1.5, dtype=np.float32)
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", data=data)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert int(dst.read(1).max()) == SCALE_FACTOR

    def test_scaling_midpoint(self, tmp_path: Path) -> None:
        """0.5 should scale to int(0.5 * 65535) = 32767."""
        data = np.full(_SHAPE, 0.5, dtype=np.float32)
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", data=data)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            pixel = int(dst.read(1)[0, 0])
        assert pixel == int(0.5 * SCALE_FACTOR)

    def test_crs_preserved(self, tmp_path: Path) -> None:
        crs = CRS.from_epsg(4326)
        tf = from_bounds(-1.0, -1.0, 1.0, 1.0, _SHAPE[1], _SHAPE[0])
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", crs=crs, transform=tf)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.crs == crs

    def test_transform_preserved(self, tmp_path: Path) -> None:
        crs = CRS.from_epsg(32632)
        tf = from_bounds(
            300000.0, 5000000.0, 300100.0, 5000100.0, _SHAPE[1], _SHAPE[0]
        )
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", crs=crs, transform=tf)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.transform == tf

    def test_xmp_preserved(self, tmp_path: Path) -> None:
        sample_xmp = (
            "<x:xmpmeta><rdf:RDF>"
            '<rdf:Description drone-dji:BandName="NIR"/>'
            "</rdf:RDF></x:xmpmeta>"
        )
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF", xmp=sample_xmp)
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            xmp_out = (dst.tags(ns="xml:XMP") or {}).get("xml:XMP", "")
        assert "NIR" in xmp_out

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "a" / "b" / "c" / "out_REFL.TIF"
        export_one_uint16(src, out)
        assert out.exists()

    def test_lzw_compression(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.profile.get("compress") == "lzw"

    def test_single_band_output(self, tmp_path: Path) -> None:
        src = _write_float32_tiff(tmp_path / "src_REFL.TIF")
        out = tmp_path / "out_REFL.TIF"
        export_one_uint16(src, out)
        with rasterio.open(out) as dst:
            assert dst.count == 1


# ---------------------------------------------------------------------------
# export_uint16_batch
# ---------------------------------------------------------------------------


class TestExportUint16Batch:
    def test_converts_all_refl_tifs(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        for name in ["img_0001_REFL.TIF", "img_0002_REFL.TIF", "img_0003_REFL.TIF"]:
            _write_float32_tiff(input_dir / name)
        output_dir = tmp_path / "out"
        succeeded, failed = export_uint16_batch(input_dir, output_dir, workers=2)
        assert succeeded == 3
        assert failed == 0

    def test_preserves_filenames(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        name = "DJI_20250801_0042_MS_NIR_REFL.TIF"
        _write_float32_tiff(input_dir / name)
        output_dir = tmp_path / "out"
        export_uint16_batch(input_dir, output_dir, workers=1)
        assert (output_dir / name).exists()

    def test_empty_directory_returns_zeros(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        output_dir = tmp_path / "out"
        succeeded, failed = export_uint16_batch(input_dir, output_dir, workers=1)
        assert succeeded == 0
        assert failed == 0

    def test_ignores_non_refl_tifs(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        _write_float32_tiff(input_dir / "img_0001_REFL.TIF")
        _write_float32_tiff(input_dir / "img_raw.TIF")
        output_dir = tmp_path / "out"
        succeeded, _failed = export_uint16_batch(input_dir, output_dir, workers=1)
        assert succeeded == 1
        assert not (output_dir / "img_raw.TIF").exists()
