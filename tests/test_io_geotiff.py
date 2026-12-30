from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from m3m_radcal.io_geotiff import (
    NODATA,
    read_raw_image,
    read_reflectance,
    write_calibrated_image,
)
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from tests.conftest import SAMPLE_EXIFTOOL_DICT

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SHAPE = (64, 64)


def _write_tiff(
    path: Path,
    shape: tuple[int, int] = _SHAPE,
    dtype: str = "uint16",
    fill: int = 10_000,
    crs: CRS | None = None,
    transform: rasterio.transform.Affine | None = None,
) -> Path:
    data = np.full(shape, fill, dtype=dtype)
    kwargs: dict[str, object] = {
        "driver": "GTiff",
        "height": shape[0],
        "width": shape[1],
        "count": 1,
        "dtype": dtype,
    }
    if crs is not None:
        kwargs["crs"] = crs
    if transform is not None:
        kwargs["transform"] = transform
    with rasterio.open(path, "w", **kwargs) as dst:
        dst.write(data, 1)
    return path


def _make_metadata(
    source_path: Path, shape: tuple[int, int] = _SHAPE
) -> M3MImageMetadata:
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d["EXIF:ImageWidth"] = shape[1]
    d["EXIF:ImageHeight"] = shape[0]
    return _parse_raw(d, source_path)


# ---------------------------------------------------------------------------
# read_raw_image
# ---------------------------------------------------------------------------


class TestReadRawImage:
    def test_dtype_is_uint16(self, tmp_path: Path) -> None:
        tiff = _write_tiff(tmp_path / "src.tif")
        assert read_raw_image(tiff).dtype == np.uint16

    def test_shape_matches_file(self, tmp_path: Path) -> None:
        tiff = _write_tiff(tmp_path / "src.tif", shape=(32, 48))
        assert read_raw_image(tiff).shape == (32, 48)

    def test_values_preserved(self, tmp_path: Path) -> None:
        path = tmp_path / "src.tif"
        data = np.array([[100, 200], [300, 400]], dtype=np.uint16)
        with rasterio.open(
            path, "w", driver="GTiff", height=2, width=2, count=1, dtype="uint16"
        ) as dst:
            dst.write(data, 1)
        np.testing.assert_array_equal(read_raw_image(path), data)

    def test_black_level_range(self, tmp_path: Path) -> None:
        """Typical M3M black level is ~3200; values below that are valid."""
        tiff = _write_tiff(tmp_path / "src.tif", fill=3200)
        result = read_raw_image(tiff)
        assert int(result[0, 0]) == 3200


# ---------------------------------------------------------------------------
# write_calibrated_image
# ---------------------------------------------------------------------------


class TestWriteCalibratedImage:
    def _run(
        self,
        tmp_path: Path,
        image: np.ndarray | None = None,
        cal_info: dict[str, object] | None = None,
        source_kwargs: dict[str, object] | None = None,
    ) -> tuple[Path, Path]:
        source = _write_tiff(tmp_path / "source.tif", **(source_kwargs or {}))
        md = _make_metadata(source)
        output = tmp_path / "output.tif"
        if image is None:
            image = np.ones(_SHAPE, dtype=np.float32) * 0.5
        write_calibrated_image(output, image, md, cal_info or {})
        return source, output

    def test_creates_output_file(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)
        assert output.exists()

    def test_output_dtype_float32(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)
        with rasterio.open(output) as src:
            assert src.dtypes[0] == "float32"

    def test_nodata_value(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)
        with rasterio.open(output) as src:
            assert src.nodata == NODATA

    def test_lzw_compression(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)
        with rasterio.open(output) as src:
            assert src.profile.get("compress") == "lzw"

    def test_pixel_values_preserved(self, tmp_path: Path) -> None:
        image = np.full(_SHAPE, 0.42, dtype=np.float32)
        _, output = self._run(tmp_path, image=image)
        with rasterio.open(output) as src:
            np.testing.assert_allclose(src.read(1), image, rtol=1e-6)

    def test_float64_input_cast_to_float32(self, tmp_path: Path) -> None:
        image = np.ones(_SHAPE, dtype=np.float64) * 0.3
        _, output = self._run(tmp_path, image=image)
        with rasterio.open(output) as src:
            assert src.dtypes[0] == "float32"

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        source = _write_tiff(tmp_path / "source.tif")
        md = _make_metadata(source)
        deep = tmp_path / "sub" / "deep" / "output.tif"
        write_calibrated_image(deep, np.ones(_SHAPE, dtype=np.float32), md, {})
        assert deep.exists()

    def test_calibration_info_appears_in_output_xmp(
        self, tmp_path: Path, sample_nir_tiff: Path
    ) -> None:
        """cal_info values round-trip into the output XMP readable by exiftool."""
        import exiftool

        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        raw = read_raw_image(sample_nir_tiff)
        output = tmp_path / "output_REFL.tif"
        write_calibrated_image(
            output, raw.astype(np.float32), md, {"Mode": "panel-only"}
        )

        with exiftool.ExifToolHelper() as et:
            meta = et.get_metadata([str(output)], params=["-G1"])[0]

        assert meta.get("XMP:Mode") == "panel-only"

    def test_preserves_source_crs(self, tmp_path: Path) -> None:
        crs = CRS.from_epsg(4326)
        transform = from_bounds(-1.0, -1.0, 1.0, 1.0, _SHAPE[1], _SHAPE[0])
        source = _write_tiff(tmp_path / "source.tif", crs=crs, transform=transform)
        md = _make_metadata(source)
        output = tmp_path / "output.tif"
        write_calibrated_image(output, np.ones(_SHAPE, dtype=np.float32), md, {})
        with rasterio.open(output) as dst:
            assert dst.crs == crs

    def test_nodata_pixels_are_stored_as_nodata(self, tmp_path: Path) -> None:
        """Pixels explicitly set to NODATA survive the float32 round-trip."""
        image = np.full(_SHAPE, NODATA, dtype=np.float32)
        _, output = self._run(tmp_path, image=image)
        with rasterio.open(output) as src:
            data = src.read(1)
        np.testing.assert_allclose(data, NODATA)

    def test_single_band_output(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)
        with rasterio.open(output) as src:
            assert src.count == 1


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_read_reflectance_agrees_for_both_formats(tmp_path: Path) -> None:
    source = tmp_path / "raw.TIF"
    image = np.array([[0.1, 0.45], [0.9, NODATA]], dtype=np.float32)
    _write_tiff(source, (2, 2))
    float_path, uint_path = tmp_path / "f.TIF", tmp_path / "u.TIF"
    write_calibrated_image(float_path, image, _make_metadata(source), {}, uint_path)
    np.testing.assert_array_equal(read_reflectance(float_path), image)
    np.testing.assert_allclose(read_reflectance(uint_path), image, atol=1 / 65535)


class TestIoIntegration:
    def test_read_sample_tiff_dtype_and_shape(self, sample_nir_tiff: Path) -> None:
        result = read_raw_image(sample_nir_tiff)
        assert result.dtype == np.uint16
        assert result.shape == (1944, 2592)

    def test_read_sample_tiff_above_black_level(self, sample_nir_tiff: Path) -> None:
        """Most pixels should be above the 3200 black level."""
        result = read_raw_image(sample_nir_tiff)
        assert result.max() > 3200

    def test_write_round_trip_pixels(
        self, tmp_path: Path, sample_nir_tiff: Path
    ) -> None:
        """Written pixel values survive a rasterio round-trip."""
        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        raw = read_raw_image(sample_nir_tiff)
        image = raw.astype(np.float32) / 65535.0

        output = tmp_path / "output_REFL.tif"
        write_calibrated_image(
            output, image, md, {"Mode": "panel-only", "PanelReflectance": "0.53"}
        )

        assert output.exists()
        with rasterio.open(output) as src:
            assert src.dtypes[0] == "float32"
            assert src.nodata == NODATA
            np.testing.assert_allclose(src.read(1), image, rtol=1e-5)

    def test_write_xmp_preserved(self, tmp_path: Path, sample_nir_tiff: Path) -> None:
        """exiftool copies drone-dji XMP tags from source to output."""
        import exiftool

        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        raw = read_raw_image(sample_nir_tiff)
        output = tmp_path / "output_REFL.tif"
        write_calibrated_image(output, raw.astype(np.float32), md, {})

        with exiftool.ExifToolHelper() as et:
            meta = et.get_metadata([str(output)], params=["-G1"])[0]

        assert meta.get("XMP:BandName") == "NIR"
        assert meta.get("XMP:CaptureUUID") == md.capture_uuid

    def test_write_calibrated_marker(
        self, tmp_path: Path, sample_nir_tiff: Path
    ) -> None:
        """m3m_radcal:Calibrated=true is written to the output XMP."""
        import exiftool

        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        raw = read_raw_image(sample_nir_tiff)
        output = tmp_path / "output_REFL.tif"
        write_calibrated_image(output, raw.astype(np.float32), md, {})

        with exiftool.ExifToolHelper() as et:
            meta = et.get_metadata([str(output)], params=["-G1"])[0]

        # pyexiftool's -G (family-0) collapses all XMP namespaces to "XMP:",
        # so our m3m_radcal:Calibrated property appears as "XMP:Calibrated".
        calibrated = meta.get("XMP:Calibrated", "")
        assert str(calibrated).lower() in {"true", "1", "yes"}
