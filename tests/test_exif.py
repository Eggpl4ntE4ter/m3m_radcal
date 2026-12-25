from __future__ import annotations

from pathlib import Path

import exiftool
import numpy as np
import pytest
import rasterio

from m3m_radcal.exif import ExifCopyError, copy_exif


def _blank(path: Path, dtype: str = "float32", **kwargs: object) -> np.ndarray:
    data = np.random.default_rng(0).random((40, 50)).astype(dtype)
    with rasterio.open(
        path, "w", driver="GTiff", height=40, width=50, count=1, dtype=dtype,
        compress="lzw", **kwargs,
    ) as dst:
        dst.write(data, 1)
    return data


def _tags(path: Path) -> dict[str, object]:
    with exiftool.ExifToolHelper(common_args=["-G1", "-n"]) as et:
        return dict(et.get_metadata([str(path)])[0])


@pytest.mark.integration
def test_gps_and_exif_match_source_and_pixels_survive(
    tmp_path: Path, sample_nir_tiff: Path
) -> None:
    out = tmp_path / "out.tif"
    data = _blank(out)
    copy_exif(sample_nir_tiff, out)

    source, result = _tags(sample_nir_tiff), _tags(out)
    copied = [k for k in source if k.startswith(("GPS:", "ExifIFD:"))]
    assert "GPS:GPSLatitude" in copied
    assert "ExifIFD:FocalLength" in copied
    assert {k: result.get(k) for k in copied} == {k: source[k] for k in copied}
    assert result["IFD0:Model"] == "M3M"
    assert result["IFD0:ImageWidth"] == 50  # the output's own tags are kept
    with rasterio.open(out) as src:
        np.testing.assert_array_equal(src.read(1), data)


@pytest.mark.integration
def test_unsupported_output_is_left_untouched(
    tmp_path: Path, sample_nir_tiff: Path
) -> None:
    out = tmp_path / "big.tif"
    _blank(out, BIGTIFF="YES")
    before = out.read_bytes()
    with pytest.raises(ExifCopyError):
        copy_exif(sample_nir_tiff, out)
    assert out.read_bytes() == before


def test_source_without_gps_raises(tmp_path: Path) -> None:
    src, dst = tmp_path / "a.tif", tmp_path / "b.tif"
    _blank(src)
    _blank(dst)
    with pytest.raises(ExifCopyError, match="GPS"):
        copy_exif(src, dst)
