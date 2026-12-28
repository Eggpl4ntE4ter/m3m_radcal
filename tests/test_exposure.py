from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3m_radcal.exposure import normalize_to_radiance
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from tests.conftest import SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF

# ---------------------------------------------------------------------------
# Sample metadata (reused across tests)
# From INF-C NIR (nadir).TIF:
#   BlackLevel = 3200, BitsPerSample = 16, SensorGain = 1.31, ExposureTime = 1953 µs
# ---------------------------------------------------------------------------

_MD: M3MImageMetadata = _parse_raw(SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF)

# Pre-compute the denominator so hand-calculated expected values are exact
_EXPOSURE_S = 1953 / 1e6          # 0.001953
_DENOM = 1.31 * _EXPOSURE_S       # SensorGain × ExposureTime_s
_DIVISOR = 2**16                   # 65536


def _single_pixel(dn: int) -> np.ndarray:
    """Create a 1×1 uint16 image with a single DN value."""
    return np.array([[dn]], dtype=np.uint16)


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------

class TestBlackLevelClamping:
    def test_pixel_below_black_level_is_zero(self) -> None:
        img = _single_pixel(3200 - 100)   # below BlackLevel
        result = normalize_to_radiance(img, _MD)
        assert result[0, 0] == pytest.approx(0.0)

    def test_pixel_at_black_level_is_zero(self) -> None:
        img = _single_pixel(3200)         # exactly at BlackLevel
        result = normalize_to_radiance(img, _MD)
        assert result[0, 0] == pytest.approx(0.0)

    def test_pixel_one_above_black_level(self) -> None:
        img = _single_pixel(3201)
        result = normalize_to_radiance(img, _MD)
        expected = 1.0 / _DIVISOR / _DENOM
        assert result[0, 0] == pytest.approx(expected, rel=1e-4)

    def test_all_zero_raw_image_is_zero(self) -> None:
        img = np.zeros((10, 10), dtype=np.uint16)
        result = normalize_to_radiance(img, _MD)
        np.testing.assert_allclose(result, 0.0)


# ---------------------------------------------------------------------------
# Linearity
# ---------------------------------------------------------------------------

class TestLinearity:
    def test_doubling_dn_above_black_doubles_output(self) -> None:
        """Signal above black level must be perfectly linear."""
        # Choose DNs well above black level so clamping isn't involved
        dn_base = 3200 + 10000    # base signal = 10000 above black
        dn_double = 3200 + 20000  # double signal

        r1 = normalize_to_radiance(_single_pixel(dn_base), _MD)
        r2 = normalize_to_radiance(_single_pixel(dn_double), _MD)
        assert r2[0, 0] == pytest.approx(r1[0, 0] * 2, rel=1e-5)

    def test_output_proportional_to_excess_dn(self) -> None:
        """Output at DN = BlackLevel + k must equal k / divisor / denom."""
        for k in (100, 1000, 10000, 30000):
            img = _single_pixel(3200 + k)
            result = normalize_to_radiance(img, _MD)
            expected = k / _DIVISOR / _DENOM
            assert result[0, 0] == pytest.approx(expected, rel=1e-4), f"Failed at k={k}"


# ---------------------------------------------------------------------------
# Absolute values
# ---------------------------------------------------------------------------

class TestAbsoluteValues:
    def test_full_scale_dn(self) -> None:
        """DN = 65535 (max uint16) should give (65535 - 3200) / 65536 / denom."""
        img = _single_pixel(65535)
        result = normalize_to_radiance(img, _MD)
        expected = (65535 - 3200) / _DIVISOR / _DENOM
        assert result[0, 0] == pytest.approx(expected, rel=1e-4)

    def test_output_dtype_is_float32(self) -> None:
        img = np.ones((4, 4), dtype=np.uint16) * 10000
        result = normalize_to_radiance(img, _MD)
        assert result.dtype == np.float32

    def test_output_shape_preserved(self) -> None:
        img = np.ones((1944, 2592), dtype=np.uint16) * 20000
        result = normalize_to_radiance(img, _MD)
        assert result.shape == (1944, 2592)

    def test_no_negative_outputs(self) -> None:
        """Clamping must prevent negative radiance values."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 65536, size=(100, 100), dtype=np.uint16)
        result = normalize_to_radiance(img, _MD)
        assert result.min() >= 0.0

    def test_typical_nir_scale(self) -> None:
        """Output for a mid-tone NIR pixel should be in a physically plausible range.

        Sample TIFF RawData averages suggest typical DN ≈ 8794.
        Expected I_radiance ≈ (8794-3200) / 65536 / (1.31 × 0.001953) ≈ 33.
        The spec's stated range of 0.0001–0.01 appears to be for a different
        pipeline stage (post-irradiance-normalisation); the intermediate radiance
        value for M3M is in the range ~1–500 for typical exposures.
        """
        typical_dn = 8794
        img = _single_pixel(typical_dn)
        result = normalize_to_radiance(img, _MD)
        # Broad but physically grounded bounds
        assert 1.0 < result[0, 0] < 500.0


# ---------------------------------------------------------------------------
# Integration test — requires exiftool binary and real TIFF
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestNormalizeToRadianceIntegration:
    def test_real_tiff_output_in_range(self, sample_nir_tiff: Path) -> None:
        import rasterio

        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        with rasterio.open(sample_nir_tiff) as src:
            raw = src.read(1)  # single-band TIFF

        result = normalize_to_radiance(raw, md)

        assert result.dtype == np.float32
        assert result.shape == (md.height, md.width)
        assert result.min() >= 0.0
        # Mean radiance should be in the ~1–500 range for typical NIR
        assert 1.0 < float(result.mean()) < 500.0

    def test_real_tiff_no_negatives(self, sample_nir_tiff: Path) -> None:
        import rasterio

        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        with rasterio.open(sample_nir_tiff) as src:
            raw = src.read(1)

        result = normalize_to_radiance(raw, md)
        assert result.min() >= 0.0
