from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3m_radcal.metadata import M3MImageMetadata
from m3m_radcal.vignette import (
    _correction_matrix,
    apply_vignetting,
    compute_vignetting_correction,
)
from tests.conftest import SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF

# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

def _make_metadata(**overrides: object) -> M3MImageMetadata:
    """Build an M3MImageMetadata from SAMPLE_EXIFTOOL_DICT via read_metadata mock."""
    import copy

    from m3m_radcal.metadata import _parse_raw
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d.update(overrides)
    return _parse_raw(d, SAMPLE_NIR_TIFF)


@pytest.fixture
def sample_metadata() -> M3MImageMetadata:
    return _make_metadata()


# ---------------------------------------------------------------------------
# compute_vignetting_correction — unit tests
# ---------------------------------------------------------------------------

class TestComputeVignettingCorrection:
    def test_returns_float32_array(self, sample_metadata: M3MImageMetadata) -> None:
        result = compute_vignetting_correction(sample_metadata)
        assert result.dtype == np.float32

    def test_shape_matches_image(self, sample_metadata: M3MImageMetadata) -> None:
        result = compute_vignetting_correction(sample_metadata)
        assert result.shape == (sample_metadata.height, sample_metadata.width)
        assert result.shape == (1944, 2592)

    def test_center_pixel_is_one(self, sample_metadata: M3MImageMetadata) -> None:
        """V(r=0) must equal exactly 1.0 — DJI Eq. 8 constant term."""
        result = compute_vignetting_correction(sample_metadata)
        cx = round(sample_metadata.vignetting_center_x)
        cy = round(sample_metadata.vignetting_center_y)
        assert result[cy, cx] == pytest.approx(1.0, abs=1e-6)

    def test_corners_greater_than_one(
        self, sample_metadata: M3MImageMetadata
    ) -> None:
        """Corners must be brighter than centre (correction, not darkening)."""
        result = compute_vignetting_correction(sample_metadata)
        h, w = result.shape
        corners = [
            result[0, 0], result[0, w - 1],
            result[h - 1, 0], result[h - 1, w - 1],
        ]
        for v in corners:
            assert v > 1.0, f"Corner correction factor {v:.4f} is not > 1.0"

    def test_symmetric_about_center(self, sample_metadata: M3MImageMetadata) -> None:
        """Correction matrix must be symmetric about (CenterX, CenterY)."""
        result = compute_vignetting_correction(sample_metadata)
        cx = sample_metadata.vignetting_center_x
        cy = sample_metadata.vignetting_center_y

        # Sample a few pixel pairs at equal radial distance on each axis
        for offset in (100, 300, 500):
            # Horizontal symmetry
            xi = int(cx)
            yi = int(cy)
            x_left = max(xi - offset, 0)
            x_right = min(xi + offset, result.shape[1] - 1)
            assert result[yi, x_left] == pytest.approx(result[yi, x_right], rel=1e-4)

            # Vertical symmetry
            y_top = max(yi - offset, 0)
            y_bot = min(yi + offset, result.shape[0] - 1)
            assert result[y_top, xi] == pytest.approx(result[y_bot, xi], rel=1e-4)

    def test_monotonically_increasing_from_center(
        self, sample_metadata: M3MImageMetadata
    ) -> None:
        """Correction factor should generally increase with r (not perfectly monotonic
        for an oscillating polynomial, but must be > 1.0 at the sensor edge).
        """
        result = compute_vignetting_correction(sample_metadata)
        cx = round(sample_metadata.vignetting_center_x)
        cy = round(sample_metadata.vignetting_center_y)
        # Values along the horizontal centre line moving right
        row = result[cy, cx:]
        # The far edge should be larger than r=0
        assert row[-1] > row[0]

    def test_result_is_cached(self, sample_metadata: M3MImageMetadata) -> None:
        """Second call with same parameters must return the identical array object."""
        a = compute_vignetting_correction(sample_metadata)
        b = compute_vignetting_correction(sample_metadata)
        assert a is b  # same object from lru_cache


class TestCorrectionMatrixKnownValues:
    """White-box tests against hand-computed values for the sample TIFF coefficients."""

    # Coefficients from the sample NIR TIFF
    COEFFS = (
        -9.8762e-05, 1.647501e-06, -4.299094e-09,
        6.719721e-12, -4.892132e-15, 1.369491e-18,
    )
    CX, CY = 1296.0, 972.0

    def test_at_r_zero(self) -> None:
        v = _correction_matrix(1944, 2592, self.CX, self.CY, self.COEFFS)
        # At the exact optical centre the correction factor must be 1.0
        assert v[972, 1296] == pytest.approx(1.0, abs=1e-5)

    def test_at_corner_approx(self) -> None:
        v = _correction_matrix(1944, 2592, self.CX, self.CY, self.COEFFS)
        # r_corner ≈ sqrt(1296^2 + 972^2) ≈ 1620; computed V ≈ 3.3
        assert v[0, 0] > 1.0

    def test_trivial_all_zero_coefficients(self) -> None:
        """If all k are zero, V(r) == 1.0 everywhere."""
        v = _correction_matrix(10, 10, 5.0, 5.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(v, 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# apply_vignetting
# ---------------------------------------------------------------------------

class TestApplyVignetting:
    def test_output_dtype_is_float32(self, sample_metadata: M3MImageMetadata) -> None:
        img = np.ones((1944, 2592), dtype=np.float32)
        result = apply_vignetting(img, sample_metadata)
        assert result.dtype == np.float32

    def test_uniform_image_equals_correction_matrix(
        self, sample_metadata: M3MImageMetadata
    ) -> None:
        """A uniform image of 1.0 after correction must equal the correction matrix."""
        img = np.ones((1944, 2592), dtype=np.float32)
        result = apply_vignetting(img, sample_metadata)
        expected = compute_vignetting_correction(sample_metadata)
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_zero_image_stays_zero(self, sample_metadata: M3MImageMetadata) -> None:
        img = np.zeros((1944, 2592), dtype=np.float32)
        result = apply_vignetting(img, sample_metadata)
        np.testing.assert_allclose(result, 0.0)

    def test_linearity(self, sample_metadata: M3MImageMetadata) -> None:
        """Doubling the input must double the output (correction is multiplicative)."""
        img = np.random.default_rng(0).random((1944, 2592), dtype=np.float32)  # type: ignore[call-arg]
        r1 = apply_vignetting(img, sample_metadata)
        r2 = apply_vignetting(img * 2, sample_metadata)
        np.testing.assert_allclose(r2, r1 * 2, rtol=1e-5)

    def test_accepts_uint16_input(self, sample_metadata: M3MImageMetadata) -> None:
        """apply_vignetting must handle a uint16 raw image gracefully."""
        img = np.full((1944, 2592), 32768, dtype=np.uint16)
        result = apply_vignetting(img, sample_metadata)
        assert result.dtype == np.float32
        assert result.min() > 0


# ---------------------------------------------------------------------------
# Integration — requires exiftool binary
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestVignetteIntegration:
    def test_real_tiff_center_is_one(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        v = compute_vignetting_correction(md)
        cx = round(md.vignetting_center_x)
        cy = round(md.vignetting_center_y)
        assert v[cy, cx] == pytest.approx(1.0, abs=1e-5)

    def test_real_tiff_corners_brightened(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        v = compute_vignetting_correction(md)
        h, w = v.shape
        assert v[0, 0] > 1.0
        assert v[0, w - 1] > 1.0
        assert v[h - 1, 0] > 1.0
        assert v[h - 1, w - 1] > 1.0
