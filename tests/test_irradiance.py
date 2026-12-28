from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from m3m_radcal.irradiance import is_attitude_suspect, normalize_by_irradiance
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from tests.conftest import SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF

# ---------------------------------------------------------------------------
# Sample metadata
# From INF-C NIR (nadir).TIF:
#   SensorGainAdjustment = 0.809563, Irradiance = 10481.659
#   SunSensorRoll = -4.9°, SunSensorPitch = 15.5°
# ---------------------------------------------------------------------------

_MD: M3MImageMetadata = _parse_raw(SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF)

_P_CAM = 0.809563
_IRRADIANCE = 10481.659


def _make_metadata(**overrides: object) -> M3MImageMetadata:
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d.update(overrides)
    return _parse_raw(d, SAMPLE_NIR_TIFF)


# ---------------------------------------------------------------------------
# normalize_by_irradiance
# ---------------------------------------------------------------------------

class TestNormalizeByIrradiance:
    def test_output_dtype_is_float32(self) -> None:
        img = np.ones((4, 4), dtype=np.float32) * 50.0
        result = normalize_by_irradiance(img, _MD)
        assert result.dtype == np.float32

    def test_output_shape_preserved(self) -> None:
        img = np.ones((1944, 2592), dtype=np.float32)
        result = normalize_by_irradiance(img, _MD)
        assert result.shape == (1944, 2592)

    def test_known_value(self) -> None:
        """Single-pixel input with known radiance → hand-computable output."""
        radiance = 33.0
        img = np.array([[radiance]], dtype=np.float32)
        result = normalize_by_irradiance(img, _MD)
        expected = radiance * _P_CAM / _IRRADIANCE
        assert result[0, 0] == pytest.approx(expected, rel=1e-5)

    def test_linearity(self) -> None:
        """Doubling radiance must double relative reflectance."""
        img1 = np.array([[10.0]], dtype=np.float32)
        img2 = np.array([[20.0]], dtype=np.float32)
        r1 = normalize_by_irradiance(img1, _MD)
        r2 = normalize_by_irradiance(img2, _MD)
        assert r2[0, 0] == pytest.approx(r1[0, 0] * 2, rel=1e-5)

    def test_zero_input_stays_zero(self) -> None:
        img = np.zeros((10, 10), dtype=np.float32)
        result = normalize_by_irradiance(img, _MD)
        np.testing.assert_allclose(result, 0.0)

    def test_accepts_float64_input(self) -> None:
        img = np.ones((4, 4), dtype=np.float64) * 50.0
        result = normalize_by_irradiance(img, _MD)
        assert result.dtype == np.float32

    def test_higher_irradiance_lowers_output(self) -> None:
        """Higher irradiance should reduce relative reflectance for same radiance."""
        bright_md = _make_metadata(**{"XMP:Irradiance": 20000.0})
        img = np.ones((4, 4), dtype=np.float32) * 50.0
        r_normal = normalize_by_irradiance(img, _MD)
        r_bright = normalize_by_irradiance(img, bright_md)
        assert r_bright.mean() < r_normal.mean()

    def test_typical_relative_reflectance_scale(self) -> None:
        """After full pipeline (radiance ≈ 33 for typical NIR), relative reflectance
        should be in the ~0.001–0.1 range, matching spec's stated 0.0001–0.01
        roughly (exact value depends on SensorGainAdjustment and irradiance).
        """
        typical_radiance = 33.0
        img = np.array([[typical_radiance]], dtype=np.float32)
        result = normalize_by_irradiance(img, _MD)
        # 33 × 0.809563 / 10481.659 ≈ 0.00255
        assert 0.0001 < result[0, 0] < 0.1


# ---------------------------------------------------------------------------
# is_attitude_suspect
# ---------------------------------------------------------------------------

class TestIsAttitudeSuspect:
    def test_level_flight_not_suspect(self) -> None:
        md = _make_metadata(**{
            "XMP:SunSensorRoll": 0.0,
            "XMP:SunSensorPitch": 0.0,
        })
        assert not is_attitude_suspect(md)

    def test_roll_over_threshold_is_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 16.0, "XMP:SunSensorPitch": 0.0})
        assert is_attitude_suspect(md)

    def test_negative_roll_over_threshold_is_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": -16.0, "XMP:SunSensorPitch": 0.0})
        assert is_attitude_suspect(md)

    def test_pitch_over_pitch_threshold_is_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 0.0, "XMP:SunSensorPitch": 21.0})
        assert is_attitude_suspect(md)

    def test_pitch_at_roll_threshold_not_suspect(self) -> None:
        """Pitch=16° is under the 20° pitch threshold; only exceeds the roll limit."""
        md = _make_metadata(**{"XMP:SunSensorRoll": 0.0, "XMP:SunSensorPitch": 16.0})
        assert not is_attitude_suspect(md)

    def test_exactly_at_thresholds_not_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 15.0, "XMP:SunSensorPitch": 20.0})
        assert not is_attitude_suspect(md)

    def test_just_over_roll_threshold_is_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 15.01, "XMP:SunSensorPitch": 0.0})
        assert is_attitude_suspect(md)

    def test_just_over_pitch_threshold_is_suspect(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 0.0, "XMP:SunSensorPitch": 20.01})
        assert is_attitude_suspect(md)

    def test_custom_roll_threshold(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 20.0, "XMP:SunSensorPitch": 0.0})
        assert is_attitude_suspect(md, roll_threshold_deg=10.0)
        assert not is_attitude_suspect(md, roll_threshold_deg=25.0)

    def test_custom_pitch_threshold(self) -> None:
        md = _make_metadata(**{"XMP:SunSensorRoll": 0.0, "XMP:SunSensorPitch": 25.0})
        assert is_attitude_suspect(md, pitch_threshold_deg=20.0)
        assert not is_attitude_suspect(md, pitch_threshold_deg=30.0)

    def test_sample_tiff_attitude(self) -> None:
        """Sample TIFF: SunSensorRoll=-4.9°, SunSensorPitch=15.5°.
        Both within defaults (roll<15°, pitch<20°) → not suspect.
        """
        assert not is_attitude_suspect(_MD)
        # Still clear if we tighten roll threshold above 4.9°
        assert not is_attitude_suspect(_MD, roll_threshold_deg=10.0)
        # Flagged if pitch threshold drops below 15.5°
        assert is_attitude_suspect(_MD, pitch_threshold_deg=15.0)

    def test_both_components_checked(self) -> None:
        """Suspect if EITHER roll or pitch exceeds its threshold."""
        # Only roll bad (>15°)
        md_roll = _make_metadata(**{
            "XMP:SunSensorRoll": 20.0, "XMP:SunSensorPitch": 0.0,
        })
        assert is_attitude_suspect(md_roll)
        # Only pitch bad (>20°)
        md_pitch = _make_metadata(**{
            "XMP:SunSensorRoll": 0.0, "XMP:SunSensorPitch": 25.0,
        })
        assert is_attitude_suspect(md_pitch)
        # Both fine
        md_ok = _make_metadata(**{"XMP:SunSensorRoll": 5.0, "XMP:SunSensorPitch": 10.0})
        assert not is_attitude_suspect(md_ok)


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestIrradianceIntegration:
    def test_full_pipeline_relative_reflectance(self, sample_nir_tiff: Path) -> None:
        """Run exposure + irradiance normalisation on the real TIFF.

        NIR relative reflectance over a typical agricultural scene should be
        in the 0.001–0.05 range (absolute reflectance ≈ 0.4–0.6 for vegetation,
        divided by irradiance-normalisation gives relative values ~1000× smaller).
        """
        import rasterio

        from m3m_radcal.exposure import normalize_to_radiance
        from m3m_radcal.metadata import read_metadata

        md = read_metadata(sample_nir_tiff)
        with rasterio.open(sample_nir_tiff) as src:
            raw = src.read(1)

        radiance = normalize_to_radiance(raw, md)
        rel_refl = normalize_by_irradiance(radiance, md)

        assert rel_refl.dtype == np.float32
        assert rel_refl.min() >= 0.0
        # Mean relative reflectance before panel correction
        mean_val = float(rel_refl.mean())
        assert 0.0001 < mean_val < 0.1, (
            f"Unexpected mean relative reflectance: {mean_val:.6f}"
        )
