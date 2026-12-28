from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from m3m_radcal.exceptions import MetadataError
from m3m_radcal.metadata import (
    M3MImageMetadata,
    _parse_utc_at_exposure,
    _parse_vignetting_data,
    read_metadata,
    read_metadata_batch_lenient,
)
from tests.conftest import SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_et_mock(metadata_dict: dict[str, Any]) -> MagicMock:
    """Return a mock ExifToolHelper whose get_metadata() yields one dict."""
    mock_et = MagicMock()
    mock_et.__enter__ = MagicMock(return_value=mock_et)
    mock_et.__exit__ = MagicMock(return_value=False)
    mock_et.get_metadata = MagicMock(return_value=[metadata_dict])
    return mock_et


def _patched_read(
    metadata_dict: dict[str, Any], path: Path | None = None
) -> M3MImageMetadata:
    """Call read_metadata() with exiftool mocked to return metadata_dict."""
    target_path = path or SAMPLE_NIR_TIFF
    mock_et = _make_et_mock(metadata_dict)
    with patch("m3m_radcal.metadata.exiftool.ExifToolHelper", return_value=mock_et):
        # Bypass file-exists check by patching Path.exists
        with patch.object(Path, "exists", return_value=True):
            return read_metadata(target_path)


# ---------------------------------------------------------------------------
# _parse_vignetting_data
# ---------------------------------------------------------------------------

class TestParseVignettingData:
    def test_comma_separated_string(self) -> None:
        raw = (
            "-0.000098762, 1.647501e-06, -4.299094e-09, "
            "6.719721e-12, -4.892132e-15, 1.369491e-18"
        )
        result = _parse_vignetting_data(raw)
        assert len(result) == 6
        assert all(isinstance(v, float) for v in result)
        assert result[0] == pytest.approx(-9.8762e-05, rel=1e-4)

    def test_list_input(self) -> None:
        values = [
            -9.876178e-05, 1.647501e-06, -4.299094e-09,
            6.719721e-12, -4.892132e-15, 1.369491e-18,
        ]
        result = _parse_vignetting_data(values)
        assert len(result) == 6
        assert result == tuple(values)

    def test_wrong_count_raises(self) -> None:
        with pytest.raises(MetadataError, match="6 coefficients"):
            _parse_vignetting_data("1.0, 2.0, 3.0")

    def test_non_numeric_raises(self) -> None:
        with pytest.raises(MetadataError, match="Non-numeric"):
            _parse_vignetting_data("1.0, 2.0, abc, 4.0, 5.0, 6.0")


# ---------------------------------------------------------------------------
# _parse_utc_at_exposure
# ---------------------------------------------------------------------------

class TestParseUtcAtExposure:
    def test_parses_exiftool_format(self) -> None:
        # exiftool -G1 reformats UTCAtExposure to "YYYY:MM:DD HH:MM:SS.ffffff"
        dt = _parse_utc_at_exposure("2025:06:11 22:00:46.781925")
        assert dt.year == 2025
        assert dt.month == 6
        assert dt.day == 11
        assert dt.hour == 22
        assert dt.microsecond == 781925

    def test_parses_iso_string(self) -> None:
        # Also accept the raw ISO format in case exiftool ever returns it directly
        dt = _parse_utc_at_exposure("2025-06-11T22:00:46.781925")
        assert dt.year == 2025
        assert dt.microsecond == 781925

    def test_result_is_utc(self) -> None:
        dt = _parse_utc_at_exposure("2025:06:11 22:00:46.781925")
        assert dt.tzinfo == UTC

    def test_already_aware_preserved(self) -> None:
        dt = _parse_utc_at_exposure("2025-06-11T22:00:46+00:00")
        assert dt.tzinfo is not None

    def test_malformed_raises(self) -> None:
        with pytest.raises(MetadataError, match="Cannot parse UTCAtExposure"):
            _parse_utc_at_exposure("not-a-date")


# ---------------------------------------------------------------------------
# read_metadata — unit tests with mocked exiftool
# ---------------------------------------------------------------------------

class TestReadMetadataUnit:
    def test_happy_path_returns_dataclass(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert isinstance(md, M3MImageMetadata)

    def test_all_fields_correct_types(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert isinstance(md.capture_uuid, str)
        assert isinstance(md.band_name, str)
        assert isinstance(md.sensor_index, int)
        assert isinstance(md.central_wavelength_nm, int)
        assert isinstance(md.bandwidth_fwhm_nm, int)
        assert isinstance(md.utc_at_exposure, datetime)
        assert isinstance(md.gps_lat, float)
        assert isinstance(md.gps_lon, float)
        assert isinstance(md.gps_altitude_m, float)
        assert isinstance(md.relative_altitude_m, float)
        assert isinstance(md.rtk_flag, (int, type(None)))
        assert isinstance(md.bits_per_sample, int)
        assert isinstance(md.black_level, int)
        assert isinstance(md.sensor_gain, float)
        assert isinstance(md.sensor_gain_adjustment, float)
        assert isinstance(md.exposure_time_us, int)
        assert isinstance(md.irradiance, float)
        assert isinstance(md.vignetting_coefficients, tuple)
        assert isinstance(md.width, int)
        assert isinstance(md.height, int)

    def test_field_values_match_sample(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert md.band_name == "NIR"
        assert md.sensor_index == 4
        assert md.central_wavelength_nm == 860
        assert md.bandwidth_fwhm_nm == 26
        assert md.gps_lat == pytest.approx(53.511824198)
        assert md.gps_lon == pytest.approx(-112.100223301)
        assert md.rtk_flag == 16
        assert md.black_level == 3200
        assert md.bits_per_sample == 16
        assert md.exposure_time_us == 1953
        assert md.irradiance == pytest.approx(10481.659)
        assert md.sensor_gain == pytest.approx(1.310)
        assert md.sensor_gain_adjustment == pytest.approx(0.809563)
        assert md.vignetting_center_x == pytest.approx(1296.0)
        assert md.vignetting_center_y == pytest.approx(972.0)
        assert md.width == 2592
        assert md.height == 1944

    def test_vignetting_coefficients_length_6(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert len(md.vignetting_coefficients) == 6

    def test_vignetting_coefficients_all_floats(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert all(isinstance(v, float) for v in md.vignetting_coefficients)

    def test_utc_at_exposure_is_utc(self) -> None:
        md = _patched_read(SAMPLE_EXIFTOOL_DICT)
        assert md.utc_at_exposure.tzinfo == UTC

    def test_exposure_time_from_xmp_not_exif(self) -> None:
        """XMP:ExposureTime (us) must be used, not EXIF:ExposureTime (s).

        SAMPLE_EXIFTOOL_DICT already contains both fields with the correct values.
        This test verifies the parsed result uses the XMP microsecond value.
        """
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        d["EXIF:ExposureTime"] = 0.002   # seconds — same as real TIFF, must be ignored
        d["XMP:ExposureTime"] = 1953     # microseconds — must be used
        md = _patched_read(d)
        assert md.exposure_time_us == 1953

    def test_wrong_drone_model_raises(self) -> None:
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        d["XMP:DroneModel"] = "M30"
        with pytest.raises(MetadataError, match="DroneModel"):
            _patched_read(d)

    def test_missing_rtk_flag_returns_none(self) -> None:
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        del d["XMP:RtkFlag"]
        md = _patched_read(d)
        assert md.rtk_flag is None

    def test_missing_required_field_raises(self) -> None:
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        del d["XMP:Irradiance"]
        with pytest.raises(MetadataError, match="irradiance"):
            _patched_read(d)

    def test_missing_exposure_time_raises(self) -> None:
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        del d["XMP:ExposureTime"]
        with pytest.raises(MetadataError, match="exposure_time_us"):
            _patched_read(d)

    def test_file_not_found_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            read_metadata(Path("nonexistent_file.TIF"))

    def test_non_m3m_tiff_raises(self) -> None:
        """A TIFF with no drone model at all should raise MetadataError."""
        d: dict[str, Any] = {
            "SourceFile": "some_other.TIF",
            # no DroneModel field
        }
        with pytest.raises(MetadataError, match="DroneModel"):
            _patched_read(d, path=Path("some_other.TIF"))


# ---------------------------------------------------------------------------
# read_metadata_batch_lenient — unit tests with mocked exiftool
# ---------------------------------------------------------------------------

def _patched_batch(
    dicts: list[dict[str, Any]], paths: list[Path]
) -> tuple[list[M3MImageMetadata], list[tuple[Path, str]]]:
    """Call read_metadata_batch_lenient() with exiftool mocked."""
    mock_et = MagicMock()
    mock_et.__enter__ = MagicMock(return_value=mock_et)
    mock_et.__exit__ = MagicMock(return_value=False)
    mock_et.get_metadata = MagicMock(return_value=dicts)
    with patch("m3m_radcal.metadata.exiftool.ExifToolHelper", return_value=mock_et):
        with patch.object(Path, "exists", return_value=True):
            return read_metadata_batch_lenient(paths)


class TestReadMetadataBatchLenient:
    def test_empty_input(self) -> None:
        assert read_metadata_batch_lenient([]) == ([], [])

    def test_all_valid(self) -> None:
        parsed, failures = _patched_batch(
            [SAMPLE_EXIFTOOL_DICT], [SAMPLE_NIR_TIFF]
        )
        assert len(parsed) == 1
        assert failures == []
        assert parsed[0].band_name == "NIR"

    def test_bad_file_skipped_not_raised(self) -> None:
        """A non-M3M file must be reported as a failure, not abort the batch."""
        bad = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        bad["XMP:DroneModel"] = "M30"
        bad["SourceFile"] = "bad.TIF"
        parsed, failures = _patched_batch(
            [SAMPLE_EXIFTOOL_DICT, bad],
            [SAMPLE_NIR_TIFF, Path("bad.TIF")],
        )
        assert len(parsed) == 1
        assert len(failures) == 1
        assert failures[0][0] == Path("bad.TIF")
        assert "DroneModel" in failures[0][1]

    def test_missing_field_skipped_not_raised(self) -> None:
        bad = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        del bad["XMP:Irradiance"]
        bad["SourceFile"] = "bad.TIF"
        parsed, failures = _patched_batch(
            [SAMPLE_EXIFTOOL_DICT, bad],
            [SAMPLE_NIR_TIFF, Path("bad.TIF")],
        )
        assert len(parsed) == 1
        assert len(failures) == 1
        assert "irradiance" in failures[0][1]

    def test_missing_file_reported(self) -> None:
        parsed, failures = read_metadata_batch_lenient([Path("nonexistent.TIF")])
        assert parsed == []
        assert failures == [(Path("nonexistent.TIF"), "file not found")]


# ---------------------------------------------------------------------------
# Integration tests — require real sample TIFF and exiftool binary
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestReadMetadataIntegration:
    def test_parses_real_nir_tiff(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        assert isinstance(md, M3MImageMetadata)
        assert md.band_name == "NIR"
        assert md.sensor_index == 4
        assert md.central_wavelength_nm == 860
        assert md.bandwidth_fwhm_nm == 26

    def test_real_tiff_radiometric_fields(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        assert md.bits_per_sample == 16
        assert md.black_level == 3200
        assert md.exposure_time_us == 1953
        assert md.irradiance == pytest.approx(10481.659, rel=1e-3)
        assert md.sensor_gain == pytest.approx(1.310, rel=1e-3)

    def test_real_tiff_vignetting(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        assert len(md.vignetting_coefficients) == 6
        assert all(isinstance(v, float) for v in md.vignetting_coefficients)

    def test_real_tiff_dimensions(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        assert md.width == 2592
        assert md.height == 1944

    def test_real_tiff_gps(self, sample_nir_tiff: Path) -> None:
        from m3m_radcal.metadata import read_metadata
        md = read_metadata(sample_nir_tiff)
        # Located in Alberta, Canada
        assert 52 < md.gps_lat < 55
        assert -115 < md.gps_lon < -110
