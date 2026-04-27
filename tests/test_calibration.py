from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import rasterio

from m3m_radcal.calibration import (
    CalibrationMode,
    CalibrationResult,
    _exposure_only_mean,
    _rho_hybrid,
    _rho_panel_only,
    calibrate_image,
)
from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from m3m_radcal.panel import PanelCapture, PanelCertificate
from tests.conftest import SAMPLE_EXIFTOOL_DICT, SAMPLE_NIR_TIFF

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

_SHAPE = (64, 64)
_T0 = datetime(2025, 6, 11, 21, 0, 0, tzinfo=UTC)
_T_IMAGE = datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC)
_T1 = datetime(2025, 6, 11, 23, 0, 0, tzinfo=UTC)
_R_PANEL = 0.53
_CENTER_POLY: list[tuple[int, int]] = [(16, 16), (48, 16), (48, 48), (16, 48)]


def _write_tiff(
    path: Path, fill: int = 15_000, shape: tuple[int, int] = _SHAPE
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full(shape, fill, dtype=np.uint16)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=shape[0], width=shape[1], count=1, dtype="uint16",
    ) as dst:
        dst.write(data, 1)
    return path


def _make_metadata(path: Path, shape: tuple[int, int] = _SHAPE) -> M3MImageMetadata:
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d["EXIF:ImageWidth"] = shape[1]
    d["EXIF:ImageHeight"] = shape[0]
    return _parse_raw(d, path)


def _make_capture(
    path: Path,
    band: str = "NIR",
    mean_rr: float = 0.003,
    t: datetime | None = None,
) -> PanelCapture:
    return PanelCapture(
        image_path=path,
        band=band,
        capture_time=t or _T0,
        roi_polygon=_CENTER_POLY,
        mean_relative_reflectance=mean_rr,
        std_relative_reflectance=0.0001,
        n_pixels_used=512,
    )


def _make_cert(band: str = "NIR", r_panel: float = _R_PANEL) -> PanelCertificate:
    return PanelCertificate(
        panel_serial="SN001",
        calibration_date="2024-01-15",
        reflectance={band: r_panel},
    )


# ---------------------------------------------------------------------------
# CalibrationMode enum
# ---------------------------------------------------------------------------


class TestCalibrationMode:
    def test_values(self) -> None:
        assert CalibrationMode.PANEL_ONLY.value == "panel-only"
        assert CalibrationMode.DLS_ONLY.value == "dls-only"
        assert CalibrationMode.HYBRID.value == "hybrid"

    def test_is_str(self) -> None:
        assert CalibrationMode.HYBRID == "hybrid"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestValidation:
    def _patch_and_call(self, tmp_path: Path, **kwargs: object) -> None:
        src = _write_tiff(tmp_path / "src.TIF")
        md = _make_metadata(src)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                calibrate_image(
                    src, tmp_path / "out.TIF",
                    CalibrationMode.HYBRID,
                    **kwargs,  # type: ignore[arg-type]
                )

    def test_hybrid_missing_cert_raises(self, tmp_path: Path) -> None:
        with pytest.raises(CalibrationError, match="panel_certificate"):
            self._patch_and_call(tmp_path, panel_certificate=None)

    def test_hybrid_missing_pre_raises(self, tmp_path: Path) -> None:
        cert = _make_cert()
        with pytest.raises(CalibrationError, match="panel_pre"):
            self._patch_and_call(tmp_path, panel_certificate=cert, panel_pre=None)

    def test_hybrid_missing_post_raises(self, tmp_path: Path) -> None:
        cert = _make_cert()
        pre = _make_capture(tmp_path / "pre.TIF", t=_T0)
        with pytest.raises(CalibrationError, match="panel_post"):
            self._patch_and_call(
                tmp_path, panel_certificate=cert, panel_pre=pre, panel_post=None
            )

    def test_band_mismatch_raises(self, tmp_path: Path) -> None:
        src = _write_tiff(tmp_path / "src.TIF")
        md = _make_metadata(src)
        cert = _make_cert("NIR")
        pre = _make_capture(tmp_path / "pre.TIF", band="Green", t=_T0)
        post = _make_capture(tmp_path / "post.TIF", band="NIR", t=_T1)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                with pytest.raises(CalibrationError, match="band"):
                    calibrate_image(
                        src, tmp_path / "out.TIF",
                        CalibrationMode.HYBRID,
                        panel_certificate=cert,
                        panel_pre=pre,
                        panel_post=post,
                    )

    def test_image_band_mismatch_raises(self, tmp_path: Path) -> None:
        src = _write_tiff(tmp_path / "src.TIF")
        md = _make_metadata(src)  # band_name = "NIR"
        cert = _make_cert("Green")
        pre = _make_capture(tmp_path / "pre.TIF", band="Green", t=_T0)
        post = _make_capture(tmp_path / "post.TIF", band="Green", t=_T1)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                with pytest.raises(CalibrationError, match="band"):
                    calibrate_image(
                        src, tmp_path / "out.TIF",
                        CalibrationMode.HYBRID,
                        panel_certificate=cert,
                        panel_pre=pre,
                        panel_post=post,
                    )

    def test_dls_only_no_panel_ok(self, tmp_path: Path) -> None:
        src = _write_tiff(tmp_path / "src.TIF")
        md = _make_metadata(src)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                result = calibrate_image(
                    src, tmp_path / "out.TIF", CalibrationMode.DLS_ONLY
                )
        assert result.success


# ---------------------------------------------------------------------------
# CalibrationResult fields
# ---------------------------------------------------------------------------


class TestCalibrationResult:
    def _run(
        self, tmp_path: Path, mode: CalibrationMode = CalibrationMode.DLS_ONLY
    ) -> CalibrationResult:
        src = _write_tiff(tmp_path / "src.TIF")
        md = _make_metadata(src)
        cert = _make_cert()
        pre = _make_capture(tmp_path / "pre.TIF", t=_T0)
        post = _make_capture(tmp_path / "post.TIF", t=_T1)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                with patch(
                    "m3m_radcal.calibration._exposure_only_mean", return_value=0.003
                ):
                    return calibrate_image(
                        src, tmp_path / "out.TIF", mode,
                        panel_certificate=cert,
                        panel_pre=pre,
                        panel_post=post,
                    )

    def test_success_is_true(self, tmp_path: Path) -> None:
        assert self._run(tmp_path).success

    def test_band_from_metadata(self, tmp_path: Path) -> None:
        assert self._run(tmp_path).band == "NIR"

    def test_mode_stored(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, CalibrationMode.DLS_ONLY)
        assert result.mode is CalibrationMode.DLS_ONLY

    def test_rho_one_for_dls_only(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, CalibrationMode.DLS_ONLY)
        assert result.rho_used == pytest.approx(1.0)

    def test_rho_nonzero_for_hybrid(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, CalibrationMode.HYBRID)
        assert result.rho_used > 0

    def test_mean_reflectance_positive(self, tmp_path: Path) -> None:
        assert self._run(tmp_path).mean_reflectance > 0

    def test_input_output_paths_stored(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        assert result.input_path == tmp_path / "src.TIF"
        assert result.output_path == tmp_path / "out.TIF"

    def test_attitude_suspect_flag(self, tmp_path: Path) -> None:
        src = _write_tiff(tmp_path / "src.TIF")
        d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        d["EXIF:ImageWidth"] = _SHAPE[1]
        d["EXIF:ImageHeight"] = _SHAPE[0]
        d["XMP:SunSensorRoll"] = 20.0   # above 15° roll threshold
        md = _parse_raw(d, src)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with patch("m3m_radcal.calibration.write_calibrated_image"):
                result = calibrate_image(
                    src, tmp_path / "out.TIF", CalibrationMode.DLS_ONLY
                )
        assert result.attitude_suspect is True

    def test_normal_attitude_not_suspect(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        # SAMPLE_EXIFTOOL_DICT has roll=-4.9 and pitch=15.5, both within thresholds
        assert result.attitude_suspect is False


# ---------------------------------------------------------------------------
# _rho_hybrid
# ---------------------------------------------------------------------------


class TestRhoHybrid:
    def test_midpoint_rho(self, tmp_path: Path) -> None:
        # mean_rr=0.003 → rho = 0.53/0.003 ≈ 176.7
        pre = _make_capture(tmp_path / "pre.TIF", mean_rr=0.003, t=_T0)
        post = _make_capture(tmp_path / "post.TIF", mean_rr=0.003, t=_T1)
        cert = _make_cert()
        t_mid = _T0 + timedelta(minutes=30)
        rho = _rho_hybrid(pre, post, cert, t_mid)
        expected = _R_PANEL / 0.003
        assert rho == pytest.approx(expected, rel=1e-5)

    def test_interpolates_between_pre_post(self, tmp_path: Path) -> None:
        pre = _make_capture(tmp_path / "pre.TIF", mean_rr=0.002, t=_T0)
        post = _make_capture(tmp_path / "post.TIF", mean_rr=0.004, t=_T1)
        cert = _make_cert()
        # _T1 - _T0 = 2 hours; midpoint is +1 hour = _T_IMAGE
        rho = _rho_hybrid(pre, post, cert, _T_IMAGE)
        rho_pre = _R_PANEL / 0.002
        rho_post = _R_PANEL / 0.004
        assert rho == pytest.approx((rho_pre + rho_post) / 2, rel=1e-5)


# ---------------------------------------------------------------------------
# _rho_panel_only
# ---------------------------------------------------------------------------


class TestRhoPanelOnly:
    def test_uses_exposure_only_mean(self, tmp_path: Path) -> None:
        pre = _make_capture(tmp_path / "pre.TIF", t=_T0)
        post = _make_capture(tmp_path / "post.TIF", t=_T1)
        cert = _make_cert()
        exposure_mean = 0.005
        with patch(
            "m3m_radcal.calibration._exposure_only_mean", return_value=exposure_mean
        ):
            rho = _rho_panel_only(pre, post, cert, _T_IMAGE)
        assert rho == pytest.approx(_R_PANEL / exposure_mean, rel=1e-5)

    def test_missing_band_raises(self, tmp_path: Path) -> None:
        pre = _make_capture(tmp_path / "pre.TIF", band="NIR", t=_T0)
        post = _make_capture(tmp_path / "post.TIF", band="NIR", t=_T1)
        cert = PanelCertificate("SN001", "2024-01-15", {"Green": 0.485})
        with patch("m3m_radcal.calibration._exposure_only_mean", return_value=0.005):
            with pytest.raises(CalibrationError, match="NIR"):
                _rho_panel_only(pre, post, cert, _T_IMAGE)


# ---------------------------------------------------------------------------
# _exposure_only_mean
# ---------------------------------------------------------------------------


class TestExposureOnlyMean:
    def test_returns_positive_float(self, tmp_path: Path) -> None:
        tiff = _write_tiff(tmp_path / "panel.TIF", fill=15_000)
        md = _make_metadata(tiff)
        capture = _make_capture(tiff)
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            result = _exposure_only_mean(capture)
        assert isinstance(result, float)
        assert result > 0

    def test_higher_fill_gives_higher_mean(self, tmp_path: Path) -> None:
        lo_tiff = _write_tiff(tmp_path / "lo.TIF", fill=5_000)
        hi_tiff = _write_tiff(tmp_path / "hi.TIF", fill=30_000)
        lo_cap = _make_capture(lo_tiff)
        hi_cap = _make_capture(hi_tiff)
        lo_md = _make_metadata(lo_tiff)
        hi_md = _make_metadata(hi_tiff)
        with patch("m3m_radcal.calibration.read_metadata", side_effect=[lo_md, hi_md]):
            lo = _exposure_only_mean(lo_cap)
            hi = _exposure_only_mean(hi_cap)
        assert hi > lo

    def test_empty_roi_raises(self, tmp_path: Path) -> None:
        tiff = _write_tiff(tmp_path / "panel.TIF")
        md = _make_metadata(tiff)
        out_of_bounds: list[tuple[int, int]] = [
            (1000, 1000), (1010, 1000), (1010, 1010),
        ]
        cap = PanelCapture(
            image_path=tiff,
            band="NIR",
            capture_time=_T0,
            roi_polygon=out_of_bounds,
            mean_relative_reflectance=0.003,
            std_relative_reflectance=0.0001,
            n_pixels_used=0,
        )
        with patch("m3m_radcal.calibration.read_metadata", return_value=md):
            with pytest.raises(CalibrationError, match="no pixels"):
                _exposure_only_mean(cap)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestCalibrationIntegration:
    def _panel_capture(self, t: datetime) -> PanelCapture:
        """Build a PanelCapture from the real sample NIR TIFF using a center ROI."""
        from m3m_radcal.panel import extract_panel_roi

        w, h = 2592, 1944
        poly: list[tuple[int, int]] = [
            (w // 4, h // 4), (3 * w // 4, h // 4),
            (3 * w // 4, 3 * h // 4), (w // 4, 3 * h // 4),
        ]
        cap = extract_panel_roi(SAMPLE_NIR_TIFF, roi_polygon=poly)
        # Return a copy with the requested capture time
        return PanelCapture(
            image_path=cap.image_path,
            band=cap.band,
            capture_time=t,
            roi_polygon=cap.roi_polygon,
            mean_relative_reflectance=cap.mean_relative_reflectance,
            std_relative_reflectance=cap.std_relative_reflectance,
            n_pixels_used=cap.n_pixels_used,
        )

    def test_dls_only(self, tmp_path: Path, sample_nir_tiff: Path) -> None:
        result = calibrate_image(
            sample_nir_tiff,
            tmp_path / "out_REFL.TIF",
            CalibrationMode.DLS_ONLY,
        )
        assert result.success
        assert result.rho_used == pytest.approx(1.0)
        assert 0.0 < result.mean_reflectance < 0.5

    def test_hybrid(self, tmp_path: Path, sample_nir_tiff: Path) -> None:
        cert = PanelCertificate("TEST", "2024-01-01", {"NIR": 0.53})
        pre = self._panel_capture(_T0)
        post = self._panel_capture(_T1)
        result = calibrate_image(
            sample_nir_tiff,
            tmp_path / "out_REFL.TIF",
            CalibrationMode.HYBRID,
            panel_certificate=cert,
            panel_pre=pre,
            panel_post=post,
        )
        assert result.success
        assert result.rho_used > 0
        # Absolute reflectance for agricultural NIR: typically 0.2-0.8
        assert 0.0 < result.mean_reflectance < 2.0

    def test_panel_only(self, tmp_path: Path, sample_nir_tiff: Path) -> None:
        cert = PanelCertificate("TEST", "2024-01-01", {"NIR": 0.53})
        pre = self._panel_capture(_T0)
        post = self._panel_capture(_T1)
        result = calibrate_image(
            sample_nir_tiff,
            tmp_path / "out_REFL.TIF",
            CalibrationMode.PANEL_ONLY,
            panel_certificate=cert,
            panel_pre=pre,
            panel_post=post,
        )
        assert result.success
        assert result.rho_used > 0
