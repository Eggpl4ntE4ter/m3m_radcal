from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rasterio
import yaml

from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from m3m_radcal.panel import (
    _TARGET_TEMPLATE,
    PanelCapture,
    PanelCertificate,
    _aruco_roi,
    _load_sidecar,
    _mad_filter,
    _polygon_mask,
    _save_sidecar,
    _sidecar_path,
    compute_rho,
    extract_panel_roi,
)
from tests.conftest import SAMPLE_EXIFTOOL_DICT

# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

_SHAPE = (64, 64)
_FULL_POLYGON: list[tuple[int, int]] = [(0, 0), (63, 0), (63, 63), (0, 63)]
_CENTER_POLYGON: list[tuple[int, int]] = [(16, 16), (48, 16), (48, 48), (16, 48)]


def _write_tiff(
    path: Path, fill: int = 15_000, shape: tuple[int, int] = _SHAPE
) -> Path:
    data = np.full(shape, fill, dtype=np.uint16)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=shape[0], width=shape[1], count=1, dtype="uint16",
    ) as dst:
        dst.write(data, 1)
    return path


def _make_metadata(
    source_path: Path, shape: tuple[int, int] = _SHAPE
) -> M3MImageMetadata:
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d["EXIF:ImageWidth"] = shape[1]
    d["EXIF:ImageHeight"] = shape[0]
    return _parse_raw(d, source_path)


def _make_capture(
    path: Path,
    band: str = "NIR",
    mean_rr: float = 0.5,
) -> PanelCapture:
    return PanelCapture(
        image_path=path,
        band=band,
        capture_time=datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC),
        roi_polygon=_CENTER_POLYGON,
        mean_relative_reflectance=mean_rr,
        std_relative_reflectance=0.01,
        n_pixels_used=500,
    )


# ---------------------------------------------------------------------------
# PanelCertificate.from_yaml
# ---------------------------------------------------------------------------


class TestPanelCertificateFromYaml:
    def _write_yaml(self, path: Path, data: dict[str, object]) -> Path:
        path.write_text(yaml.dump(data))
        return path

    def test_loads_valid_yaml(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "panel_serial": "SN001",
            "calibration_date": "2024-01-15",
            "reflectance": {"Green": 0.485, "Red": 0.485, "NIR": 0.530},
        })
        cert = PanelCertificate.from_yaml(f)
        assert cert.panel_serial == "SN001"
        assert cert.calibration_date == "2024-01-15"
        assert cert.reflectance["NIR"] == pytest.approx(0.530)

    def test_all_reflectance_values_are_float(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "panel_serial": "SN001",
            "calibration_date": "2024-01-15",
            "reflectance": {"Green": "0.485", "NIR": "0.530"},
        })
        cert = PanelCertificate.from_yaml(f)
        assert isinstance(cert.reflectance["Green"], float)

    def test_missing_panel_serial_raises(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "calibration_date": "2024-01-15",
            "reflectance": {"NIR": 0.53},
        })
        with pytest.raises(CalibrationError, match="panel_serial"):
            PanelCertificate.from_yaml(f)

    def test_missing_reflectance_raises(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "panel_serial": "SN001",
            "calibration_date": "2024-01-15",
        })
        with pytest.raises(CalibrationError, match="reflectance"):
            PanelCertificate.from_yaml(f)

    def test_invalid_reflectance_value_raises(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "panel_serial": "SN001",
            "calibration_date": "2024-01-15",
            "reflectance": {"NIR": "not-a-number"},
        })
        with pytest.raises(CalibrationError):
            PanelCertificate.from_yaml(f)

    def test_extra_yaml_keys_ignored(self, tmp_path: Path) -> None:
        f = self._write_yaml(tmp_path / "cert.yaml", {
            "panel_serial": "SN001",
            "calibration_date": "2024-01-15",
            "manufacturer": "Sentera",
            "max_age_years": 2,
            "reflectance": {"NIR": 0.53},
        })
        cert = PanelCertificate.from_yaml(f)
        assert cert.panel_serial == "SN001"


# ---------------------------------------------------------------------------
# compute_rho
# ---------------------------------------------------------------------------


class TestComputeRho:
    def _cert(self, band: str = "NIR", r_panel: float = 0.53) -> PanelCertificate:
        return PanelCertificate(
            panel_serial="SN001",
            calibration_date="2024-01-15",
            reflectance={band: r_panel},
        )

    def test_known_value(self, tmp_path: Path) -> None:
        capture = _make_capture(tmp_path / "p.TIF", band="NIR", mean_rr=0.5)
        rho = compute_rho(capture, self._cert("NIR", 0.53))
        assert rho == pytest.approx(0.53 / 0.5)

    def test_rho_is_float(self, tmp_path: Path) -> None:
        capture = _make_capture(tmp_path / "p.TIF")
        assert isinstance(compute_rho(capture, self._cert()), float)

    def test_higher_panel_reflectance_gives_higher_rho(self, tmp_path: Path) -> None:
        capture = _make_capture(tmp_path / "p.TIF", mean_rr=0.5)
        rho_lo = compute_rho(capture, self._cert("NIR", 0.40))
        rho_hi = compute_rho(capture, self._cert("NIR", 0.60))
        assert rho_hi > rho_lo

    def test_missing_band_raises(self, tmp_path: Path) -> None:
        capture = _make_capture(tmp_path / "p.TIF", band="NIR")
        cert = PanelCertificate("SN001", "2024-01-15", {"Green": 0.485})
        with pytest.raises(CalibrationError, match="NIR"):
            compute_rho(capture, cert)


# ---------------------------------------------------------------------------
# _polygon_mask
# ---------------------------------------------------------------------------


class TestPolygonMask:
    def test_full_image_polygon(self) -> None:
        mask = _polygon_mask((10, 10), [(0, 0), (9, 0), (9, 9), (0, 9)])
        assert mask.shape == (10, 10)
        assert mask.sum() > 0

    def test_center_polygon_excludes_corners(self) -> None:
        mask = _polygon_mask((10, 10), [(3, 3), (7, 3), (7, 7), (3, 7)])
        assert not mask[0, 0]   # top-left corner excluded
        assert not mask[9, 9]   # bottom-right corner excluded
        assert mask[5, 5]       # center included

    def test_mask_shape_matches_input(self) -> None:
        mask = _polygon_mask((32, 48), [(5, 5), (40, 5), (40, 25), (5, 25)])
        assert mask.shape == (32, 48)

    def test_mask_dtype_is_bool(self) -> None:
        mask = _polygon_mask((8, 8), [(1, 1), (6, 1), (6, 6), (1, 6)])
        assert mask.dtype == bool


# ---------------------------------------------------------------------------
# _mad_filter
# ---------------------------------------------------------------------------


class TestMadFilter:
    def test_uniform_values_all_kept(self) -> None:
        values = np.full(100, 0.5, dtype=np.float32)
        assert _mad_filter(values).all()

    def test_single_outlier_rejected(self) -> None:
        # linspace gives a non-zero MAD so the extreme outlier is detectable
        good = np.linspace(0.45, 0.55, 99, dtype=np.float32)
        values = np.concatenate([good, np.array([10.0], dtype=np.float32)])
        mask = _mad_filter(values)
        assert not mask[-1]     # outlier rejected
        assert mask[:-1].all()  # good values kept

    def test_symmetric_outliers_rejected(self) -> None:
        good = np.linspace(0.45, 0.55, 98, dtype=np.float32)
        values = np.concatenate([good, np.array([10.0, -10.0], dtype=np.float32)])
        mask = _mad_filter(values)
        assert not mask[-1]
        assert not mask[-2]

    def test_returns_bool_array(self) -> None:
        values = np.linspace(0.4, 0.6, 50, dtype=np.float32)
        assert _mad_filter(values).dtype == bool

    def test_custom_k(self) -> None:
        # good values span 0.45-0.55, outlier at 0.8 (deviation ~0.3 from median)
        good = np.linspace(0.45, 0.55, 99, dtype=np.float32)
        values = np.concatenate([good, np.array([0.8], dtype=np.float32)])
        # MAD ≈ 0.025; k=0.5 → threshold ≈ 0.013 → 0.8 rejected (deviation 0.3)
        assert not _mad_filter(values, k=0.5)[-1]
        # k=100 → threshold ≈ 2.5 → 0.8 kept (deviation 0.3)
        assert _mad_filter(values, k=100.0)[-1]


# ---------------------------------------------------------------------------
# Sidecar load/save
# ---------------------------------------------------------------------------


class TestSidecar:
    def test_sidecar_path_naming(self, tmp_path: Path) -> None:
        image = tmp_path / "INF-C NIR (nadir).TIF"
        assert _sidecar_path(image) == tmp_path / "INF-C NIR (nadir)_roi.json"

    def test_round_trip(self, tmp_path: Path) -> None:
        sidecar = tmp_path / "panel_roi.json"
        polygon = [(10, 20), (50, 20), (50, 60), (10, 60)]
        t = datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC)
        _save_sidecar(sidecar, polygon, t)
        loaded = _load_sidecar(sidecar)
        assert loaded == polygon

    def test_capture_time_in_sidecar(self, tmp_path: Path) -> None:
        sidecar = tmp_path / "panel_roi.json"
        t = datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC)
        _save_sidecar(sidecar, [(0, 0), (1, 0), (1, 1)], t)
        data = json.loads(sidecar.read_text())
        assert "capture_time" in data

    def test_load_missing_key_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"polygon": [[0, 0]]}))
        with pytest.raises(CalibrationError):
            _load_sidecar(bad)

    def test_load_too_few_vertices_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"roi_polygon": [[0, 0], [1, 0]]}))
        with pytest.raises(CalibrationError, match="fewer than 3"):
            _load_sidecar(bad)


# ---------------------------------------------------------------------------
# extract_panel_roi
# ---------------------------------------------------------------------------


class TestExtractPanelRoi:
    def _run(
        self,
        tmp_path: Path,
        polygon: list[tuple[int, int]] | None = None,
        fill: int = 15_000,
    ) -> PanelCapture:
        path = _write_tiff(tmp_path / "panel.TIF", fill=fill)
        md = _make_metadata(path)
        with patch("m3m_radcal.panel.read_metadata", return_value=md):
            return extract_panel_roi(
                path, roi_polygon=polygon or _CENTER_POLYGON
            )

    def test_returns_panel_capture(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        assert isinstance(result, PanelCapture)

    def test_band_from_metadata(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        assert result.band == "NIR"

    def test_n_pixels_positive(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        assert result.n_pixels_used > 0

    def test_mean_reflectance_positive(self, tmp_path: Path) -> None:
        result = self._run(tmp_path)
        assert result.mean_relative_reflectance > 0

    def test_polygon_stored_on_capture(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, polygon=_CENTER_POLYGON)
        assert result.roi_polygon == _CENTER_POLYGON

    def test_image_path_stored_on_capture(self, tmp_path: Path) -> None:
        path = _write_tiff(tmp_path / "panel.TIF")
        md = _make_metadata(path)
        with patch("m3m_radcal.panel.read_metadata", return_value=md):
            result = extract_panel_roi(path, roi_polygon=_CENTER_POLYGON)
        assert result.image_path == path

    def test_no_roi_no_sidecar_raises(self, tmp_path: Path) -> None:
        path = _write_tiff(tmp_path / "panel.TIF")
        md = _make_metadata(path)
        with patch("m3m_radcal.panel.read_metadata", return_value=md):
            with pytest.raises(CalibrationError, match="sidecar"):
                extract_panel_roi(path)

    def test_loads_from_sidecar(self, tmp_path: Path) -> None:
        path = _write_tiff(tmp_path / "panel.TIF")
        md = _make_metadata(path)
        sidecar = path.with_name(path.stem + "_roi.json")
        t = datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC)
        _save_sidecar(sidecar, _CENTER_POLYGON, t)
        with patch("m3m_radcal.panel.read_metadata", return_value=md):
            result = extract_panel_roi(path)
        assert result.roi_polygon == _CENTER_POLYGON

    def test_empty_roi_raises(self, tmp_path: Path) -> None:
        path = _write_tiff(tmp_path / "panel.TIF")
        md = _make_metadata(path)
        # A tiny polygon outside the image bounds
        out_of_bounds: list[tuple[int, int]] = [
            (1000, 1000), (1010, 1000), (1010, 1010),
        ]
        with patch("m3m_radcal.panel.read_metadata", return_value=md):
            with pytest.raises(CalibrationError, match="no pixels"):
                extract_panel_roi(path, roi_polygon=out_of_bounds)

    def test_higher_fill_gives_higher_mean(self, tmp_path: Path) -> None:
        lo_dir = tmp_path / "lo"
        hi_dir = tmp_path / "hi"
        lo_dir.mkdir()
        hi_dir.mkdir()
        lo = self._run(lo_dir, fill=5_000)
        hi = self._run(hi_dir, fill=30_000)
        assert hi.mean_relative_reflectance > lo.mean_relative_reflectance


# ---------------------------------------------------------------------------
# Auto ROI detection (ArUco)
# ---------------------------------------------------------------------------


class TestArucoRoi:
    def test_no_marker_returns_none(self) -> None:
        cv2 = pytest.importorskip("cv2")
        blank = np.full((400, 400), 128, dtype=np.uint8)
        assert _aruco_roi(blank) is None
        del cv2

    def test_target_roi_is_marker_relative(self) -> None:
        cv2 = pytest.importorskip("cv2")

        marker_size = 100
        marker_img = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100), 7, marker_size
        )
        # ArUco detection needs a light quiet zone around the marker.
        quiet = 30
        bordered = np.full(
            (marker_size + 2 * quiet, marker_size + 2 * quiet), 255, dtype=np.uint8
        )
        bordered[quiet: quiet + marker_size, quiet: quiet + marker_size] = marker_img

        # Canvas must be large relative to the marker: _aruco_roi caps
        # maxMarkerPerimeterRate at 0.5 of the image's max dimension.
        canvas = np.full((1000, 1000), 200, dtype=np.uint8)
        top_left = (50, 60)  # (x, y) placement of the marker (excluding quiet zone)
        canvas[
            top_left[1] - quiet: top_left[1] + marker_size + quiet,
            top_left[0] - quiet: top_left[0] + marker_size + quiet,
        ] = bordered

        polygon = _aruco_roi(canvas)
        assert polygon is not None
        assert len(polygon) == 4

        # Derive the expected ROI from the marker's own detected corners
        # (top-left, top-right, bottom-right, bottom-left) and _TARGET_TEMPLATE.
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        marker_corners, _ids, _rej = detector.detectMarkers(canvas)
        tl, tr, _br, bl = marker_corners[0].reshape(4, 2)
        u = tr - tl
        v = bl - tl
        expected = [
            (round(tl[0] + a * u[0]), round(tl[1] + b * v[1]))
            for a, b in _TARGET_TEMPLATE
        ]
        assert polygon == expected

        # Sanity check: the ROI must fall below and to the right of the
        # marker, on the canvas, not on the marker itself.
        marker_bottom = top_left[1] + marker_size
        for _x, y in polygon:
            assert y > marker_bottom


class TestOutlineOrder:
    """Saved outline, then marker, then drawing window."""

    _AUTO: ClassVar = [(10, 10), (40, 10), (40, 40), (10, 40)]

    def _extract(
        self, tmp_path: Path, marker: list[tuple[int, int]] | None, interactive: bool
    ) -> tuple[PanelCapture, MagicMock]:
        path = tmp_path / "p.TIF"
        raw = np.full((64, 64), 20_000, dtype=np.uint16)
        draw = MagicMock(return_value=[(5, 5), (50, 5), (50, 50)])
        with (
            patch("m3m_radcal.panel.read_raw_image", return_value=raw),
            patch("m3m_radcal.panel._aruco_roi", return_value=marker),
            patch("m3m_radcal.panel.importlib.util.find_spec", return_value=True),
            patch("m3m_radcal.panel._threshold_roi", return_value=None),
            patch("m3m_radcal.panel._interactive_roi", draw),
        ):
            d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
            d["EXIF:ImageWidth"] = d["EXIF:ImageHeight"] = 64
            md = _parse_raw(d, path)
            return extract_panel_roi(path, interactive=interactive, metadata=md), draw

    def test_marker_is_used_without_a_window(self, tmp_path: Path) -> None:
        capture, draw = self._extract(tmp_path, self._AUTO, interactive=True)
        assert capture.roi_polygon == self._AUTO
        draw.assert_not_called()
        assert _load_sidecar(_sidecar_path(tmp_path / "p.TIF")) == self._AUTO

    def test_window_opens_when_no_marker(self, tmp_path: Path) -> None:
        capture, draw = self._extract(tmp_path, None, interactive=True)
        draw.assert_called_once()
        assert capture.roi_polygon == draw.return_value

    def test_no_marker_and_no_window_raises(self, tmp_path: Path) -> None:
        with pytest.raises(CalibrationError, match="no panel marker"):
            self._extract(tmp_path, None, interactive=False)
        assert not _sidecar_path(tmp_path / "p.TIF").exists()


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestPanelIntegration:
    def test_extract_roi_from_real_tiff(self, sample_nir_tiff: Path) -> None:
        # Use a polygon covering the center quarter of the image
        w, h = 2592, 1944
        polygon: list[tuple[int, int]] = [
            (w // 4, h // 4), (3 * w // 4, h // 4),
            (3 * w // 4, 3 * h // 4), (w // 4, 3 * h // 4),
        ]
        result = extract_panel_roi(sample_nir_tiff, roi_polygon=polygon)

        assert isinstance(result, PanelCapture)
        assert result.band == "NIR"
        assert result.n_pixels_used > 100
        assert result.mean_relative_reflectance > 0

    def test_compute_rho_with_real_capture(self, sample_nir_tiff: Path) -> None:
        w, h = 2592, 1944
        polygon: list[tuple[int, int]] = [
            (w // 4, h // 4), (3 * w // 4, h // 4),
            (3 * w // 4, 3 * h // 4), (w // 4, 3 * h // 4),
        ]
        capture = extract_panel_roi(sample_nir_tiff, roi_polygon=polygon)
        cert = PanelCertificate(
            panel_serial="TEST",
            calibration_date="2024-01-01",
            reflectance={"NIR": 0.53},
        )
        rho = compute_rho(capture, cert)
        assert rho > 0
        assert isinstance(rho, float)
