from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from m3m_radcal.calibration import CalibrationMode, CalibrationResult
from m3m_radcal.cli import (
    _discover_tiffs,
    _output_path,
    _parse_bands,
    app,
)
from m3m_radcal.metadata import M3MImageMetadata, _parse_raw
from m3m_radcal.panel import PanelCapture
from tests.conftest import SAMPLE_EXIFTOOL_DICT

runner = CliRunner()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SHAPE = (64, 64)


def _make_metadata(path: Path) -> M3MImageMetadata:
    d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
    d["EXIF:ImageWidth"] = _SHAPE[1]
    d["EXIF:ImageHeight"] = _SHAPE[0]
    return _parse_raw(d, path)


def _make_result(path: Path, out: Path) -> CalibrationResult:
    return CalibrationResult(
        input_path=path,
        output_path=out,
        band="NIR",
        capture_time=datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC),
        mode=CalibrationMode.DLS_ONLY,
        rho_used=1.0,
        mean_reflectance=0.003,
        std_reflectance=0.0001,
        attitude_suspect=False,
        success=True,
    )


def _make_capture(path: Path, band: str = "NIR") -> PanelCapture:
    return PanelCapture(
        image_path=path,
        band=band,
        capture_time=datetime(2025, 6, 11, 21, 0, 0, tzinfo=UTC),
        roi_polygon=[(16, 16), (48, 16), (48, 48), (16, 48)],
        mean_relative_reflectance=0.003,
        std_relative_reflectance=0.0001,
        n_pixels_used=512,
    )


# ---------------------------------------------------------------------------
# _parse_bands
# ---------------------------------------------------------------------------


class TestParseBands:
    def test_all_codes(self) -> None:
        result = _parse_bands("G,R,RE,NIR")
        assert result == {"Green", "Red", "RedEdge", "NIR"}

    def test_subset(self) -> None:
        assert _parse_bands("G,NIR") == {"Green", "NIR"}

    def test_case_insensitive(self) -> None:
        assert _parse_bands("g,nir") == {"Green", "NIR"}

    def test_unknown_code_ignored(self) -> None:
        assert _parse_bands("XX,NIR") == {"NIR"}

    def test_all_unknown_returns_empty(self) -> None:
        assert _parse_bands("XX,YY") == set()

    def test_single_band(self) -> None:
        assert _parse_bands("RE") == {"RedEdge"}


# ---------------------------------------------------------------------------
# _output_path
# ---------------------------------------------------------------------------


class TestOutputPath:
    def test_adds_refl_suffix(self, tmp_path: Path) -> None:
        raw = tmp_path / "DJI_0001_NIR.TIF"
        out = _output_path(tmp_path / "out", raw)
        assert out.name == "DJI_0001_NIR_REFL.TIF"

    def test_preserves_extension_case(self, tmp_path: Path) -> None:
        raw = tmp_path / "image.TIF"
        out = _output_path(tmp_path / "out", raw)
        assert out.suffix == ".TIF"

    def test_output_in_correct_dir(self, tmp_path: Path) -> None:
        raw = tmp_path / "src" / "image.TIF"
        out = _output_path(tmp_path / "dest", raw)
        assert out.parent == tmp_path / "dest"


# ---------------------------------------------------------------------------
# _discover_tiffs
# ---------------------------------------------------------------------------


class TestDiscoverTiffs:
    def test_filters_by_allowed_bands(self, tmp_path: Path) -> None:
        nir_path = tmp_path / "img_NIR.TIF"
        green_path = tmp_path / "img_G.TIF"
        nir_path.touch()
        green_path.touch()
        nir_md = _make_metadata(nir_path)
        green_d = copy.deepcopy(SAMPLE_EXIFTOOL_DICT)
        green_d["XMP:BandName"] = "Green"
        green_d["EXIF:ImageWidth"] = _SHAPE[1]
        green_d["EXIF:ImageHeight"] = _SHAPE[0]
        green_md = _parse_raw(green_d, green_path)

        with patch(
            "m3m_radcal.cli.read_metadata_batch_lenient",
            return_value=([nir_md, green_md], []),
        ):
            result = _discover_tiffs(tmp_path, {"NIR"})

        assert len(result) == 1
        assert result[0][1] == "NIR"

    def test_skips_refl_files(self, tmp_path: Path) -> None:
        (tmp_path / "img_REFL.TIF").touch()
        with patch(
            "m3m_radcal.cli.read_metadata_batch_lenient", return_value=([], [])
        ):
            result = _discover_tiffs(tmp_path, {"NIR"})
        assert result == []

    def test_empty_directory(self, tmp_path: Path) -> None:
        result = _discover_tiffs(tmp_path, {"NIR"})
        assert result == []

    def test_returns_path_and_band(self, tmp_path: Path) -> None:
        p = tmp_path / "img.TIF"
        p.touch()
        md = _make_metadata(p)
        with patch(
            "m3m_radcal.cli.read_metadata_batch_lenient", return_value=([md], [])
        ):
            result = _discover_tiffs(tmp_path, {"NIR"})
        assert result == [(p, "NIR")]

    def test_unparseable_file_skipped_with_warning(self, tmp_path: Path) -> None:
        """A bad TIFF must be skipped (with a warning), not abort discovery."""
        good = tmp_path / "img.TIF"
        bad = tmp_path / "not_dji.TIF"
        good.touch()
        bad.touch()
        md = _make_metadata(good)
        with patch(
            "m3m_radcal.cli.read_metadata_batch_lenient",
            return_value=([md], [(bad, "DroneModel is 'M30'")]),
        ):
            result = _discover_tiffs(tmp_path, {"NIR"})
        assert result == [(good, "NIR")]


# ---------------------------------------------------------------------------
# inspect command
# ---------------------------------------------------------------------------


class TestInspectCommand:
    def test_missing_file_exits_nonzero(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["inspect", str(tmp_path / "nonexistent.TIF")])
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_shows_band_name(self, tmp_path: Path) -> None:
        tiff = tmp_path / "img.TIF"
        tiff.touch()
        md = _make_metadata(tiff)
        with patch("m3m_radcal.cli.read_metadata", return_value=md):
            result = runner.invoke(app, ["inspect", str(tiff)])
        assert result.exit_code == 0
        assert "NIR" in result.output

    def test_shows_capture_time(self, tmp_path: Path) -> None:
        tiff = tmp_path / "img.TIF"
        tiff.touch()
        md = _make_metadata(tiff)
        with patch("m3m_radcal.cli.read_metadata", return_value=md):
            result = runner.invoke(app, ["inspect", str(tiff)])
        assert "2025" in result.output

    def test_metadata_error_exits_nonzero(self, tmp_path: Path) -> None:
        tiff = tmp_path / "img.TIF"
        tiff.touch()
        with patch(
            "m3m_radcal.cli.read_metadata",
            side_effect=Exception("exiftool failed"),
        ):
            result = runner.invoke(app, ["inspect", str(tiff)])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# calibrate command — argument validation
# ---------------------------------------------------------------------------


class TestCalibrateValidation:
    def test_hybrid_mode_missing_panel_config(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "calibrate",
                str(tmp_path / "in"),
                str(tmp_path / "out"),
                "--mode", "hybrid",
            ],
        )
        assert result.exit_code != 0
        assert "--panel-config" in result.output

    def test_hybrid_mode_missing_panel_pre(self, tmp_path: Path) -> None:
        cfg = tmp_path / "panel.yaml"
        cfg.write_text(
            "panel_serial: SN1\ncalibration_date: 2024-01-01\n"
            "reflectance:\n  NIR: 0.53\n"
        )
        result = runner.invoke(
            app,
            [
                "calibrate",
                str(tmp_path / "in"),
                str(tmp_path / "out"),
                "--mode", "hybrid",
                "--panel-config", str(cfg),
            ],
        )
        assert result.exit_code != 0
        assert "--panel-pre" in result.output

    def test_dls_only_no_panel_required(self, tmp_path: Path) -> None:
        in_dir = tmp_path / "in"
        in_dir.mkdir()
        out_dir = tmp_path / "out"
        p = in_dir / "img.TIF"
        result_obj = _make_result(p, out_dir / "img_REFL.TIF")
        with patch("m3m_radcal.cli._discover_tiffs", return_value=[(p, "NIR")]):
            with patch("m3m_radcal.cli._calibrate_one", return_value=result_obj):
                result = runner.invoke(
                    app,
                    [
                        "calibrate",
                        str(in_dir),
                        str(out_dir),
                        "--mode", "dls-only",
                        "--workers", "1",
                    ],
                )
        assert result.exit_code == 0
        assert "succeeded" in result.output

    def test_no_matching_tiffs_exits_nonzero(self, tmp_path: Path) -> None:
        in_dir = tmp_path / "in"
        in_dir.mkdir()
        with patch("m3m_radcal.cli._discover_tiffs", return_value=[]):
            result = runner.invoke(
                app,
                [
                    "calibrate",
                    str(in_dir),
                    str(tmp_path / "out"),
                    "--mode", "dls-only",
                ],
            )
        assert result.exit_code != 0
        assert "No matching" in result.output


# ---------------------------------------------------------------------------
# calibrate command — dry-run
# ---------------------------------------------------------------------------


class TestCalibrateDryRun:
    def test_dry_run_lists_images(self, tmp_path: Path) -> None:
        in_dir = tmp_path / "in"
        in_dir.mkdir()
        p = in_dir / "DJI_0001_NIR.TIF"
        with patch(
            "m3m_radcal.cli._discover_tiffs",
            return_value=[(p, "NIR")],
        ):
            result = runner.invoke(
                app,
                [
                    "calibrate",
                    str(in_dir),
                    str(tmp_path / "out"),
                    "--mode", "dls-only",
                    "--dry-run",
                ],
            )
        assert result.exit_code == 0
        assert "dry-run" in result.output.lower()
        assert "DJI_0001_NIR.TIF" in result.output

    def test_dry_run_does_not_create_output_dir(self, tmp_path: Path) -> None:
        in_dir = tmp_path / "in"
        in_dir.mkdir()
        out_dir = tmp_path / "out"
        p = in_dir / "img.TIF"
        with patch("m3m_radcal.cli._discover_tiffs", return_value=[(p, "NIR")]):
            runner.invoke(
                app,
                [
                    "calibrate", str(in_dir), str(out_dir),
                    "--mode", "dls-only", "--dry-run",
                ],
            )
        assert not out_dir.exists()


# ---------------------------------------------------------------------------
# extract-panel-roi command
# ---------------------------------------------------------------------------


class TestExtractPanelRoiCommand:
    def test_missing_file_exits_nonzero(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app, ["extract-panel-roi", str(tmp_path / "nonexistent.TIF")]
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_saves_sidecar_and_prints_stats(self, tmp_path: Path) -> None:
        tiff = tmp_path / "panel.TIF"
        tiff.touch()
        capture = _make_capture(tiff)
        sidecar = tmp_path / "my_roi.json"

        with patch("m3m_radcal.cli.extract_panel_roi", return_value=capture):
            with patch("m3m_radcal.cli._save_sidecar") as mock_save:
                result = runner.invoke(
                    app,
                    [
                        "extract-panel-roi", str(tiff),
                        "--save-roi", str(sidecar),
                    ],
                )

        assert result.exit_code == 0
        assert "ROI saved" in result.output
        assert "NIR" in result.output
        mock_save.assert_called_once()

    def test_default_sidecar_path_used_when_no_save_roi(self, tmp_path: Path) -> None:
        tiff = tmp_path / "panel.TIF"
        tiff.touch()
        capture = _make_capture(tiff)

        with patch("m3m_radcal.cli.extract_panel_roi", return_value=capture):
            with patch("m3m_radcal.cli._save_sidecar") as mock_save:
                runner.invoke(app, ["extract-panel-roi", str(tiff)])

        called_path = mock_save.call_args[0][0]
        assert called_path.name == "panel_roi.json"


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestCliIntegration:
    def test_inspect_real_tiff(self, sample_nir_tiff: Path) -> None:
        result = runner.invoke(app, ["inspect", str(sample_nir_tiff)])
        assert result.exit_code == 0
        assert "NIR" in result.output
        assert "860" in result.output  # central wavelength

    def test_calibrate_dls_only_real_tiff(
        self, tmp_path: Path, sample_nir_tiff: Path
    ) -> None:
        result = runner.invoke(
            app,
            [
                "calibrate",
                str(sample_nir_tiff.parent),
                str(tmp_path / "out"),
                "--mode", "dls-only",
                "--bands", "NIR",
                "--workers", "1",
            ],
        )
        assert result.exit_code == 0
        assert "succeeded" in result.output
        assert any((tmp_path / "out").glob("*_REFL.TIF"))
