from __future__ import annotations

from pathlib import Path

import pytest

from m3m_radcal import gui, settings
from m3m_radcal.vignette_check import compare_centers


@pytest.fixture(autouse=True)
def _own_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "s" / "settings.json")


_VALUES = (0.11, 0.11, 0.11, 0.1049)


def _form(flight: str, mode: int = 2) -> list[object]:
    return [
        flight, "", "", list(gui._MODES)[mode], list(gui._CENTERS)[0], "SN", "2026-04-30",
        *_VALUES,
    ]


def test_ui_builds_with_and_without_saved_settings() -> None:
    gui.build_ui()
    settings.save_settings({"mode": "a mode from an older version", "panel_values": [1]})
    gui.build_ui()


def test_missing_folder_gives_plain_message() -> None:
    assert list(gui._run_check("", False, *_form("")))[-1] == "❌ Choose the flight photos folder."


@pytest.mark.integration
def test_calibration_end_to_end_with_quoted_path(
    tmp_path: Path, sample_nir_tiff: Path
) -> None:
    raw = tmp_path / "flight"
    raw.mkdir()
    (raw / "a_MS_NIR.TIF").write_bytes(sample_nir_tiff.read_bytes())
    last = list(gui._run_calibration("", True, False, *_form(f'"{raw}"')))[-1]
    assert last.startswith("### Finished\n")
    assert (tmp_path / "flight_reflectance" / "a_MS_NIR_REFL.TIF").exists()
    assert (tmp_path / "flight_reflectance_webodm" / "a_MS_NIR_REFL.TIF").exists()
    assert settings.load_settings()["panel_values"] == list(_VALUES)


@pytest.mark.integration
def test_compare_centers_finds_the_true_centre(
    monkeypatch: pytest.MonkeyPatch, sample_nir_tiff: Path
) -> None:
    """A flat scene darkened around the camera centre must pick that centre."""
    import numpy as np

    from m3m_radcal.batch import VignetteCenter, apply_vignette_center
    from m3m_radcal.metadata import read_metadata
    from m3m_radcal.vignette import compute_vignetting_correction

    md = read_metadata(sample_nir_tiff)
    shading = compute_vignetting_correction(apply_vignette_center(md, VignetteCenter.CAMERA))
    scene = (md.black_level + 30_000 / shading).astype(np.uint16)
    monkeypatch.setattr("m3m_radcal.vignette_check.read_raw_image", lambda _: scene)
    [result] = compare_centers([md])
    assert result.flatter is VignetteCenter.CAMERA
    assert result.unevenness_pct[VignetteCenter.CAMERA] < 0.1
    assert result.unevenness_pct[VignetteCenter.OPTICAL] > 1
