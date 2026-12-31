from __future__ import annotations

import threading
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
        flight,
        "",
        "",
        list(gui._MODES)[mode],
        next(iter(gui._CENTERS)),
        "SN",
        "2025-04-30",
        *_VALUES,
    ]


def test_ui_builds_with_and_without_saved_settings() -> None:
    gui.build_ui()
    settings.save_settings(
        {"mode": "a mode from an older version", "panel_values": [1]}
    )
    gui.build_ui()


def test_old_saved_centre_does_not_override_the_new_default() -> None:
    """Every earlier run saved DJI's centre, whether or not it was chosen."""
    settings.save_settings({"center": "DJI guide (CalibratedOpticalCenter)"})
    assert gui._CENTERS[
        gui._pick(settings.load_settings(), "vignette_center", gui._CENTERS)
    ] is gui.VignetteCenter.PER_BAND


def test_steps_say_what_is_missing(tmp_path: Path) -> None:
    hybrid, _, sun_only = gui._MODES
    flight, pre, post = (tmp_path / n for n in ("flight", "pre", "post"))
    for folder in (flight, pre, post):
        folder.mkdir()
        (folder / "a.TIF").touch()
    folders = str(flight), str(pre), str(post)

    one, two, three = gui._step_heads("", "", "", hybrid)
    assert "Choose the flight photos folder." in one
    assert "To do" in two
    assert "Finish step 1 and step 2 first." in three

    one, two, three = gui._step_heads(*folders, hybrid)
    assert "1 photos found." not in one
    assert "1 photo found." in one
    assert "2 of 2 panel photos still need an outline" in two
    assert "Finish step 2 first." in three

    for folder in (pre, post):
        (folder / "a_roi.json").touch()
    _, two, three = gui._step_heads(*folders, hybrid)
    assert "Done" in two
    assert "Ready" in three

    _, two, three = gui._step_heads(str(flight), "", "", sun_only)
    assert "Skip" in two
    assert "Ready" in three


def test_missing_folder_gives_plain_message() -> None:
    assert (
        list(gui._run_check("", next(iter(gui._FORMATS)), *_form("")))[-1]
        == "❌ Choose the flight photos folder."
    )


@pytest.mark.integration
def test_calibration_end_to_end_with_quoted_path(
    tmp_path: Path, sample_nir_tiff: Path
) -> None:
    raw = tmp_path / "flight"
    raw.mkdir()
    (raw / "a_MS_NIR.TIF").write_bytes(sample_nir_tiff.read_bytes())
    last = list(gui._run_calibration("", "Both", False, *_form(f'"{raw}"')))[-1]
    assert last.startswith("### Finished\n")
    assert (tmp_path / "flight_reflectance" / "a_MS_NIR_REFL.TIF").exists()
    assert (tmp_path / "flight_reflectance_webodm" / "a_MS_NIR_REFL.TIF").exists()
    assert settings.load_settings()["panel_values"] == list(_VALUES)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("label", "dtypes"),
    [
        ("UInt16, for WebODM", {"flight_reflectance_webodm": "uint16"}),
        ("Float32, for analysis in other software", {"flight_reflectance": "float32"}),
    ],
)
def test_only_the_chosen_format_is_written(
    tmp_path: Path, sample_nir_tiff: Path, label: str, dtypes: dict[str, str]
) -> None:
    import rasterio

    raw = tmp_path / "flight"
    raw.mkdir()
    (raw / "a_MS_NIR.TIF").write_bytes(sample_nir_tiff.read_bytes())
    last = list(gui._run_calibration("", label, True, *_form(str(raw))))[-1]
    written = {p.parent.name: p for p in tmp_path.glob("flight_*/*_REFL.TIF")}
    assert written.keys() == dtypes.keys()
    for folder, dtype in dtypes.items():
        with rasterio.open(written[folder]) as src:
            assert src.dtypes[0] == dtype
        assert (tmp_path / folder / "qa_report.pdf").exists()
    assert ("WebODM (UInt16)" in last) == ("uint16" in dtypes.values())


@pytest.mark.integration
def test_compare_centers_finds_the_true_centre(
    monkeypatch: pytest.MonkeyPatch, sample_nir_tiff: Path
) -> None:
    """A flat scene darkened around the camera centre must pick that centre."""
    import numpy as np

    from m3m_radcal.metadata import read_metadata
    from m3m_radcal.vignette import (
        VignetteCenter,
        apply_vignette_center,
        compute_vignetting_correction,
    )

    md = read_metadata(sample_nir_tiff)
    shading = compute_vignetting_correction(
        apply_vignette_center(md, VignetteCenter.CAMERA)
    )
    scene = (md.black_level + 30_000 / shading).astype(np.uint16)
    monkeypatch.setattr("m3m_radcal.vignette_check.read_raw_image", lambda _: scene)
    [result] = compare_centers([md])
    assert result.flatter is VignetteCenter.CAMERA
    assert result.unevenness_pct[VignetteCenter.CAMERA] < 0.1
    assert result.unevenness_pct[VignetteCenter.OPTICAL] > 1


@pytest.mark.integration
def test_outlines_use_marker_then_window(
    tmp_path: Path, sample_nir_tiff: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auto = [(100, 100), (200, 100), (200, 200), (100, 200)]
    drawn = [(300, 300), (400, 300), (400, 400), (300, 400)]
    starts: list[object] = []

    def draw(_path: Path, start: object = None) -> list[tuple[int, int]]:
        starts.append(start)
        return drawn

    for name in ("pre", "post"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "p.TIF").write_bytes(sample_nir_tiff.read_bytes())
    found = iter([auto, None])
    monkeypatch.setattr(gui, "detect_panel_outline", lambda _raw: next(found))
    monkeypatch.setattr(gui, "draw_panel_outline", draw)
    folders = str(tmp_path / "pre"), str(tmp_path / "post")

    last = list(gui._run_outlines(*folders, False))[-1]
    assert "Before, NIR: found automatically" in last
    assert "After, NIR: drawn" in last
    assert starts == [None]

    # Drawing by hand skips detection and starts from the saved outline.
    list(gui._run_outlines(*folders, True))
    assert starts == [None, auto, drawn]


def test_quit_refuses_while_a_step_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui, "_running", threading.Lock())
    monkeypatch.setattr(gui, "_quit", threading.Event())
    with gui._running:
        assert gui._quit_app().startswith("❌ Not closed")
        assert list(gui._run_export("")) == [gui._BUSY]
        assert list(gui._run_outlines("", "", False)) == [gui._BUSY]
    assert not gui._quit.wait(1.5)

    assert "has closed" in gui._quit_app()
    assert gui._quit.wait(5)
    # Nothing new may start once the app is closing.
    assert list(gui._run_calibration("", "Both", False, *_form(""))) == [gui._BUSY]


def test_closing_the_window_asks_only_while_a_step_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gui, "_running", threading.Lock())
    monkeypatch.setattr(gui, "_quit", threading.Event())
    monkeypatch.setattr(gui, "_cancel", threading.Event())
    with gui._running:
        assert not gui._may_close(lambda _text: False)
        assert not gui._cancel.is_set()
        assert not gui._may_close(lambda _text: True)
        assert gui._cancel.is_set()
        assert not gui._quit.wait(0.3)
    assert gui._quit.wait(5)


def test_idle_window_closes_without_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui, "_running", threading.Lock())
    assert gui._may_close(lambda _text: pytest.fail("asked"))
    # Nothing new may start once the app is closing.
    assert list(gui._run_export("")) == [gui._BUSY]


@pytest.mark.parametrize("shown", [True, False])
def test_browser_opens_only_if_the_window_does_not(
    monkeypatch: pytest.MonkeyPatch, shown: bool
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(gui, "_quit", threading.Event())
    monkeypatch.setattr(gui, "show_window", lambda *_args: shown)

    def open_page(url: str) -> None:
        opened.append(url)
        gui._quit.set()

    monkeypatch.setattr(gui.webbrowser, "open", open_page)
    gui.launch()
    assert len(opened) == (0 if shown else 1)


def test_old_wrong_certificate_date_is_corrected() -> None:
    """Only the untouched built-in panel; another panel keeps its own date."""
    values = [gui._BUILTIN_PANEL.reflectance[b] for b in gui.BANDS]
    saved = {
        "panel_serial": gui._BUILTIN_PANEL.panel_serial,
        "panel_date": "2026-04-30",
        "panel_values": values,
    }
    assert gui._panel_date(saved) == "2025-04-30"
    assert gui._panel_date({}) == "2025-04-30"
    assert gui._panel_date({**saved, "panel_serial": "Other"}) == "2026-04-30"
    assert gui._panel_date({**saved, "panel_values": [0.5] * 4}) == "2026-04-30"
    assert gui._panel_date({**saved, "panel_date": "2027-04-30"}) == "2027-04-30"
