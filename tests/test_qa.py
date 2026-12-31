"""The report is checked on a simulated flight with known faults."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, timedelta
from pathlib import Path

import numpy as np
import pytest

from m3m_radcal.calibration import CalibrationMode, CalibrationResult
from m3m_radcal.panel import PanelCapture, PanelCertificate
from m3m_radcal.qa import (
    Level,
    QAStats,
    _build_stats,
    _findings,
    _verdict,
    generate_qa_report,
)
from m3m_radcal.qa_photos import read_flight
from tests.simulated_flight import START, write_flight

pytestmark = pytest.mark.integration

CERT = PanelCertificate(
    "Test panel", "2025-04-30",
    {"Green": 0.11, "Red": 0.11, "RedEdge": 0.11, "NIR": 0.10},
)


def _stats(folder: Path, **kw: object) -> QAStats:
    args: dict[str, object] = {
        "results": None, "panel_certificate": None, "pre_captures": {},
        "post_captures": {}, "mode": CalibrationMode.HYBRID, "sample_every": 5,
        "n_failed": 0,
    }
    return _build_stats(folder, **{**args, **kw})  # type: ignore[arg-type]


def _levels(stats: QAStats) -> dict[str, Level]:
    return {f.subject: f.level for f in _findings(stats)}


def _panels(minute: float, factor: float) -> dict[str, PanelCapture]:
    when = (START + timedelta(minutes=minute)).replace(tzinfo=UTC)
    return {
        b: PanelCapture(Path("panel.TIF"), b, when, [(0, 0)], v / factor, 0.0, 9)
        for b, v in CERT.reflectance.items()
    }


@pytest.fixture(scope="module")
def make(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., Path]:
    from tests.conftest import SAMPLE_NIR_TIFF

    if not SAMPLE_NIR_TIFF.exists():
        pytest.skip("Sample TIFF not found")

    def build(**kw: object) -> Path:
        folder = tmp_path_factory.mktemp("flight")
        write_flight(folder, SAMPLE_NIR_TIFF, **kw)  # type: ignore[arg-type]
        return folder

    return build


@pytest.fixture(scope="module")
def steady(make: Callable[..., Path]) -> Path:
    return make()


def test_steady_flight_is_consistent(steady: Path) -> None:
    stats = _stats(steady)
    assert set(stats.overlaps) == {"Green", "Red", "RedEdge", "NIR"}
    for overlaps in stats.overlaps.values():
        assert overlaps.typical < 0.002
        assert abs(overlaps.drift) < 0.002
        # Only holds if photos are laid out with the right position and heading.
        assert overlaps.match > 0.95
    levels = _levels(stats)
    assert levels["Spatial consistency"] is Level.OK
    assert levels["Temporal consistency"] is Level.OK
    assert levels["Panel before and after"] is Level.NOT_CHECKED


def test_slow_drift_is_measured(make: Callable[..., Path]) -> None:
    """1% per minute hides between neighbours but adds up over the flight."""
    stats = _stats(make(fault=lambda minute, line, band: 1 + 0.01 * minute))
    nir = stats.overlaps["NIR"]
    truth = 0.01 * (nir.duration_s / 60) * nir.level
    assert nir.drift == pytest.approx(truth, rel=0.12)
    levels = _levels(stats)
    assert levels["Spatial consistency"] is Level.OK
    assert levels["Temporal consistency"] is Level.CHECK


def test_darker_line_is_found_without_drift(make: Callable[..., Path]) -> None:
    stats = _stats(make(fault=lambda minute, line, band: 0.8 if line == 3 else 1.0))
    offsets = stats.overlaps["NIR"].photo_offsets()
    assert set(np.flatnonzero(offsets < -0.02)) == set(range(21, 28))
    assert _levels(stats)["Spatial consistency"] in (Level.NOTE, Level.CHECK)
    assert abs(stats.overlaps["NIR"].drift) < 0.02


@pytest.mark.parametrize("drift", [0.0, 0.01])
def test_other_effects_are_not_taken_for_drift(
    make: Callable[..., Path], drift: float
) -> None:
    """Stripes and slopes across the frame, as on a real flight, with and without
    a true drift. An odd number of lines leaves the directions unbalanced."""
    stats = _stats(
        make(
            fault=lambda minute, line, band: (1 + 0.1 * (line % 2))
            * (1 + drift * minute),
            sun_slope=0.15, camera_slope=0.1, lines=7,
        )
    )
    nir = stats.overlaps["NIR"]
    truth = drift * (nir.duration_s / 60) * nir.level
    assert nir.drift == pytest.approx(truth, abs=0.01)
    # The chart must tell the same story as the number beside it.
    gap = nir.gap_s[nir.revisits]
    drawn = np.polyfit(gap, nir.adjusted, 1)[0] * nir.duration_s
    assert drawn == pytest.approx(nir.drift, abs=0.01)
    expected = Level.CHECK if drift else Level.OK
    assert _levels(stats)["Temporal consistency"] is expected
    assert _levels(stats)["Spatial consistency"] is Level.CHECK


def test_wrong_layout_is_not_judged(
    steady: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a wrong heading numbers still come out, but they mean nothing."""
    import dataclasses

    from m3m_radcal import qa_consistency as qc

    layout = qc._look_up
    monkeypatch.setattr(
        qc, "_look_up",
        lambda p, g: layout(dataclasses.replace(p, yaw=p.yaw + 90), g),
    )
    levels = _levels(_stats(steady))
    assert levels["Spatial consistency"] is Level.NOT_CHECKED
    assert levels["Temporal consistency"] is Level.NOT_CHECKED


def test_uint16_gives_the_same_numbers(
    make: Callable[..., Path], steady: Path
) -> None:
    a, b = _stats(steady), _stats(make(uint16=True))
    for band in a.overlaps:
        assert b.overlaps[band].typical == pytest.approx(
            a.overlaps[band].typical, abs=1e-4
        )
        assert b.flight.values[band].pixels.mean == pytest.approx(
            a.flight.values[band].pixels.mean, abs=1e-4
        )


def test_clipped_uint16_pixels_count_as_too_bright(make: Callable[..., Path]) -> None:
    folder = make(fault=lambda *_: 3.0, uint16=True, lines=1, per_line=2)
    flight = read_flight(folder, sample_every=1)
    assert flight.values["NIR"].pct_above > 10


def test_mode_comes_from_the_files(make: Callable[..., Path]) -> None:
    stats = _stats(make(mode="dls-only", lines=3))
    assert stats.mode is CalibrationMode.DLS_ONLY
    levels = _levels(stats)
    assert levels["Panel before and after"] is Level.CHECK
    assert levels["Spatial consistency"] is Level.NOT_CHECKED


@pytest.mark.parametrize(
    ("after", "level"), [(15.7, Level.OK), (14.9, Level.NOTE), (13.9, Level.CHECK)]
)
def test_panel_change(steady: Path, after: float, level: Level) -> None:
    stats = _stats(
        steady, panel_certificate=CERT,
        pre_captures=_panels(-3, 16.0), post_captures=_panels(15, after),
    )
    assert stats.panel[0].change_pct == pytest.approx(100 * (after / 16 - 1))
    assert _levels(stats)["Panel before and after"] is level


def test_only_this_runs_files_are_reported(steady: Path) -> None:
    done = [
        CalibrationResult(
            p, p, "NIR", START.replace(tzinfo=UTC), CalibrationMode.HYBRID,
            16.0, 0.4, 0.1, False, True,
        )
        for p in sorted(steady.glob("*_MS_NIR_REFL.TIF"))[:12]
    ]
    stats = _stats(steady, results=done, n_failed=2)
    assert len(stats.flight.photos) == 12
    findings = _findings(stats)
    assert findings[0].level is Level.PROBLEM
    assert _verdict(findings)[0] is Level.PROBLEM


@pytest.mark.parametrize("panel", [True, False])
def test_report_has_five_pages(steady: Path, tmp_path: Path, panel: bool) -> None:
    out = tmp_path / "new" / "report.pdf"
    generate_qa_report(
        steady, out,
        panel_certificate=CERT if panel else None,
        pre_captures=_panels(-3, 16.0) if panel else None,
        post_captures=_panels(15, 14.9) if panel else None,
    )
    assert b"/Count 5" in out.read_bytes()


def test_report_for_a_few_photos(make: Callable[..., Path], tmp_path: Path) -> None:
    """Too little data must give 'not checked', never a crash or a pass."""
    folder = make(lines=1, per_line=1)
    generate_qa_report(folder, tmp_path / "report.pdf")
    levels = _levels(_stats(folder))
    assert levels["Spatial consistency"] is Level.NOT_CHECKED
    assert levels["Temporal consistency"] is Level.NOT_CHECKED


def test_dls_only_report(make: Callable[..., Path], tmp_path: Path) -> None:
    generate_qa_report(make(mode="dls-only"), tmp_path / "report.pdf")
    assert (tmp_path / "report.pdf").exists()


def test_empty_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No readable calibrated photos"):
        generate_qa_report(tmp_path, tmp_path / "report.pdf")
