"""Quality report (PDF) for a calibrated flight.

One page per question, each with its finding at the top:

  1  Summary              is this flight usable, and what needs a look?
  2  Reflectance panel    did the panel read the same before and after?
  3  Spatial consistency  do overlapping photos agree on the same ground?
  4  Temporal consistency did the result drift between take-off and landing?
  5  Reflectance values   are the values plausible?

``qa_photos`` reads the files, ``qa_consistency`` does the comparisons, and this
module judges and draws the results. It works from the calibrated files alone
(Float32 or UInt16); passing the results and panel captures of the run adds the
panel page and the number of failed photos.
"""

from __future__ import annotations

import io
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from pathlib import Path

import numpy as np
from fpdf import FPDF, XPos, YPos
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from m3m_radcal.calibration import CalibrationMode, CalibrationResult, rho_endpoints
from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.panel import PanelCapture, PanelCertificate
from m3m_radcal.qa_consistency import (
    TOLERANCE,
    Frame,
    Overlaps,
    average_frame,
    compare_overlaps,
    usable,
)
from m3m_radcal.qa_photos import (
    BAND_ORDER,
    NDVI_THRESHOLD,
    FlightPhotos,
    Photo,
    read_flight,
)

log = logging.getLogger(__name__)

_VERSION = "0.2.0"

# InnoTech Alberta palette, as in gui_theme.py. Chart bands are always named in
# text as well, because orange is pale on white.
_NAVY, _INK, _MUTED, _LINE = "#003a70", "#1c2b3a", "#52616f", "#d5dee6"
_BAND_COLOURS = {
    "Green": "#028342",
    "Red": "#93192e",
    "RedEdge": "#ef8b22",
    "NIR": "#1d51a3",
}
_DIVERGING = LinearSegmentedColormap.from_list(
    "darker_brighter", ["#1d51a3", "#9db9de", "#eeeeee", "#f3bd84", "#b8590a"]
)

_OUTSIDE_CHECK_PCT = 5.0
_OUTSIDE_PROBLEM_PCT = 10.0
_PANEL_NOTE_PCT = 5.0
_PANEL_CHECK_PCT = 10.0
_TILTED_CHECK_PCT = 10.0

_NO_MATCH = "The photos could not be matched to each other on the ground."
_NO_MATCH_ADVICE = (
    "Ignore the spatial and temporal numbers. This happens over very even or hilly "
    "ground, or if position or heading are wrong in the photos."
)

_PANEL_PAGE, _SPATIAL_PAGE, _TEMPORAL_PAGE, _VALUES_PAGE = 2, 3, 4, 5
_WIDTH = 180.0  # mm between the margins of an A4 page


class Level(IntEnum):
    """Ordered from best to worst."""

    NOT_CHECKED = 0
    OK = 1
    NOTE = 2
    CHECK = 3
    PROBLEM = 4


_LEVEL_STYLE = {
    Level.NOT_CHECKED: ("Not checked", "#7a8894"),
    Level.OK: ("OK", "#028342"),
    Level.NOTE: ("Note", "#1d51a3"),
    Level.CHECK: ("Check", "#a85a00"),
    Level.PROBLEM: ("Problem", "#93192e"),
}


@dataclass(frozen=True, slots=True)
class Finding:
    level: Level
    subject: str
    text: str
    page: int | None = None
    advice: str = ""


@dataclass(frozen=True, slots=True)
class PanelChange:
    band: str
    certificate: float
    before: float | None  # panel factor rho = certificate / panel reading
    after: float | None

    @property
    def change_pct(self) -> float | None:
        if not self.before or not self.after:
            return None
        return 100.0 * (self.after / self.before - 1.0)


@dataclass(slots=True)
class QAStats:
    calibrated_dir: Path
    mode: CalibrationMode
    flight: FlightPhotos
    n_failed: int = 0
    certificate: PanelCertificate | None = None
    pre: dict[str, PanelCapture] = field(default_factory=dict)
    post: dict[str, PanelCapture] = field(default_factory=dict)
    panel: list[PanelChange] = field(default_factory=list)
    used: dict[str, list[Photo]] = field(default_factory=dict)
    overlaps: dict[str, Overlaps] = field(default_factory=dict)
    frames: dict[str, Frame] = field(default_factory=dict)

    @property
    def absolute(self) -> bool:
        return self.mode is not CalibrationMode.DLS_ONLY

    @property
    def start(self) -> datetime | None:
        return self.flight.photos[0].time if self.flight.photos else None

    def minutes(self, when: datetime) -> float:
        assert self.start is not None
        return (when - self.start).total_seconds() / 60.0


# ---------------------------------------------------------------------------
# Gathering
# ---------------------------------------------------------------------------


def _build_stats(
    calibrated_dir: Path,
    *,
    results: Sequence[CalibrationResult] | None,
    panel_certificate: PanelCertificate | None,
    pre_captures: dict[str, PanelCapture],
    post_captures: dict[str, PanelCapture],
    mode: CalibrationMode,
    sample_every: int,
    n_failed: int,
) -> QAStats:
    done = [r for r in results or [] if r.success]
    flight = read_flight(
        calibrated_dir,
        only={r.output_path.name for r in done} if results else None,
        sample_every=sample_every,
    )
    if not flight.photos:
        raise FileNotFoundError(
            f"No readable calibrated photos (*_REFL.TIF) in {calibrated_dir}"
        )
    # The files say how they were made, which beats what the caller assumes.
    written = Counter(p.mode for p in flight.photos if p.mode)
    if written:
        mode = CalibrationMode(written.most_common(1)[0][0])

    stats = QAStats(
        calibrated_dir=calibrated_dir,
        mode=mode,
        flight=flight,
        n_failed=n_failed + len(results or []) - len(done),
        certificate=panel_certificate,
        pre=pre_captures,
        post=post_captures,
    )
    if panel_certificate is not None and stats.absolute:
        stats.panel = _panel_changes(
            mode, panel_certificate, pre_captures, post_captures
        )
    for band in BAND_ORDER:
        photos = usable(flight.of_band(band))
        if not photos:
            continue
        stats.used[band] = photos
        overlaps = compare_overlaps(photos)
        if overlaps is not None:
            stats.overlaps[band] = overlaps
        frame = average_frame(photos)
        if frame is not None:
            stats.frames[band] = frame
    return stats


def _panel_changes(
    mode: CalibrationMode,
    certificate: PanelCertificate,
    pre: dict[str, PanelCapture],
    post: dict[str, PanelCapture],
) -> list[PanelChange]:
    changes = []
    for band in BAND_ORDER:
        value = certificate.reflectance.get(band)
        before, after = pre.get(band), post.get(band)
        if value is None or (before is None and after is None):
            continue
        factors: list[float | None] = [None, None]
        try:
            if before is not None and after is not None:
                factors = [*rho_endpoints(mode, before, after, certificate)]
            else:
                one = before or after
                assert one is not None
                factor = rho_endpoints(mode, one, one, certificate)[0]
                factors = [factor, None] if before is not None else [None, factor]
        except (CalibrationError, OSError) as exc:
            log.warning("No panel factor for %s: %s", band, exc)
            continue
        changes.append(PanelChange(band, value, factors[0], factors[1]))
    return changes


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


def _findings(stats: QAStats) -> list[Finding]:
    return [
        _photos_finding(stats),
        _panel_finding(stats),
        _spatial_finding(stats),
        _temporal_finding(stats),
        _values_finding(stats),
        _tilt_finding(stats),
    ]


def _photos_finding(stats: QAStats) -> Finding:
    n = len(stats.flight.photos)
    lost = stats.n_failed + len(stats.flight.unreadable)
    if lost:
        return Finding(
            Level.PROBLEM,
            "Photos",
            f"{n} calibrated, {lost} failed or could not be read.",
            advice="See the app's messages for the reason, then calibrate again. "
            "Missing photos can leave holes in the orthomosaic.",
        )
    return Finding(Level.OK, "Photos", f"All {n} photos were calibrated and read.")


def _panel_finding(stats: QAStats) -> Finding:
    name = "Panel before and after"
    if not stats.absolute:
        return Finding(
            Level.CHECK,
            name,
            "No panel was used (sun-sensor-only mode), so values are relative.",
            _PANEL_PAGE,
            "Use these photos for ratio indices such as NDVI only. Their values "
            "are not true reflectance.",
        )
    changes = {p.band: p.change_pct for p in stats.panel if p.change_pct is not None}
    if not changes:
        return Finding(
            Level.NOT_CHECKED, name, "The panel photos were not given.", _PANEL_PAGE
        )
    band = max(changes, key=lambda b: abs(changes[b]))
    worst = abs(changes[band])
    text = f"The panel factor changed by up to {worst:.1f}% ({band})."
    if worst > _PANEL_CHECK_PCT:
        return Finding(
            Level.CHECK,
            name,
            text,
            _PANEL_PAGE,
            "Look at the panel photos for shadow, tilt or a poor outline. If they "
            "are fine, the light changed; expect more uncertainty in this flight.",
        )
    if worst > _PANEL_NOTE_PCT:
        return Finding(Level.NOTE, name, text, _PANEL_PAGE)
    return Finding(Level.OK, name, text, _PANEL_PAGE)


def _spatial_finding(stats: QAStats) -> Finding:
    name = "Spatial consistency"
    if not stats.overlaps:
        return Finding(
            Level.NOT_CHECKED,
            name,
            "No overlapping photos looking straight down were found.",
            _SPATIAL_PAGE,
        )
    judged = {b: o for b, o in stats.overlaps.items() if o.reliable}
    if not judged:
        return Finding(
            Level.NOT_CHECKED, name, _NO_MATCH, _SPATIAL_PAGE, _NO_MATCH_ADVICE
        )
    band = max(judged, key=lambda b: judged[b].typical)
    worst = judged[band].typical
    if not stats.absolute:
        relative = max(
            100.0 * o.typical / o.level for o in judged.values() if o.level
        )
        return Finding(
            Level.NOT_CHECKED,
            name,
            f"Overlapping photos differ by up to {relative:.0f}%. There is no limit "
            "for relative values.",
            _SPATIAL_PAGE,
        )
    text = f"Overlapping photos typically agree within {max(worst, 0.001):.3f}."
    if worst > TOLERANCE:
        return Finding(
            Level.CHECK,
            name,
            f"Overlapping photos typically differ by {worst:.3f} in {band}.",
            _SPATIAL_PAGE,
            "Look at the maps for stripes (changing light) or single odd photos "
            "(cloud shadow).",
        )
    odd = {b: _n_odd(o) for b, o in judged.items()}
    if any(odd.values()):
        most = max(odd, key=lambda b: odd[b])
        return Finding(
            Level.NOTE,
            name,
            f"{text} {odd[most]} of {stats.overlaps[most].n_photos} {most} photos "
            f"stand out by more than {TOLERANCE:.2f}.",
            _SPATIAL_PAGE,
        )
    return Finding(Level.OK, name, text, _SPATIAL_PAGE)


def _temporal_finding(stats: QAStats) -> Finding:
    name = "Temporal consistency"
    if stats.overlaps and not any(o.reliable for o in stats.overlaps.values()):
        return Finding(
            Level.NOT_CHECKED, name, _NO_MATCH, _TEMPORAL_PAGE
        )
    drifts = {
        b: o.drift
        for b, o in stats.overlaps.items()
        if o.reliable and math.isfinite(o.drift)
    }
    if not drifts:
        return Finding(
            Level.NOT_CHECKED,
            name,
            "Too little ground was photographed again later in the flight.",
            _TEMPORAL_PAGE,
        )
    if not stats.absolute:
        relative = max(
            abs(100.0 * d / stats.overlaps[b].level)
            for b, d in drifts.items()
            if stats.overlaps[b].level
        )
        return Finding(
            Level.NOT_CHECKED,
            name,
            f"Estimated drift is up to {relative:.0f}%. There is no limit for "
            "relative values.",
            _TEMPORAL_PAGE,
        )
    band = max(drifts, key=lambda b: abs(drifts[b]))
    text = (
        f"The largest estimated drift from first to last photo is "
        f"{_drift(stats.overlaps[band])} ({band})."
    )
    sure = {b: 2 * stats.overlaps[b].drift_error for b in drifts}
    if any(abs(d) > max(TOLERANCE, sure[b]) for b, d in drifts.items()):
        return Finding(
            Level.CHECK,
            name,
            text,
            _TEMPORAL_PAGE,
            "Plots flown early and late are not fully comparable. Compare the "
            "sunlight and panel charts to see when the light changed.",
        )
    if any(abs(d) + sure[b] > TOLERANCE for b, d in drifts.items()):
        return Finding(
            Level.NOTE,
            name,
            f"{text} That is too uncertain to tell whether it is within "
            f"{TOLERANCE:.2f}.",
            _TEMPORAL_PAGE,
        )
    return Finding(Level.OK, name, text, _TEMPORAL_PAGE)


def _values_finding(stats: QAStats) -> Finding:
    name = "Values between 0 and 1"
    outside = {b: v.pct_below + v.pct_above for b, v in stats.flight.values.items()}
    if not outside:
        return Finding(Level.NOT_CHECKED, name, "No photos sampled.", _VALUES_PAGE)
    band = max(outside, key=lambda b: outside[b])
    worst = outside[band]
    if worst < 0.05:
        return Finding(
            Level.OK, name, "Practically all pixels are in range.", _VALUES_PAGE
        )
    text = f"Up to {worst:.1f}% of pixels are outside this range ({band})."
    advice = (
        "Reflectance above 1 is not physical for ground. Check the panel values and "
        "outlines, or look for glare and very bright objects."
    )
    if worst > _OUTSIDE_PROBLEM_PCT:
        return Finding(Level.PROBLEM, name, text, _VALUES_PAGE, advice)
    if worst > _OUTSIDE_CHECK_PCT:
        return Finding(Level.CHECK, name, text, _VALUES_PAGE, advice)
    return Finding(Level.OK, name, text, _VALUES_PAGE)


def _tilt_finding(stats: QAStats) -> Finding:
    name = "Sun sensor level"
    if stats.mode is CalibrationMode.PANEL_ONLY:
        return Finding(
            Level.NOT_CHECKED, name, "The sun sensor was not used in panel-only mode."
        )
    n = len(stats.flight.photos)
    tilted = sum(p.attitude_suspect for p in stats.flight.photos)
    pct = 100.0 * tilted / n
    if not tilted:
        return Finding(Level.OK, name, "The drone was level enough in every photo.")
    text = f"The drone was strongly tilted in {tilted} photos ({pct:.0f}%)."
    if pct > _TILTED_CHECK_PCT:
        return Finding(
            Level.CHECK,
            name,
            text,
            advice="Tilt makes the sun sensor misread the light, often in wind or at "
            "speed. Check that the spatial consistency is still good.",
        )
    return Finding(Level.NOTE, name, text)


def _verdict(findings: Sequence[Finding]) -> tuple[Level, str]:
    worst = max(f.level for f in findings)
    if worst is Level.PROBLEM:
        return worst, "Fix the problems below before using this flight"
    if worst is Level.CHECK:
        return worst, "Check the points below before using this flight"
    if any(
        f.level is Level.NOT_CHECKED and f.page is not None for f in findings
    ):
        return Level.NOTE, "No problems found, but not everything could be checked"
    if worst is Level.NOTE:
        return Level.OK, "No problems found, with notes below"
    return Level.OK, "No problems found"


def _n_odd(overlaps: Overlaps) -> int:
    return int(np.count_nonzero(np.abs(overlaps.photo_offsets()) > TOLERANCE))


# ---------------------------------------------------------------------------
# PDF building blocks
# ---------------------------------------------------------------------------


def _rgb(colour: str) -> tuple[int, int, int]:
    r, g, b = bytes.fromhex(colour[1:])
    return r, g, b


class _PDF(FPDF):
    def __init__(self, title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.running_title = title
        self.set_auto_page_break(auto=True, margin=16)
        self.set_margins(left=15, top=14, right=15)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", size=8)
        self.set_text_color(*_rgb(_MUTED))
        self.cell(_WIDTH - 20, 6, self.running_title)
        self.cell(20, 6, f"Page {self.page_no()}", align="R")

    def text_block(
        self, text: str, *, size: float = 9.5, style: str = "", colour: str = _INK
    ) -> None:
        self.set_font("Helvetica", style=style, size=size)
        self.set_text_color(*_rgb(colour))
        self.multi_cell(
            _WIDTH, size * 0.48, text, align="L",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )

    def heading(self, text: str) -> None:
        self.ln(4)
        self.text_block(text, size=12, style="B", colour=_NAVY)
        self.ln(1)

    def pill(self, level: Level, width: float = 24, height: float = 5.6) -> None:
        label, colour = _LEVEL_STYLE[level]
        self.set_fill_color(*_rgb(colour))
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", style="B", size=8.5)
        self.cell(width, height, label, fill=True, align="C")

    def topic(self, title: str, finding: Finding) -> None:
        """Start a page with its title and what was found."""
        self.add_page()
        self.text_block(title, size=18, style="B", colour=_NAVY)
        self.ln(2)
        self.pill(finding.level)
        self.set_x(self.l_margin + 27)
        self.set_font("Helvetica", style="B", size=10)
        self.set_text_color(*_rgb(_INK))
        self.multi_cell(
            _WIDTH - 27, 5.6, finding.text, align="L",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )
        self.ln(2)

    def rows(
        self,
        header: Sequence[str],
        body: Sequence[Sequence[str]],
        widths: Sequence[float],
    ) -> None:
        """A plain table: first column left, the others right-aligned."""
        self.set_draw_color(*_rgb(_LINE))
        self.set_font("Helvetica", style="B", size=8.5)
        self.set_text_color(*_rgb(_MUTED))
        for i, (text, w) in enumerate(zip(header, widths, strict=True)):
            self.cell(w, 6, text, border="B", align="R" if i else "L")
        self.ln()
        self.set_font("Helvetica", size=9.5)
        self.set_text_color(*_rgb(_INK))
        for line in body:
            for i, (text, w) in enumerate(zip(line, widths, strict=True)):
                self.cell(w, 6, text, border="B", align="R" if i else "L")
            self.ln()
        self.ln(2)

    def figure(self, fig: Figure) -> None:
        FigureCanvasAgg(fig)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=200)
        buffer.seek(0)
        w, h = fig.get_size_inches()
        self.image(buffer, x=self.l_margin, w=_WIDTH, h=_WIDTH * h / w)
        self.ln(1)


def _figure(
    height_in: float,
    rows: int,
    cols: int,
    *,
    sharex: bool = False,
    sharey: bool = False,
) -> tuple[Figure, np.ndarray]:
    """A full-width figure; text sizes are true sizes on the printed page."""
    fig = Figure(figsize=(_WIDTH / 25.4, height_in), layout="constrained")
    return fig, fig.subplots(rows, cols, squeeze=False, sharex=sharex, sharey=sharey)


def _style(ax: Axes, title: str = "") -> None:
    if title:
        ax.set_title(title, fontsize=9, fontweight="bold", color=_INK, loc="left")
    ax.tick_params(labelsize=7.5, colors=_MUTED, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_LINE)
    ax.xaxis.label.set(fontsize=8, color=_MUTED)
    ax.yaxis.label.set(fontsize=8, color=_MUTED)
    ax.set_axisbelow(True)


def _num(value: float | None, digits: int = 3, *, sign: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    text = f"{value:{'+' if sign else ''}.{digits}f}"
    return text if float(text) else f"{0:.{digits}f}"


def _signed(value: float) -> str:
    """One decimal with a sign, and no sign on a rounded zero."""
    return f"{value:+.1f}" if abs(value) >= 0.05 else "0.0"


def _drift(overlaps: Overlaps) -> str:
    """Drift with twice its standard error, which covers about 95%."""
    if not math.isfinite(overlaps.drift):
        return "-"
    return f"{_num(overlaps.drift, sign=True)} \xb1 {2 * overlaps.drift_error:.3f}"


def _pct_of(value: float, level: float, *, sign: bool = False) -> str:
    if not math.isfinite(value) or not level:
        return "-"
    return f"{_num(100.0 * value / level, 1, sign=sign)}%"


def _pdf_text(text: str) -> str:
    """The built-in PDF fonts only hold Latin-1; a folder name may hold more."""
    return text.encode("latin-1", "replace").decode("latin-1")


# ---------------------------------------------------------------------------
# Page 1: summary
# ---------------------------------------------------------------------------


def _page_summary(pdf: _PDF, stats: QAStats, findings: Sequence[Finding]) -> None:
    pdf.add_page()
    pdf.text_block("Calibration quality report", size=22, style="B", colour=_NAVY)
    pdf.ln(1)
    pdf.text_block(
        f"Mavic 3M flight of {_local(stats, '%d %B %Y')}", size=12, colour=_MUTED
    )
    pdf.ln(4)

    level, sentence = _verdict(findings)
    pdf.set_fill_color(*_rgb(_LEVEL_STYLE[level][1]))
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=13)
    pdf.cell(
        _WIDTH, 12, f"  {sentence}", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT
    )

    pdf.heading("Checks")
    pdf.set_draw_color(*_rgb(_LINE))
    for f in findings:
        _finding_row(pdf, f)

    advice = [f for f in findings if f.advice]
    if advice:
        pdf.heading("What to do")
        for f in advice:
            pdf.text_block(f.subject, style="B")
            pdf.text_block(f.advice)
            pdf.ln(1.5)

    pdf.heading("This flight")
    for key, value in _facts(stats):
        pdf.set_font("Helvetica", size=9.5)
        pdf.set_text_color(*_rgb(_MUTED))
        pdf.cell(45, 5.4, key)
        pdf.set_text_color(*_rgb(_INK))
        pdf.multi_cell(
            _WIDTH - 45, 5.4, _pdf_text(value), align="L",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )


def _finding_row(pdf: _PDF, f: Finding) -> None:
    top = pdf.get_y() + 1.6
    pdf.set_y(top)
    pdf.pill(f.level)
    pdf.set_xy(pdf.l_margin + 27, top)
    pdf.set_font("Helvetica", style="B", size=9.5)
    pdf.set_text_color(*_rgb(_INK))
    pdf.cell(46, 5.6, f.subject)
    pdf.set_font("Helvetica", size=9.5)
    if f.page is not None:
        pdf.set_xy(pdf.l_margin + _WIDTH - 16, top)
        pdf.set_text_color(*_rgb(_MUTED))
        pdf.cell(16, 5.6, f"page {f.page}", align="R")
        pdf.set_text_color(*_rgb(_INK))
    pdf.set_xy(pdf.l_margin + 73, top)
    pdf.multi_cell(
        _WIDTH - 90, 5.6, f.text, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT
    )
    y = pdf.get_y() + 1.6
    pdf.line(pdf.l_margin, y, pdf.l_margin + _WIDTH, y)
    pdf.set_y(y)


def _local(stats: QAStats, form: str) -> str:
    assert stats.start is not None
    return stats.start.astimezone().strftime(form)


def _facts(stats: QAStats) -> list[tuple[str, str]]:
    photos = stats.flight.photos
    end = photos[-1].time.astimezone().strftime("%H:%M")
    length = stats.minutes(photos[-1].time)
    per_band = Counter(p.band for p in photos)
    formats = {
        "float32": "Float32",
        "uint16": "UInt16 (reflectance = value / 65535)",
    }
    modes = {
        CalibrationMode.HYBRID: "Panel and sun sensor (hybrid)",
        CalibrationMode.PANEL_ONLY: "Panel only",
        CalibrationMode.DLS_ONLY: "Sun sensor only (relative values)",
    }
    facts = [
        (
            "Time",
            f"{_local(stats, '%H:%M')} to {end}, {length:.0f} minutes "
            "(clock of the computer that made this report)",
        ),
        ("Photos", ", ".join(f"{b} {per_band[b]}" for b in BAND_ORDER if per_band[b])),
        ("Height", f"{np.median([p.height for p in photos]):.0f} m above take-off"),
        ("Calibration", modes[stats.mode]),
        ("Files read", ", ".join(sorted({formats.get(p.dtype, p.dtype)
                                         for p in photos}))),
    ]
    if stats.certificate is not None and stats.absolute:
        issued = stats.certificate.calibration_date
        late = " (after this flight)" if issued > _local(stats, "%Y-%m-%d") else ""
        facts.append(
            (
                "Panel",
                f"{stats.certificate.panel_serial}, certificate dated {issued}{late}",
            )
        )
    facts.append(("Folder", str(stats.calibrated_dir)))
    return facts


# ---------------------------------------------------------------------------
# Page 2: panel
# ---------------------------------------------------------------------------


def _page_panel(pdf: _PDF, stats: QAStats, finding: Finding) -> None:
    pdf.topic("Reflectance panel", finding)
    if not stats.panel:
        if stats.absolute:
            pdf.text_block(
                "To fill this page in, make the report with the panel certificate and "
                "both panel folders."
            )
        return
    pdf.text_block(
        "The panel factor turns the camera's relative reading into reflectance: "
        "factor = certificate reflectance / panel reading. It is measured before and "
        "after the flight, and each photo gets a value in between according to its "
        "time. The size of the factor means nothing by itself. What matters is how "
        "much it changed."
    )
    pdf.ln(3)
    pdf.rows(
        ["Band", "Certificate reflectance", "Factor before", "Factor after", "Change"],
        [
            [
                p.band,
                _num(p.certificate, 4),
                _num(p.before, 2),
                _num(p.after, 2),
                "-" if p.change_pct is None else f"{p.change_pct:+.1f}%",
            ]
            for p in stats.panel
        ],
        [36, 42, 34, 34, 34],
    )
    changed = [p for p in stats.panel if p.change_pct is not None]
    if changed:
        pdf.heading("Change in the panel factor, before to after")
        pdf.figure(_draw_panel(changed))
        pdf.text_block(
            f"Dashed lines: {_PANEL_NOTE_PCT:.0f}% is worth noting, "
            f"{_PANEL_CHECK_PCT:.0f}% needs checking. A change in all bands together "
            "points to light, shadow or a tilted drone at the panel. A change in one "
            "band points to that band's outline.",
            size=8.5,
            colour=_MUTED,
        )


def _draw_panel(changes: Sequence[PanelChange]) -> Figure:
    fig, axes = _figure(2.3, 1, 1)
    ax = axes[0, 0]
    values = [p.change_pct or 0.0 for p in changes]
    y = np.arange(len(changes))[::-1]
    ax.barh(y, values, height=0.5, color=[_BAND_COLOURS[p.band] for p in changes])
    for yi, v in zip(y, values, strict=True):
        ax.annotate(
            f"{v:+.1f}%", (v, yi), xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points", va="center",
            ha="left" if v >= 0 else "right", fontsize=8.5, color=_INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    limit = max(12.0, 1.25 * max(abs(v) for v in values))
    for mark in (_PANEL_NOTE_PCT, _PANEL_CHECK_PCT):
        for x in (-mark, mark):
            ax.axvline(x, color=_MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    ax.axvline(0, color=_INK, linewidth=0.8)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.6, len(changes) - 0.4)
    ax.set_yticks(y, [p.band for p in changes])
    ax.set_xlabel("Change in panel factor (%)")
    _style(ax)
    ax.tick_params(axis="y", labelsize=9, labelcolor=_INK)
    return fig


# ---------------------------------------------------------------------------
# Page 3: spatial consistency
# ---------------------------------------------------------------------------


def _page_spatial(pdf: _PDF, stats: QAStats, finding: Finding) -> None:
    pdf.topic("Spatial consistency", finding)
    pdf.text_block(
        "Does the same ground get the same reflectance in every photo that shows it? "
        "Neighbouring photos overlap, so each photo is compared with its neighbours "
        "over the ground they share."
    )
    pdf.ln(2)
    if stats.overlaps:
        pdf.rows(
            ["Band", "Photos", "Typical difference", "as %", "95% are within",
             f"Photos off by > {TOLERANCE:.2f}"],
            [
                [
                    b,
                    str(o.n_photos),
                    _num(o.typical),
                    _pct_of(o.typical, o.level),
                    _num(o.within_95),
                    str(_n_odd(o)) if stats.absolute else "-",
                ]
                for b, o in stats.overlaps.items()
            ],
            [26, 20, 36, 22, 34, 42],
        )
        pdf.heading("Each photo compared with its neighbours")
        pdf.figure(_draw_maps(stats))
        pdf.text_block(
            "Each dot is a photo, seen from above with north up. Stripes along the "
            "flight lines mean that the light changed or that plants look different "
            "from the other direction. A patch of one colour is often cloud shadow.",
            size=8.5,
            colour=_MUTED,
        )
        names = _odd_names(stats)
        if names:
            pdf.text_block(f"Stand out most: {names}", size=8.5, colour=_MUTED)
    if stats.frames:
        pdf.heading("The average photo: is it even from centre to corner?")
        pdf.figure(_draw_frames(stats.frames))
        pdf.text_block(
            "All photos of a band averaged. Straight stripes are crop rows or plots "
            "that line up with the flight lines. Rings or dark corners are "
            "vignetting that was not fully corrected (DJI Eq. 7-8). "
            "A smooth slope from one side to the other is normal sun-angle effect. "
            "This part has no pass limit.",
            size=8.5,
            colour=_MUTED,
        )


def _odd_names(stats: QAStats, most: int = 3) -> str:
    """File names of the photos furthest from their neighbours, worst first."""
    if not stats.absolute:
        return ""
    odd = [
        (abs(float(offset)), photo.name)
        for band, overlaps in stats.overlaps.items()
        for photo, offset in zip(
            stats.used[band], overlaps.photo_offsets(), strict=True
        )
        if abs(offset) > TOLERANCE
    ]
    return ", ".join(_pdf_text(name) for _, name in sorted(odd, reverse=True)[:most])


def _map_limit(stats: QAStats, overlaps: Overlaps) -> float:
    return 2 * TOLERANCE if stats.absolute else max(0.2 * overlaps.level, 1e-6)


def _draw_maps(stats: QAStats) -> Figure:
    bands = list(stats.overlaps)
    every = [p for b in bands for p in stats.used[b]]
    east, north = [p.east for p in every], [p.north for p in every]
    pad = 0.05 * max(np.ptp(east), np.ptp(north), 20.0)
    wide = np.ptp(east) + 2 * pad
    high = np.ptp(north) + 2 * pad
    cols = min(len(bands), 2)
    rows = math.ceil(len(bands) / cols)
    fig, axes = _figure(2.1 * rows, rows, cols, sharex=True, sharey=True)
    for ax in axes.flat[len(bands) :]:
        ax.set_visible(False)
    image = None
    for ax, band in zip(axes.flat, bands, strict=False):
        overlaps, photos = stats.overlaps[band], stats.used[band]
        offsets = overlaps.photo_offsets()
        known = np.isfinite(offsets)
        x = np.array([p.east for p in photos])
        y = np.array([p.north for p in photos])
        size = float(np.clip(2500 / len(photos), 3, 26))
        ax.scatter(x[~known], y[~known], s=size, facecolors="none",
                   edgecolors=_MUTED, linewidths=0.5)
        limit = _map_limit(stats, overlaps)
        image = ax.scatter(
            x[known], y[known], c=offsets[known] / limit, s=size, cmap=_DIVERGING,
            vmin=-1, vmax=1, edgecolors="#8b98a3", linewidths=0.25,
        )
        _style(ax, band)
        ax.set_aspect("equal")
        ax.set_xlim(min(east) - pad, min(east) - pad + wide)
        ax.set_ylim(min(north) - pad, min(north) - pad + high)
        ax.locator_params(nbins=5)
    for ax in axes[-1]:
        ax.set_xlabel("metres east")
    for ax in axes[:, 0]:
        ax.set_ylabel("metres north")
    assert image is not None
    bar = fig.colorbar(image, ax=axes, shrink=0.8, aspect=18, pad=0.01)
    marks = [-1.0, -0.5, 0.0, 0.5, 1.0]
    bar.set_ticks(marks)
    if stats.absolute:
        bar.set_ticklabels([f"{2 * TOLERANCE * m:+.2f}" if m else "0" for m in marks])
        bar.set_label("brighter (+) or darker (-)\nin reflectance", fontsize=8,
                      color=_MUTED)
    else:
        bar.set_ticklabels([f"{20 * m:+.0f}%" if m else "0" for m in marks])
        bar.set_label("brighter (+) or darker (-)", fontsize=8, color=_MUTED)
    bar.ax.tick_params(labelsize=7.5, colors=_MUTED, length=2)
    bar.outline.set_visible(False)
    return fig


def _draw_frames(frames: dict[str, Frame]) -> Figure:
    fig, axes = _figure(1.55, 1, len(frames))
    limit = max(
        5.0, *(float(np.nanpercentile(np.abs(f.blocks), 99)) for f in frames.values())
    )
    image = None
    for ax, (band, frame) in zip(axes[0], frames.items(), strict=True):
        image = ax.imshow(frame.blocks, cmap=_DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(band, fontsize=9, fontweight="bold", color=_INK, loc="left")
        ax.set_xlabel(f"corners {_signed(frame.corner_pct)}%", fontsize=8, color=_INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(_LINE)
    assert image is not None
    bar = fig.colorbar(image, ax=axes, shrink=0.85, aspect=12, pad=0.01)
    bar.set_label("% from average", fontsize=8, color=_MUTED)
    bar.ax.tick_params(labelsize=7.5, colors=_MUTED, length=2)
    bar.outline.set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# Page 4: temporal consistency
# ---------------------------------------------------------------------------


def _page_temporal(pdf: _PDF, stats: QAStats, finding: Finding) -> None:
    pdf.topic("Temporal consistency", finding)
    pdf.text_block(
        "Did the result stay the same from the first photo to the last? Neighbouring "
        "flight lines show the same ground some minutes apart. If the calibration "
        "followed the light, the ground keeps the same reflectance. This page covers "
        "this flight only, not other dates."
    )
    pdf.ln(2)
    light = _sunlight(stats)
    if stats.overlaps:
        pdf.rows(
            ["Band", "Typical difference on later line", "Drift over flight",
             "as %", "Sunlight range"],
            [
                [
                    b,
                    _num(o.revisit_typical),
                    _drift(o),
                    _pct_of(o.drift, o.level, sign=True),
                    f"{np.ptp(light[b][1]):.0f}%" if b in light else "-",
                ]
                for b, o in stats.overlaps.items()
            ],
            [26, 56, 36, 24, 38],
        )

    revisited = {b: o for b, o in stats.overlaps.items() if o.revisits.any()}
    if revisited:
        pdf.heading("The same ground, photographed again later")
        pdf.figure(_draw_revisits(stats, revisited))
        note = (
            f"The grey band is the project's {TOLERANCE:.2f} limit for unchanged "
            "ground. "
            if stats.absolute
            else ""
        )
        pdf.text_block(
            "Each dot compares two photos of the same ground from different flight "
            f"lines. {note}The line is the middle value; if it moves steadily away "
            "from zero, the result drifted. A steady change from line to line is taken "
            "as an effect of viewing angle or flight direction and is left out here "
            "and in the drift. The first column of the table still includes it.",
            size=8.5,
            colour=_MUTED,
        )
    if light:
        pdf.heading("Sunlight measured by the drone")
        pdf.figure(_draw_series(stats, light, "% of flight median"))
        pdf.text_block(
            "Irregular dips are usually clouds. Regular steps that follow the flight "
            "lines come from the drone leaning, not from the light. "
            + (
                "Panel-only mode does not correct for them, so any change here goes "
                "straight into the result."
                if stats.mode is CalibrationMode.PANEL_ONLY
                else "The calibration divides by this reading (DJI Eq. 4), so changes "
                "in the light should not show up in the chart above."
            ),
            size=8.5,
            colour=_MUTED,
        )
    factors = _factor_series(stats)
    if factors:
        pdf.heading("Panel factor used for each photo")
        pdf.figure(_draw_series(stats, factors, "% change", panels=True))
        pdf.text_block(
            "A straight line between the panel readings before and after the flight. "
            "Nothing is measured in between, so it cannot follow a sudden change.",
            size=8.5,
            colour=_MUTED,
        )


_Series = dict[str, tuple[np.ndarray, np.ndarray]]


def _sunlight(stats: QAStats) -> _Series:
    series = {}
    for band in BAND_ORDER:
        photos = [p for p in stats.flight.of_band(band) if p.irradiance > 0]
        if len(photos) < 2:
            continue
        value = np.array([p.irradiance for p in photos])
        minutes = np.array([stats.minutes(p.time) for p in photos])
        series[band] = (minutes, 100.0 * value / np.median(value))
    return series


def _factor_series(stats: QAStats) -> _Series:
    """Percent change of the panel factor since the panel photo or first photo."""
    if not stats.absolute:
        return {}
    before = {p.band: p.before for p in stats.panel}
    series = {}
    for band in BAND_ORDER:
        points = [
            (stats.minutes(p.time), p.rho)
            for p in stats.flight.of_band(band)
            if p.rho is not None
        ]
        if len(points) < 2:
            continue
        t, rho = np.array(points).T
        series[band] = (t, 100.0 * (rho / (before.get(band) or rho[0]) - 1.0))
    return series


def _draw_revisits(stats: QAStats, overlaps: dict[str, Overlaps]) -> Figure:
    fig, axes = _figure(1.95, 1, len(overlaps), sharex=True, sharey=stats.absolute)
    rng = np.random.default_rng(0)
    for ax, (band, o) in zip(axes[0], overlaps.items(), strict=True):
        use = o.revisits
        gap, diff = o.gap_s[use] / 60.0, o.adjusted
        limit = _map_limit(stats, o)
        if stats.absolute:
            ax.axhspan(-TOLERANCE, TOLERANCE, color="#e9eef2", linewidth=0, zorder=0)
        ax.axhline(0, color=_MUTED, linewidth=0.7)
        shown = rng.permutation(gap.size)[:1500]
        ax.scatter(gap[shown], np.clip(diff[shown], -limit, limit), s=3, alpha=0.35,
                   color=_BAND_COLOURS[band], linewidths=0)
        middle = _binned_median(gap, diff)
        ax.plot(*middle, color=_INK, linewidth=1.6)
        ax.set_ylim(-1.05 * limit, 1.05 * limit)
        ax.set_xlim(left=0)
        ax.set_xlabel("minutes between photos")
        _style(ax, band)
    axes[0, 0].set_ylabel("later minus earlier\n(reflectance)")
    return fig


def _binned_median(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of y in up to 8 groups of equal size along x."""
    order = np.argsort(x)
    groups = np.array_split(order, max(1, min(8, x.size // 10)))
    return (
        np.array([np.median(x[g]) for g in groups]),
        np.array([np.median(y[g]) for g in groups]),
    )


def _draw_series(
    stats: QAStats, series: _Series, label: str, *, panels: bool = False
) -> Figure:
    fig, axes = _figure(1.5, 1, len(series), sharex=True, sharey=True)
    changes = {p.band: p.change_pct for p in stats.panel}
    for ax, (band, (t, value)) in zip(axes[0], series.items(), strict=True):
        ax.plot(t, value, color=_BAND_COLOURS[band], linewidth=1.4)
        if panels and band in stats.pre and band in stats.post:
            ends = [stats.minutes(c[band].capture_time) for c in (stats.pre,
                                                                  stats.post)]
            change = changes.get(band)
            if change is not None:
                ax.plot(ends, [0.0, change], "o", color=_INK, markersize=4)
        ax.margins(x=0.08, y=0.12)
        ax.grid(axis="y", color=_LINE, linewidth=0.6)
        ax.set_xlabel("minutes into flight")
        _style(ax, band)
    axes[0, 0].set_ylabel(label)
    low, high = axes[0, 0].get_ylim()
    if high - low < 4:  # do not blow up a steady line until it looks dramatic
        middle = (high + low) / 2
        axes[0, 0].set_ylim(middle - 2, middle + 2)
    return fig


# ---------------------------------------------------------------------------
# Page 5: reflectance values
# ---------------------------------------------------------------------------


def _page_values(pdf: _PDF, stats: QAStats, finding: Finding) -> None:
    pdf.topic("Reflectance values", finding)
    values = {b: v for b, v in stats.flight.values.items() if v.pixels.n}
    values = {b: values[b] for b in BAND_ORDER if b in values}
    if not values:
        return
    uint16 = any(p.dtype == "uint16" for p in stats.flight.photos)
    pdf.rows(
        ["Band", "Photos sampled", "Mean", "Spread (SD)", "Below 0",
         "At or above 1" if uint16 else "Above 1"],
        [
            [
                b,
                str(v.n_photos),
                _num(v.pixels.mean),
                _num(v.pixels.std),
                f"{v.pct_below:.2f}%",
                f"{v.pct_above:.2f}%",
            ]
            for b, v in values.items()
        ],
        [30, 34, 26, 30, 28, 32],
    )
    pdf.heading("How the pixels are distributed")
    pdf.figure(_draw_histograms(stats))

    cover = stats.flight.cover
    if cover.n_captures and cover.plants["NIR"].n + cover.other["NIR"].n:
        pdf.heading("Plants and other ground")
        bands = [b for b in BAND_ORDER if cover.plants[b].n or cover.other[b].n]
        pdf.rows(
            ["Band", "Plants, mean", "SD", "Other ground, mean", "SD"],
            [
                [
                    b,
                    _num(cover.plants[b].mean),
                    _num(cover.plants[b].std),
                    _num(cover.other[b].mean),
                    _num(cover.other[b].std),
                ]
                for b in bands
            ],
            [36, 36, 30, 48, 30],
        )
        text = (
            f"Plants are pixels with NDVI above {NDVI_THRESHOLD:.2f}: "
            f"{cover.plant_pct:.0f}% of the {cover.n_captures} captures sampled. "
            "The rest is soil, gravel, residue and anything else. The bands are not "
            "aligned to each other yet, so edges are mixed."
        )
        if stats.absolute:
            text += (
                " As a rough guide, plants are about 0.4-0.7 in NIR and 0.05-0.15 "
                "in Red, and bare soil is about 0.20-0.35 in all bands. These ranges "
                "are not part of the checks."
            )
        pdf.text_block(text, size=8.5, colour=_MUTED)


def _draw_histograms(stats: QAStats) -> Figure:
    values = stats.flight.values
    bands = [b for b in BAND_ORDER if b in values]
    # Common horizontal scale that ends where the brightest band runs out.
    top = 0.05
    for b in bands:
        v = values[b]
        share = np.cumsum(v.counts) / max(v.counts.sum(), 1)
        last = int(np.searchsorted(share, 0.995)) + 1
        top = max(top, float(v.edges[min(last, v.edges.size - 1)]))
    fig, axes = _figure(2.0, 1, len(bands), sharex=True)
    for ax, band in zip(axes[0], bands, strict=True):
        v = values[band]
        ax.stairs(100.0 * v.counts / max(v.counts.sum(), 1), v.edges, fill=True,
                  color=_BAND_COLOURS[band], alpha=0.85)
        ax.axvline(v.pixels.mean, color=_INK, linewidth=1.2)
        ax.annotate(f"mean {v.pixels.mean:.3f}", (v.pixels.mean, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(3, -8),
                    textcoords="offset points", fontsize=7.5, color=_INK)
        ax.set_xlim(0, top)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_xlabel("reflectance")
        _style(ax, band)
    axes[0, 0].set_ylabel("% of pixels")
    return fig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_qa_report(
    calibrated_dir: Path,
    output_path: Path,
    *,
    results: list[CalibrationResult] | None = None,
    panel_certificate: PanelCertificate | None = None,
    pre_captures: dict[str, PanelCapture] | None = None,
    post_captures: dict[str, PanelCapture] | None = None,
    mode: CalibrationMode = CalibrationMode.HYBRID,
    sample_every: int = 5,
    n_failed: int = 0,
) -> Path:
    """Write the quality report for a folder of calibrated photos.

    Args:
        calibrated_dir: Folder of *_REFL.TIF files, Float32 or UInt16.
        output_path:    Where to write the PDF.
        results:        Results of the run. If given, only its files are reported.
        panel_certificate: Panel certificate used during calibration.
        pre_captures:   Pre-flight panel captures keyed by band name.
        post_captures:  Post-flight panel captures keyed by band name.
        mode:           Used only for files that do not record their own mode.
        sample_every:   Use every N-th capture for the pixel distributions. The
                        consistency pages always use all photos.
        n_failed:       Photos that failed and so have no entry in ``results``.

    Raises:
        FileNotFoundError: no such folder, or no calibrated photos in it.
    """
    if not calibrated_dir.is_dir():
        raise FileNotFoundError(f"Calibrated directory not found: {calibrated_dir}")

    log.info("Reading calibrated photos in %s", calibrated_dir)
    stats = _build_stats(
        calibrated_dir,
        results=results,
        panel_certificate=panel_certificate,
        pre_captures=pre_captures or {},
        post_captures=post_captures or {},
        mode=mode,
        sample_every=sample_every,
        n_failed=n_failed,
    )
    findings = _findings(stats)
    by_page = {f.page: f for f in findings if f.page is not None}

    pdf = _PDF(
        f"Calibration quality report, {_local(stats, '%Y-%m-%d')}. "
        f"m3m-radcal {_VERSION}, made {datetime.now().astimezone():%Y-%m-%d %H:%M}"
    )
    _page_summary(pdf, stats, findings)
    _page_panel(pdf, stats, by_page[_PANEL_PAGE])
    _page_spatial(pdf, stats, by_page[_SPATIAL_PAGE])
    _page_temporal(pdf, stats, by_page[_TEMPORAL_PAGE])
    _page_values(pdf, stats, by_page[_VALUES_PAGE])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    log.info("Quality report written: %s", output_path)
    return output_path
