"""Quality assessment reporting for m3m-radcal calibration runs.

Usage (from code)::

    from m3m_radcal.qa import generate_qa_report
    report_path = generate_qa_report(
        calibrated_dir=Path("calibrated/"),
        output_path=Path("qa_report.pdf"),
        results=calibration_results,
        panel_certificate=certificate,
        pre_captures=pre_captures,
        post_captures=post_captures,
        mode=CalibrationMode.HYBRID,
    )

Usage (CLI-only, no CalibrationResult objects)::

    report_path = generate_qa_report(
        calibrated_dir=Path("calibrated/"),
        output_path=Path("qa_report.pdf"),
    )
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
from fpdf import FPDF, XPos, YPos
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from m3m_radcal.calibration import CalibrationMode, CalibrationResult
from m3m_radcal.metadata import read_metadata_batch
from m3m_radcal.panel import PanelCapture, PanelCertificate, _mad_filter, _polygon_mask

log = logging.getLogger(__name__)

_VERSION = "0.1.0"
_BAND_ORDER: list[str] = ["Green", "Red", "RedEdge", "NIR"]

# Matplotlib colours per band (normalised 0-1 for mpl, 0-255 for fpdf2)
_BAND_MPL: dict[str, str] = {
    "Green":   "#00a000",
    "Red":     "#dc2828",
    "RedEdge": "#dc8200",
    "NIR":     "#6432c8",
}
_BAND_RGB: dict[str, tuple[int, int, int]] = {
    "Green":   (0,   160,   0),
    "Red":     (220,  40,  40),
    "RedEdge": (220, 130,   0),
    "NIR":     (100,  50, 200),
}

# QA thresholds
_REFL_MIN = 0.0
_REFL_MAX = 1.0
_RED_OUTLIER_PCT  = 10.0   # >10 % pixels outside 0-1 → red flag
_YELLOW_OUTLIER_PCT = 5.0  # 5-10 % → yellow flag
_PANEL_RED    = 0.05        # rho pre/post diff > 5 % → red
_PANEL_YELLOW = 0.02        # rho pre/post diff 2-5 % → yellow


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class BandHistogram:
    band: str
    counts: np.ndarray
    bin_edges: np.ndarray
    n_images_sampled: int
    n_pixels: int
    pct_below_zero: float
    pct_above_one: float
    mean: float
    std: float


@dataclass
class QAStats:
    generated_at: datetime
    calibrated_dir: Path
    mode: CalibrationMode
    n_images: int              # total unique images (all bands combined)
    n_succeeded: int
    n_failed: int
    n_attitude_suspect: int
    flight_date: str           # "YYYY-MM-DD" or "unknown"
    band_histograms: dict[str, BandHistogram]
    panel_certificate: PanelCertificate | None
    pre_captures: dict[str, PanelCapture]
    post_captures: dict[str, PanelCapture]
    results: list[CalibrationResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Data gathering
# ---------------------------------------------------------------------------


def _compute_band_histograms(
    calibrated_dir: Path,
    sample_every: int = 5,
    n_bins: int = 80,
) -> dict[str, BandHistogram]:
    """Sample *_REFL.TIF files and compute per-band reflectance histograms.

    Reads every ``sample_every``-th image per band to keep memory usage low.
    """
    tiffs = sorted(calibrated_dir.glob("*_REFL.TIF"))
    if not tiffs:
        tiffs = sorted(calibrated_dir.glob("*_REFL.tif"))

    # One batched exiftool call to group files by band (avoids per-file subprocess overhead)
    band_tiffs: dict[str, list[Path]] = {b: [] for b in _BAND_ORDER}
    try:
        all_md = read_metadata_batch(tiffs)
        for md in all_md:
            if md.band_name in band_tiffs:
                band_tiffs[md.band_name].append(md.file_path)
    except Exception:
        return {}

    histograms: dict[str, BandHistogram] = {}
    hist_range = (-0.05, 1.05)

    for band in _BAND_ORDER:
        paths = band_tiffs[band][::sample_every]
        if not paths:
            continue

        pixel_chunks: list[np.ndarray] = []
        for p in paths:
            try:
                with rasterio.open(p) as src:
                    data = src.read(1).astype(np.float32)
                    nd = src.nodata
                mask = (data != nd) if nd is not None else np.ones(data.shape, bool)
                valid = data[mask].ravel()
                if valid.size > 0:
                    pixel_chunks.append(valid)
            except Exception:
                continue

        if not pixel_chunks:
            continue

        all_px = np.concatenate(pixel_chunks)
        n = len(all_px)
        pct_lo = 100.0 * float(np.sum(all_px < _REFL_MIN)) / n if n else 0.0
        pct_hi = 100.0 * float(np.sum(all_px > _REFL_MAX)) / n if n else 0.0
        clipped = np.clip(all_px, *hist_range)
        counts, edges = np.histogram(clipped, bins=n_bins, range=hist_range)

        histograms[band] = BandHistogram(
            band=band,
            counts=counts,
            bin_edges=edges,
            n_images_sampled=len(paths),
            n_pixels=n,
            pct_below_zero=pct_lo,
            pct_above_one=pct_hi,
            mean=float(np.mean(all_px)),
            std=float(np.std(all_px)),
        )

    return histograms


def _build_stats(
    calibrated_dir: Path,
    *,
    results: list[CalibrationResult] | None,
    panel_certificate: PanelCertificate | None,
    pre_captures: dict[str, PanelCapture],
    post_captures: dict[str, PanelCapture],
    mode: CalibrationMode,
    sample_every: int,
) -> QAStats:
    """Aggregate all data needed for report generation."""
    if results:
        n_images = len(results)
        n_succeeded = sum(1 for r in results if r.success)
        n_failed = n_images - n_succeeded
        n_suspect = sum(1 for r in results if r.attitude_suspect)
        dates = sorted({r.capture_time.date() for r in results})
        flight_date = str(dates[0]) if dates else "unknown"
    else:
        tiffs = list(calibrated_dir.glob("*_REFL.TIF")) or list(
            calibrated_dir.glob("*_REFL.tif")
        )
        n_images = len(tiffs)
        n_succeeded = n_images
        n_failed = 0
        n_suspect = 0
        flight_date = "unknown"

    log.info("Sampling calibrated TIFFs for histograms (every %d)…", sample_every)
    band_histograms = _compute_band_histograms(calibrated_dir, sample_every=sample_every)

    return QAStats(
        generated_at=datetime.now(tz=UTC),
        calibrated_dir=calibrated_dir,
        mode=mode,
        n_images=n_images,
        n_succeeded=n_succeeded,
        n_failed=n_failed,
        n_attitude_suspect=n_suspect,
        flight_date=flight_date,
        band_histograms=band_histograms,
        panel_certificate=panel_certificate,
        pre_captures=pre_captures,
        post_captures=post_captures,
        results=results or [],
    )


# ---------------------------------------------------------------------------
# Final panel validation helpers
# ---------------------------------------------------------------------------


def _read_calibrated_panel_mean(
    capture: PanelCapture,
    calibrated_dir: Path,
) -> float | None:
    """Return mean reflectance of panel ROI read from a calibrated TIFF, or None.

    Searches calibrated_dir first, then the panel image's own directory.
    """
    stem = capture.image_path.stem
    for path in (
        calibrated_dir / (stem + "_REFL.TIF"),
        calibrated_dir / (stem + "_REFL.tif"),
        capture.image_path.parent / (stem + "_REFL.TIF"),
        capture.image_path.parent / (stem + "_REFL.tif"),
    ):
        if not path.exists():
            continue
        try:
            with rasterio.open(path) as src:
                data = src.read(1).astype(np.float32)
                nd = src.nodata
            valid = (data != nd) if nd is not None else np.ones(data.shape, dtype=bool)
            roi = _polygon_mask(data.shape, capture.roi_polygon)
            pixels = data[valid & roi]
            if pixels.size == 0:
                return None
            clean = pixels[_mad_filter(pixels)]
            return float(np.mean(clean)) if clean.size > 0 else None
        except Exception:
            log.debug("Could not read calibrated panel TIFF %s", path, exc_info=True)
    return None


@dataclass
class _FinalPanelEntry:
    band: str
    cert_val: float
    final_val: float
    delta: float
    source: str  # "calibrated TIFF" or "estimated (cross-val)"


def _compute_final_panel_entries(stats: QAStats) -> list[_FinalPanelEntry]:
    """Compute final calibrated panel reflectance per band.

    Tries calibrated TIFFs first (direct pixel read from output).
    Falls back to cross-validation: apply pre-flight rho to post measurement
    and vice versa, then average.  The cross-val value equals cert exactly
    when pre == post, and diverges proportionally to illumination change.
    """
    if not stats.panel_certificate:
        return []

    cert = stats.panel_certificate
    entries: list[_FinalPanelEntry] = []

    for band in _BAND_ORDER:
        cert_val = cert.reflectance.get(band)
        pre_cap = stats.pre_captures.get(band)
        post_cap = stats.post_captures.get(band)
        if cert_val is None or (pre_cap is None and post_cap is None):
            continue

        # Try calibrated TIFFs
        cal_means: list[float] = []
        for cap in filter(None, [pre_cap, post_cap]):
            m = _read_calibrated_panel_mean(cap, stats.calibrated_dir)
            if m is not None:
                cal_means.append(m)

        if cal_means:
            final_val = float(np.mean(cal_means))
            source = "calibrated TIFF"
        elif pre_cap and post_cap:
            # Cross-validation: cert * pre/post and cert * post/pre, averaged.
            # Non-circular; equals cert when pre_mean == post_mean.
            rho_pre = cert_val / pre_cap.mean_relative_reflectance
            rho_post = cert_val / post_cap.mean_relative_reflectance
            final_val = 0.5 * (
                pre_cap.mean_relative_reflectance * rho_post
                + post_cap.mean_relative_reflectance * rho_pre
            )
            source = "estimated (cross-val)"
        else:
            continue  # single capture only  - cannot cross-validate

        entries.append(_FinalPanelEntry(
            band=band,
            cert_val=cert_val,
            final_val=final_val,
            delta=abs(final_val - cert_val),
            source=source,
        ))

    return entries


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------


def _fig_to_bytes(fig: Figure) -> io.BytesIO:
    """Render a matplotlib Figure to PNG bytes without touching plt state."""
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf


def _overall_status(stats: QAStats) -> tuple[str, tuple[int, int, int]]:
    """Return (label, rgb) for the headline status badge."""
    red = stats.n_failed > 0
    yellow = False

    for bh in stats.band_histograms.values():
        bad = bh.pct_below_zero + bh.pct_above_one
        if bad > _RED_OUTLIER_PCT:
            red = True
        elif bad > _YELLOW_OUTLIER_PCT:
            yellow = True

    if stats.n_attitude_suspect > 0 and stats.n_images > 0:
        pct = 100 * stats.n_attitude_suspect / stats.n_images
        if pct > 10:
            yellow = True

    if red:
        return "NEEDS REVIEW", (200, 40, 40)
    if yellow:
        return "REVIEW RECOMMENDED", (220, 150, 0)
    return "PASS", (30, 160, 60)


class _PDF(FPDF):
    """FPDF subclass with shared header/footer."""

    def header(self) -> None:
        self.set_font("Helvetica", style="I", size=8)
        self.set_text_color(140, 140, 140)
        self.cell(
            0, 6, "m3m-radcal  ·  QA Report",
            new_x=XPos.RIGHT, new_y=YPos.TOP, align="L",
        )
        self.cell(
            0, 6, f"Page {self.page_no()}",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="R",
        )
        self.set_text_color(0, 0, 0)
        self.ln(1)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", style="I", size=7)
        self.set_text_color(160, 160, 160)
        self.cell(
            0, 8,
            f"Generated by m3m-radcal v{_VERSION}  ·  "
            f"{datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            align="C",
        )


def _section_header(pdf: _PDF, title: str) -> None:
    pdf.set_fill_color(55, 75, 130)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=10)
    pdf.cell(
        0, 7, f"  {title}",
        fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", size=9)
    pdf.ln(1)


def _kv(pdf: _PDF, key: str, value: str, key_w: int = 65) -> None:
    pdf.set_font("Helvetica", style="B", size=9)
    pdf.cell(key_w, 5, key, new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 5, value, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _placeholder_page(pdf: _PDF, title: str, note: str) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 12, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", style="I", size=10)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 6, note)
    pdf.set_text_color(0, 0, 0)


# ---------------------------------------------------------------------------
# Page 1 – Summary
# ---------------------------------------------------------------------------


def _page1_summary(pdf: _PDF, stats: QAStats) -> None:
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", style="B", size=20)
    pdf.cell(0, 12, "Quality Assessment Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 5, str(stats.calibrated_dir), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    # Overall status badge
    label, (r, g, b) = _overall_status(stats)
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=13)
    pdf.cell(0, 10, f"  Overall status:  {label}", fill=True,
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(5)

    # Flight summary
    _section_header(pdf, "Flight")
    _kv(pdf, "Date", stats.flight_date)
    _kv(pdf, "Calibration mode", stats.mode.value)
    bands_present = sorted(stats.band_histograms)
    _kv(pdf, "Bands", ", ".join(bands_present) if bands_present else "unknown")
    _kv(pdf, "Calibrated directory", str(stats.calibrated_dir))
    pdf.ln(3)

    # Processing summary
    _section_header(pdf, "Processing Summary")
    _kv(pdf, "Total images processed", str(stats.n_images))
    _kv(pdf, "Succeeded", str(stats.n_succeeded))
    _kv(pdf, "Failed", str(stats.n_failed))
    _kv(pdf, "DLS2 attitude-suspect", str(stats.n_attitude_suspect))
    pdf.ln(3)

    # Panel
    _section_header(pdf, "Panel")
    if stats.panel_certificate is not None:
        cert = stats.panel_certificate
        _kv(pdf, "Model / serial", cert.panel_serial)
        _kv(pdf, "Certification date", cert.calibration_date)
        for band in _BAND_ORDER:
            val = cert.reflectance.get(band)
            if val is not None:
                _kv(pdf, f"  {band}", f"{val:.4f}")
        n_pre  = len(stats.pre_captures)
        n_post = len(stats.post_captures)
        _kv(pdf, "Panel captures loaded", f"{n_pre} pre-flight, {n_post} post-flight")
    else:
        _kv(pdf, "Panel", "No certificate provided (DLS2-only or CLI mode)")
    pdf.ln(3)

    # Per-band outlier summary
    _section_header(pdf, "Reflectance Plausibility  (pixels outside 0.0 - 1.0)")
    pdf.set_font("Helvetica", style="B", size=9)
    for w, h_txt, align in [
        (40, "Band", "L"), (45, "Images sampled", "R"),
        (40, "Below 0.0", "R"), (40, "Above 1.0", "R"), (30, "Status", "C"),
    ]:
        pdf.cell(w, 6, h_txt, border="B", new_x=XPos.RIGHT, new_y=YPos.TOP, align=align)
    pdf.ln()

    pdf.set_font("Helvetica", size=9)
    for band in _BAND_ORDER:
        bh = stats.band_histograms.get(band)
        if bh is None:
            continue
        bad = bh.pct_below_zero + bh.pct_above_one
        if bad > _RED_OUTLIER_PCT:
            flag, fc = "FAIL", (220, 40, 40)
        elif bad > _YELLOW_OUTLIER_PCT:
            flag, fc = "WARN", (220, 150, 0)
        else:
            flag, fc = "PASS", (30, 160, 60)

        r2, g2, b2 = _BAND_RGB[band]
        pdf.set_text_color(r2, g2, b2)
        pdf.cell(40, 5, band, new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(45, 5, str(bh.n_images_sampled), align="R",
                 new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.cell(40, 5, f"{bh.pct_below_zero:.2f} %", align="R",
                 new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.cell(40, 5, f"{bh.pct_above_one:.2f} %", align="R",
                 new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_text_color(*fc)
        pdf.cell(30, 5, flag, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)

    pdf.ln(3)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        0, 5,
        "Histograms on Page 2 show full distributions. "
        "Values outside 0-1 are physically implausible for surface reflectance "
        "and indicate potential calibration issues.",
    )


# ---------------------------------------------------------------------------
# Page 2 – Reflectance distributions
# ---------------------------------------------------------------------------


def _page2_histograms(pdf: _PDF, stats: QAStats) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 12, "Reflectance Distributions", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    fig = Figure(figsize=(10, 8))
    axes = fig.subplots(2, 2)

    for idx, band in enumerate(_BAND_ORDER):
        ax = axes[idx // 2][idx % 2]
        bh = stats.band_histograms.get(band)
        color = _BAND_MPL[band]

        if bh is None:
            ax.text(0.5, 0.5, f"{band}\n(no data)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="gray")
            ax.set_title(band)
            continue

        bin_centres = 0.5 * (bh.bin_edges[:-1] + bh.bin_edges[1:])
        ax.bar(bin_centres, bh.counts, width=(bh.bin_edges[1] - bh.bin_edges[0]),
               color=color, alpha=0.7, linewidth=0)

        # Physical limits
        ax.axvline(0.0, color="black", linewidth=1.2, linestyle="--", label="0.0 / 1.0")
        ax.axvline(1.0, color="black", linewidth=1.2, linestyle="--")

        # Mean ± 1 std
        ax.axvline(bh.mean, color="navy", linewidth=1.5, linestyle="-",
                   label=f"mean={bh.mean:.3f}")
        ax.axvspan(bh.mean - bh.std, bh.mean + bh.std,
                   alpha=0.12, color="navy", label=f"±1σ={bh.std:.3f}")

        # Shade out-of-range regions
        ax.axvspan(-0.05, 0.0, alpha=0.15, color="red")
        ax.axvspan(1.0,  1.05, alpha=0.15, color="red")

        outlier_note = (
            f"{bh.pct_below_zero:.1f}% < 0  |  {bh.pct_above_one:.1f}% > 1"
        )
        ax.set_title(f"{band}", fontweight="bold", color=color, fontsize=11)
        ax.set_xlabel("Reflectance", fontsize=8)
        ax.set_ylabel("Pixel count (sampled)", fontsize=8)
        ax.set_xlim(-0.05, 1.05)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc="upper right")
        ax.text(0.02, 0.97, outlier_note, transform=ax.transAxes,
                fontsize=7, va="top", color="darkred")

    fig.suptitle(
        f"Based on every {stats.band_histograms.get(_BAND_ORDER[0], BandHistogram('', np.array([]), np.array([]), 0, 0, 0.0, 0.0, 0.0, 0.0)).n_images_sampled}"
        " sampled images per band  (red shading = out of physical range)",
        fontsize=8, y=0.01,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    buf = _fig_to_bytes(fig)
    pdf.image(buf, x=10, y=pdf.get_y(), w=190)
    pdf.ln(140)  # approximate figure height in mm at 190 mm wide

    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        0, 5,
        "Expected ranges for a mixed agricultural scene: "
        "NIR 0.35-0.70 (vegetation), 0.15-0.40 (bare soil). "
        "Red 0.02-0.12 (vegetation), 0.10-0.35 (bare soil). "
        "Values will vary with land cover - use as a sanity guide only.",
    )


# ---------------------------------------------------------------------------
# Page 3 – Panel validation
# ---------------------------------------------------------------------------


def _page3_panel(pdf: _PDF, stats: QAStats) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 12, "Panel Validation", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if not stats.panel_certificate:
        pdf.set_font("Helvetica", style="I", size=10)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(
            0, 6,
            "No panel certificate was provided (DLS2-only mode or CLI mode "
            "without --panel-config). Panel validation is not available.",
        )
        return

    cert = stats.panel_certificate
    pre  = stats.pre_captures
    post = stats.post_captures

    if not pre and not post:
        pdf.set_font("Helvetica", style="I", size=10)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 6, "No panel capture data available for validation.")
        return

    # --- Table ---
    _section_header(pdf, "Panel Consistency  (pre-flight vs post-flight)")
    pdf.ln(1)

    col_widths = [30, 32, 32, 32, 28, 28]
    headers    = ["Band", "Cert. value", "Pre mean_rel", "Post mean_rel", "Abs diff", "Status"]
    aligns     = ["L",    "R",          "R",           "R",            "R",        "C"]

    pdf.set_fill_color(190, 200, 225)
    pdf.set_font("Helvetica", style="B", size=8)
    for w, h_txt, align in zip(col_widths, headers, aligns):
        pdf.cell(w, 7, h_txt, border=1, fill=True,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align=align)
    pdf.ln()

    pdf.set_font("Helvetica", size=8)
    for band in _BAND_ORDER:
        pre_cap  = pre.get(band)
        post_cap = post.get(band)
        cert_val = cert.reflectance.get(band)

        if cert_val is None:
            continue

        pre_str  = f"{pre_cap.mean_relative_reflectance:.5f}"  if pre_cap  else "n/a"
        post_str = f"{post_cap.mean_relative_reflectance:.5f}" if post_cap else "n/a"

        if pre_cap and post_cap:
            diff = abs(
                pre_cap.mean_relative_reflectance
                - post_cap.mean_relative_reflectance
            )
            diff_str = f"{diff:.5f}"
            if diff > _PANEL_RED:
                flag, fc = "FAIL", (200, 40, 40)
            elif diff > _PANEL_YELLOW:
                flag, fc = "WARN", (200, 130, 0)
            else:
                flag, fc = "PASS", (30, 150, 50)
        else:
            diff_str = "n/a"
            flag, fc = "n/a", (120, 120, 120)

        r2, g2, b2 = _BAND_RGB[band]
        pdf.set_text_color(r2, g2, b2)
        pdf.cell(col_widths[0], 6, band, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
        pdf.set_text_color(0, 0, 0)
        pdf.cell(col_widths[1], 6, f"{cert_val:.4f}", border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_widths[2], 6, pre_str,  border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_widths[3], 6, post_str, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_widths[4], 6, diff_str, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.set_text_color(*fc)
        pdf.cell(col_widths[5], 6, flag, border=1,
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.set_text_color(0, 0, 0)

    pdf.ln(3)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        0, 5,
        "mean_rel is the panel's mean relative reflectance after the exposure / "
        "vignetting / DLS2 normalisation pipeline (Steps 1-5). "
        "Abs diff = |pre - post|. "
        "Thresholds: PASS < 0.02  |  WARN 0.02-0.05  |  FAIL > 0.05.",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(5)

    # --- Panel Validation  - Final Output (new) ---
    _section_header(pdf, "Panel Validation  - Final Output")
    pdf.ln(1)

    final_entries = _compute_final_panel_entries(stats)

    if not final_entries:
        pdf.set_font("Helvetica", style="I", size=9)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 6, "Insufficient data for final output validation.")
        pdf.set_text_color(0, 0, 0)
    else:
        from_tiffs = any(e.source == "calibrated TIFF" for e in final_entries)

        col_w2 = [30, 32, 35, 32, 28, 43]
        hdr2   = ["Band", "Cert value", "Final refl", "Delta", "Status", "Source"]
        aln2   = ["L",    "R",          "R",          "R",     "C",      "L"]
        pdf.set_fill_color(190, 200, 225)
        pdf.set_font("Helvetica", style="B", size=8)
        for w, h_txt, align in zip(col_w2, hdr2, aln2):
            pdf.cell(w, 7, h_txt, border=1, fill=True,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align=align)
        pdf.ln()

        pdf.set_font("Helvetica", size=8)
        for entry in final_entries:
            if entry.delta > _PANEL_RED:
                flag, fc = "FAIL", (200, 40, 40)
            elif entry.delta > _PANEL_YELLOW:
                flag, fc = "WARN", (200, 130, 0)
            else:
                flag, fc = "PASS", (30, 150, 50)
            r2, g2, b2 = _BAND_RGB[entry.band]
            pdf.set_text_color(r2, g2, b2)
            pdf.cell(col_w2[0], 6, entry.band, border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
            pdf.set_text_color(0, 0, 0)
            pdf.cell(col_w2[1], 6, f"{entry.cert_val:.4f}", border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
            pdf.cell(col_w2[2], 6, f"{entry.final_val:.4f}", border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
            pdf.cell(col_w2[3], 6, f"{entry.delta:.4f}", border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
            pdf.set_text_color(*fc)
            pdf.cell(col_w2[4], 6, flag, border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.set_text_color(100, 100, 100)
            pdf.cell(col_w2[5], 6, entry.source, border=1,
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="L")
            pdf.set_text_color(0, 0, 0)

        pdf.ln(2)
        pdf.set_font("Helvetica", style="I", size=8)
        pdf.set_text_color(100, 100, 100)
        if from_tiffs:
            pdf.multi_cell(
                0, 5,
                "Final refl = mean reflectance of panel ROI pixels read directly from "
                "calibrated output TIFFs. Points should lie on the y = x diagonal "
                "within ±0.02, confirming that the panel correction step (Step 6) "
                "produced correct absolute reflectance. "
                "Thresholds: PASS < 0.02  |  WARN 0.02-0.05  |  FAIL > 0.05.",
            )
        else:
            pdf.multi_cell(
                0, 5,
                "Calibrated panel TIFFs not found in output directory  - showing a "
                "cross-validation estimate instead (pre-flight panel scaled with post-flight "
                "factor, and vice versa, then averaged). This equals the certificate value "
                "exactly when illumination is stable; deviation reflects illumination change "
                "between panel captures. To enable direct pixel-level validation, include "
                "panel TIFFs in the input flight directory so they are calibrated alongside "
                "flight images. "
                "Thresholds: PASS < 0.02  |  WARN 0.02-0.05  |  FAIL > 0.05.",
            )
        pdf.set_text_color(0, 0, 0)
        pdf.ln(3)

        if len(final_entries) >= 2:
            fig2 = Figure(figsize=(5, 4.5))
            FigureCanvasAgg(fig2)
            ax2 = fig2.add_subplot(1, 1, 1)

            xs = [e.cert_val for e in final_entries]
            ys = [e.final_val for e in final_entries]
            pad = max(0.01, (max(xs) - min(xs)) * 0.3)
            lo2, hi2 = min(xs) - pad, max(xs) + pad
            x_fill = np.linspace(lo2, hi2, 100)

            ax2.fill_between(x_fill, x_fill - 0.05, x_fill + 0.05,
                             alpha=0.12, color="gold", label="±0.05 (WARN)")
            ax2.fill_between(x_fill, x_fill - 0.02, x_fill + 0.02,
                             alpha=0.25, color="green", label="±0.02 (PASS)")
            ax2.plot([lo2, hi2], [lo2, hi2], "k-", linewidth=1.2, label="y = x (ideal)")

            for entry in final_entries:
                ax2.scatter(entry.cert_val, entry.final_val,
                            color=_BAND_MPL[entry.band], s=100, zorder=5)
                ax2.annotate(entry.band, (entry.cert_val, entry.final_val),
                             textcoords="offset points", xytext=(6, 4),
                             fontsize=8, color=_BAND_MPL[entry.band])

            ax2.set_xlim(lo2, hi2)
            ax2.set_ylim(lo2, hi2)
            ax2.set_xlabel("Certificate reflectance", fontsize=9)
            ax2.set_ylabel("Final calibrated reflectance", fontsize=9)
            ax2.set_title("Panel Validation  - Final Output", fontsize=10)
            ax2.legend(fontsize=7, loc="upper left")
            ax2.grid(True, alpha=0.3)
            ax2.set_aspect("equal", adjustable="box")
            fig2.tight_layout()

            buf2 = _fig_to_bytes(fig2)
            page_w = pdf.w - pdf.l_margin - pdf.r_margin
            fig_w = 90
            pdf.image(buf2, x=pdf.l_margin + (page_w - fig_w) / 2,
                      y=pdf.get_y(), w=fig_w)
            pdf.ln(78)

    pdf.ln(5)

    # --- DLS2 Consistency Check (renamed; diagnostic only) ---
    _section_header(pdf, "DLS2 Consistency Check  (pre-panel-correction)")
    pdf.ln(2)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(
        0, 5,
        "This plot shows relative reflectance after DLS2/vignetting/exposure correction "
        "but BEFORE the panel-based scaling step. Scatter indicates band-dependent DLS2 "
        "errors that are corrected in Step 6. For final output validation, see the panel "
        "validation plot above and reflectance histograms on Page 2.",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    x_vals, y_vals, scatter_bands = [], [], []
    for band in _BAND_ORDER:
        cert_val = cert.reflectance.get(band)
        pre_cap  = pre.get(band)
        post_cap = post.get(band)
        if cert_val is None:
            continue
        if pre_cap and post_cap:
            y = 0.5 * (
                pre_cap.mean_relative_reflectance
                + post_cap.mean_relative_reflectance
            )
        elif pre_cap:
            y = pre_cap.mean_relative_reflectance
        elif post_cap:
            y = post_cap.mean_relative_reflectance
        else:
            continue
        x_vals.append(cert_val)
        y_vals.append(y)
        scatter_bands.append(band)

    if len(x_vals) >= 2:
        fig = Figure(figsize=(5, 4))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)

        for bnd, xv, yv in zip(scatter_bands, x_vals, y_vals):
            ax.scatter(xv, yv, color=_BAND_MPL[bnd], s=100, zorder=3, label=bnd)
            ax.annotate(bnd, (xv, yv), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color=_BAND_MPL[bnd])

        if x_vals and y_vals:
            slope = float(np.mean(np.array(y_vals) / np.array(x_vals)))
            x_line = np.linspace(min(x_vals) * 0.9, max(x_vals) * 1.1, 50)
            ax.plot(x_line, x_line * slope, "k--", linewidth=1,
                    label=f"fit (slope={slope:.3f})")

        ax.set_xlabel("Certificate reflectance", fontsize=9)
        ax.set_ylabel("Mean relative reflectance (pre+post avg)", fontsize=9)
        ax.set_title("DLS2 Consistency Check (pre-panel-correction)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        buf = _fig_to_bytes(fig)
        page_w = pdf.w - pdf.l_margin - pdf.r_margin
        fig_w = 90
        pdf.image(buf, x=pdf.l_margin + (page_w - fig_w) / 2,
                  y=pdf.get_y(), w=fig_w)
        pdf.ln(75)

        pdf.set_font("Helvetica", style="I", size=8)
        pdf.set_text_color(100, 100, 100)
        pdf.multi_cell(
            0, 5,
            "Points should be linearly correlated. The dashed line shows "
            "the least-squares fit through the origin. A slope near 1/rho "
            "is expected; deviation indicates inconsistency between the "
            "certificate and the DLS2 irradiance measurement.",
        )
        pdf.set_text_color(0, 0, 0)
    else:
        pdf.set_font("Helvetica", style="I", size=9)
        pdf.set_text_color(120, 120, 120)
        pdf.cell(0, 6, "Insufficient data for scatter plot (need >= 2 bands).",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)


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
) -> Path:
    """Generate a QA PDF report for a calibration run.

    Args:
        calibrated_dir: Directory of *_REFL.TIF files to analyse.
        output_path:    Where to write the PDF.
        results:        Optional CalibrationResult objects from the run.
                        If omitted, stats are inferred from the TIFFs on disk.
        panel_certificate: Panel certificate used during calibration.
        pre_captures:   Pre-flight panel captures keyed by band name.
        post_captures:  Post-flight panel captures keyed by band name.
        mode:           CalibrationMode used.
        sample_every:   Sample every N-th TIFF per band for histograms.

    Returns:
        Path to the written PDF.
    """
    if not calibrated_dir.is_dir():
        raise FileNotFoundError(f"Calibrated directory not found: {calibrated_dir}")

    log.info("Building QA statistics from %s …", calibrated_dir)
    stats = _build_stats(
        calibrated_dir,
        results=results,
        panel_certificate=panel_certificate,
        pre_captures=pre_captures or {},
        post_captures=post_captures or {},
        mode=mode,
        sample_every=sample_every,
    )

    log.info("Rendering PDF …")
    pdf = _PDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(left=15, top=15, right=15)

    _page1_summary(pdf, stats)
    _page2_histograms(pdf, stats)
    _page3_panel(pdf, stats)

    _placeholder_page(
        pdf,
        "Spatial Coverage  (Page 4)",
        "Thumbnail grid showing every Nth calibrated image, colour-coded by band.\n"
        "Will flag images with unusually high or low mean reflectance.\n\n"
        "Not yet implemented - planned for a future release.",
    )
    _placeholder_page(
        pdf,
        "Temporal Consistency  (Page 5)",
        "If panel captures span a significant time window, plots rho over time "
        "to detect illumination drift or sudden changes.\n\n"
        "Not yet implemented - planned for a future release.",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    log.info("QA report written: %s", output_path)
    return output_path
