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
from m3m_radcal.metadata import read_metadata_batch_lenient
from m3m_radcal.panel import PanelCapture, PanelCertificate, _mad_filter, _polygon_mask

log = logging.getLogger(__name__)

_VERSION = "0.2.0"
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
class VegSoilStats:
    """Per-band reflectance split by NDVI threshold into vegetation and soil."""
    ndvi_threshold: float
    veg_pct: float                    # % of sampled pixels classified as vegetation
    veg_mean: dict[str, float]        # band → mean reflectance for vegetation pixels
    veg_std:  dict[str, float]
    soil_mean: dict[str, float]
    soil_std:  dict[str, float]
    n_pairs_sampled: int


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
    veg_soil: VegSoilStats | None = None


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

    # One batched exiftool call to group files by band (avoids per-file
    # subprocess overhead)
    band_tiffs: dict[str, list[Path]] = {b: [] for b in _BAND_ORDER}
    try:
        all_md, failures = read_metadata_batch_lenient(tiffs)
    except Exception:
        log.exception(
            "Could not read metadata from calibrated TIFFs in %s — "
            "histograms will be empty", calibrated_dir,
        )
        return {}
    for path, reason in failures:
        log.warning("Skipping %s: %s", path.name, reason)
    for md in all_md:
        if md.band_name in band_tiffs:
            band_tiffs[md.band_name].append(md.file_path)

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


def _compute_veg_soil_stats(
    calibrated_dir: Path,
    sample_every: int = 15,
    ndvi_threshold: float = 0.20,
) -> VegSoilStats | None:
    """Separate vegetation from soil using NDVI and return per-band reflectance means.

    Pairs calibrated NIR and Red TIFFs, computes per-pixel NDVI, classifies
    pixels as vegetation (NDVI > threshold) or soil, then aggregates per-band
    reflectance for all four bands.  Subsamples every other pixel to keep
    memory use bounded.
    """
    suffix_by_band = {
        "Green": "MS_G", "Red": "MS_R", "RedEdge": "MS_RE", "NIR": "MS_NIR",
    }

    nir_tiffs = sorted(calibrated_dir.glob("*_MS_NIR_REFL.TIF"))[::sample_every]
    if not nir_tiffs:
        return None

    veg_acc:  dict[str, list[np.ndarray]] = {b: [] for b in suffix_by_band}
    soil_acc: dict[str, list[np.ndarray]] = {b: [] for b in suffix_by_band}
    n_pairs = 0

    for nir_p in nir_tiffs:
        stem = nir_p.stem.replace("_MS_NIR_REFL", "")
        red_p = nir_p.with_name(stem + "_MS_R_REFL.TIF")
        if not red_p.exists():
            continue
        try:
            with rasterio.open(nir_p) as src:
                nir = src.read(1).astype(np.float32)
                nd = src.nodata or -9999.0
            with rasterio.open(red_p) as src:
                red = src.read(1).astype(np.float32)
        except Exception:
            continue

        valid = (nir != nd) & (red != nd) & (nir > 0) & (red > 0)
        denom = np.where(valid, nir + red, 1.0)
        ndvi  = np.where(valid, (nir - red) / denom, -999.0)
        veg_mask  = valid & (ndvi >  ndvi_threshold)
        soil_mask = valid & (ndvi <= ndvi_threshold)
        n_pairs += 1

        for band, suffix in suffix_by_band.items():
            bp = nir_p.with_name(stem + f"_{suffix}_REFL.TIF")
            if not bp.exists():
                continue
            try:
                with rasterio.open(bp) as src:
                    data = src.read(1).astype(np.float32)
            except Exception:
                continue
            # Subsample every other pixel to limit memory
            px = data[::2, ::2]
            vm = veg_mask[::2, ::2]
            sm = soil_mask[::2, ::2]
            if vm.any():
                veg_acc[band].append(px[vm])
            if sm.any():
                soil_acc[band].append(px[sm])

    if n_pairs == 0:
        return None

    def _agg(
        acc: dict[str, list[np.ndarray]],
    ) -> tuple[dict[str, float], dict[str, float]]:
        means, stds = {}, {}
        for b, chunks in acc.items():
            if chunks:
                v = np.concatenate(chunks)
                means[b] = float(np.mean(v))
                stds[b]  = float(np.std(v))
            else:
                means[b] = float("nan")
                stds[b]  = float("nan")
        return means, stds

    veg_m, veg_s   = _agg(veg_acc)
    soil_m, soil_s = _agg(soil_acc)

    total_veg  = sum(a.size for chunks in veg_acc.values()  for a in chunks)
    total_soil = sum(a.size for chunks in soil_acc.values() for a in chunks)
    total = total_veg + total_soil
    veg_pct = 100.0 * total_veg / total if total > 0 else float("nan")

    return VegSoilStats(
        ndvi_threshold=ndvi_threshold,
        veg_pct=veg_pct,
        veg_mean=veg_m,
        veg_std=veg_s,
        soil_mean=soil_m,
        soil_std=soil_s,
        n_pairs_sampled=n_pairs,
    )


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
    band_histograms = _compute_band_histograms(
        calibrated_dir, sample_every=sample_every
    )

    log.info("Computing vegetation/soil separation (NDVI threshold)…")
    veg_soil = _compute_veg_soil_stats(calibrated_dir, sample_every=sample_every)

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
        veg_soil=veg_soil,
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
class _RhoEntry:
    band: str
    cert_val: float
    pre_relative: float | None   # DLS2-normalised mean from pre panel capture
    post_relative: float | None  # DLS2-normalised mean from post panel capture
    rho_pre: float | None        # cert / pre_relative
    rho_post: float | None       # cert / post_relative
    rho_drift_pct: float | None  # |rho_post - rho_pre| / rho_pre * 100


def _compute_rho_entries(stats: QAStats) -> list[_RhoEntry]:
    """Compute per-band rho values and drift between pre- and post-flight captures.

    Rho = cert / DLS2-relative is the multiplicative correction factor applied
    to each flight image.  Drift between pre- and post-rho reflects how much
    the irradiance changed across the flight; this is the actual calibration
    uncertainty reported on Page 3.
    """
    if not stats.panel_certificate:
        return []

    cert = stats.panel_certificate
    entries: list[_RhoEntry] = []

    for band in _BAND_ORDER:
        cert_val = cert.reflectance.get(band)
        pre_cap  = stats.pre_captures.get(band)
        post_cap = stats.post_captures.get(band)
        if cert_val is None or (pre_cap is None and post_cap is None):
            continue

        pre_rel  = pre_cap.mean_relative_reflectance  if pre_cap  else None
        post_rel = post_cap.mean_relative_reflectance if post_cap else None
        rho_pre  = cert_val / pre_rel  if pre_rel  else None
        rho_post = cert_val / post_rel if post_rel else None

        if rho_pre is not None and rho_post is not None:
            drift = abs(rho_post - rho_pre) / rho_pre * 100.0
        else:
            drift = None

        entries.append(_RhoEntry(
            band=band,
            cert_val=cert_val,
            pre_relative=pre_rel,
            post_relative=post_rel,
            rho_pre=rho_pre,
            rho_post=rho_post,
            rho_drift_pct=drift,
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

    first_bh = next(iter(stats.band_histograms.values()), None)
    n_sampled = first_bh.n_images_sampled if first_bh is not None else 0
    fig.suptitle(
        f"Based on {n_sampled} sampled images per band"
        "  (red shading = out of physical range)",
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
    pdf.cell(0, 12, "Panel Correction Quality", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if not stats.panel_certificate:
        pdf.set_font("Helvetica", style="I", size=10)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(
            0, 6,
            "No panel certificate was provided (DLS2-only mode or CLI mode "
            "without --panel-config). Panel validation is not available.",
        )
        return

    if not stats.pre_captures and not stats.post_captures:
        pdf.set_font("Helvetica", style="I", size=10)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 6, "No panel capture data available for validation.")
        return

    entries = _compute_rho_entries(stats)
    if not entries:
        pdf.set_font("Helvetica", style="I", size=9)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 6, "Insufficient data for panel validation.")
        return

    # --- intro blurb ---
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(
        0, 5,
        "Rho is the multiplicative correction factor that converts DLS2-relative "
        "reflectance to absolute surface reflectance (rho = cert / DLS2-relative). "
        "Pre- and post-flight rho values that agree closely indicate stable "
        "illumination across the flight and a trustworthy calibration. "
        "Drift between them quantifies the uncertainty introduced by changing "
        "sun angle or cloud cover; HYBRID mode interpolates rho linearly to "
        "compensate, but large drift increases per-image uncertainty.",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    # --- Table: rho consistency ---
    _section_header(pdf, "Rho Consistency (pre vs. post)")
    pdf.ln(1)

    col_w = [28, 22, 26, 26, 26, 26, 24]
    hdrs  = ["Band", "Cert", "Pre rel.", "Post rel.", "Rho pre", "Rho post", "Drift"]
    alns  = ["L",    "R",   "R",        "R",         "R",       "R",        "C"]
    pdf.set_fill_color(190, 200, 225)
    pdf.set_font("Helvetica", style="B", size=8)
    for w, h_txt, align in zip(col_w, hdrs, alns, strict=True):
        pdf.cell(w, 7, h_txt, border=1, fill=True,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align=align)
    pdf.ln()

    pdf.set_font("Helvetica", size=8)
    for e in entries:
        pre_rel_s  = f"{e.pre_relative:.5f}"  if e.pre_relative  is not None else "n/a"
        post_rel_s = f"{e.post_relative:.5f}" if e.post_relative is not None else "n/a"
        rho_pre_s  = f"{e.rho_pre:.2f}"  if e.rho_pre  is not None else "n/a"
        rho_post_s = f"{e.rho_post:.2f}" if e.rho_post is not None else "n/a"

        if e.rho_drift_pct is None:
            drift_s, flag, fc = "n/a", "n/a", (120, 120, 120)
        elif e.rho_drift_pct > 10.0:
            drift_s = f"{e.rho_drift_pct:.1f}%"
            flag, fc = "WARN", (200, 130, 0)
        elif e.rho_drift_pct > 5.0:
            drift_s = f"{e.rho_drift_pct:.1f}%"
            flag, fc = "NOTE", (80, 130, 200)
        else:
            drift_s = f"{e.rho_drift_pct:.1f}%"
            flag, fc = "PASS", (30, 150, 50)

        r2, g2, b2 = _BAND_RGB[e.band]
        pdf.set_text_color(r2, g2, b2)
        pdf.cell(col_w[0], 6, e.band, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
        pdf.set_text_color(0, 0, 0)
        pdf.cell(col_w[1], 6, f"{e.cert_val:.4f}", border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_w[2], 6, pre_rel_s,  border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_w[3], 6, post_rel_s, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_w[4], 6, rho_pre_s,  border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.cell(col_w[5], 6, rho_post_s, border=1,
                 new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
        pdf.set_text_color(*fc)
        pdf.cell(col_w[6], 6, f"{drift_s} {flag}", border=1,
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.set_text_color(0, 0, 0)

    pdf.ln(2)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        0, 5,
        "Pre/post rel. = DLS2-normalised mean reflectance of panel ROI pixels "
        "(before panel correction). Rho = cert / relative. "
        "Drift = |rho_post - rho_pre| / rho_pre x 100%. "
        "Thresholds: PASS < 5%  |  NOTE 5-10%  |  WARN > 10%.",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # --- Chart 1: Rho pre vs post per band ---
    fig = Figure(figsize=(6.5, 3.5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    bands  = [e.band for e in entries]
    x      = np.arange(len(bands))
    width  = 0.3
    colors = [_BAND_MPL[e.band] for e in entries]

    rho_pre_vals = [
        e.rho_pre if e.rho_pre is not None else float("nan") for e in entries
    ]
    rho_post_vals = [
        e.rho_post if e.rho_post is not None else float("nan") for e in entries
    ]

    pre_post_cols = zip(x, rho_pre_vals, rho_post_vals, colors, strict=True)
    for i, (xp, rp, ro, col) in enumerate(pre_post_cols):
        ax.bar(xp - width / 2, rp, width,
               label="Pre-flight"  if i == 0 else "", color=col, alpha=0.9, zorder=2)
        ax.bar(xp + width / 2, ro, width,
               label="Post-flight" if i == 0 else "", color=col, alpha=0.45,
               hatch="//", edgecolor=col, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylabel("Rho (correction factor)", fontsize=9)
    ax.set_title("Pre vs. Post Rho — closer bars = more stable calibration", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    buf = _fig_to_bytes(fig)
    page_w = pdf.w - pdf.l_margin - pdf.r_margin
    fig_w  = 150
    pdf.image(buf, x=pdf.l_margin + (page_w - fig_w) / 2, y=pdf.get_y(), w=fig_w)
    pdf.ln(82)

    # --- Chart 2: overlay both distributions on the same axis ---
    pdf.add_page()
    _section_header(pdf, "Before vs. After: Panel Correction Effect on Reflectance")
    pdf.ln(1)
    pdf.set_font("Helvetica", size=8)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(
        0, 4,
        "Both distributions are plotted on the same reflectance axis. "
        "Gray = DLS2-only estimate (no panel correction): all bands cluster "
        "near zero because the DLS2 is not absolutely calibrated. "
        "Coloured = after panel correction: reflectance shifts to physically "
        "meaningful values where different surface types are distinguishable. "
        "The panel correction multiplies every pixel by rho (~16-20x for this flight).",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    import matplotlib.ticker as _mticker

    fig2 = Figure(figsize=(7.2, 4.2))
    FigureCanvasAgg(fig2)
    n_bands = len(entries)

    for col_idx, e in enumerate(entries):
        ax = fig2.add_subplot(1, n_bands, col_idx + 1)
        bh = stats.band_histograms.get(e.band)
        col_hex = _BAND_MPL[e.band]

        avg_rho = float(np.nanmean(
            [v for v in [e.rho_pre, e.rho_post] if v is not None]
        ))

        if bh is not None and avg_rho > 0:
            bin_centers = (bh.bin_edges[:-1] + bh.bin_edges[1:]) / 2.0
            # Use a consistent x-axis: 0 to the 99th-percentile of calibrated data
            # (estimated from where histogram counts become negligible)
            cumulative = np.cumsum(bh.counts)
            total = cumulative[-1]
            if total > 0:
                idx99 = int(np.searchsorted(cumulative, 0.99 * total))
                x_max = float(bh.bin_edges[min(idx99 + 1, len(bh.bin_edges) - 1)])
                x_max = max(x_max, 0.05)
            else:
                x_max = 0.5

            counts_norm = (bh.counts / float(bh.counts.max())
                           if bh.counts.max() > 0 else bh.counts.astype(float))

            # Panel-corrected: full spread
            ax.fill_between(bin_centers, counts_norm, alpha=0.70,
                            color=col_hex, step="mid",
                            label="Panel-corrected")

            # DLS2-only: same counts, x divided by rho → tiny spike near zero
            dls2_centers = bin_centers / avg_rho
            ax.fill_between(dls2_centers, counts_norm, alpha=0.80,
                            color="dimgray", step="mid",
                            label="DLS2-only")

            ax.set_xlim(0, x_max)
            ax.set_yticks([])
            ax.tick_params(labelsize=6)
            ax.xaxis.set_major_formatter(_mticker.FormatStrFormatter("%.2f"))
            ax.xaxis.set_major_locator(_mticker.MaxNLocator(4))

            # Annotate rho
            ax.text(0.97, 0.97, f"rho≈{avg_rho:.1f}",
                    ha="right", va="top", transform=ax.transAxes,
                    fontsize=6, color="gray")
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=7, color="gray")

        ax.set_title(e.band, fontsize=9, color=col_hex, pad=3)
        ax.set_xlabel("Reflectance", fontsize=7)
        if col_idx == 0:
            ax.set_ylabel("Pixel density (normalised)", fontsize=7)

        if col_idx == 0:
            ax.legend(fontsize=6, loc="upper right", framealpha=0.8)

    fig2.tight_layout(w_pad=0.6)

    buf2 = _fig_to_bytes(fig2)
    pdf.image(buf2, x=pdf.l_margin + (page_w - fig_w) / 2, y=pdf.get_y(), w=fig_w)
    pdf.ln(88)  # 4.2/7.2 * 150mm ≈ 88mm

    # --- Vegetation / soil separation ---
    if stats.veg_soil is not None:
        vs = stats.veg_soil
        pdf.add_page()
        _section_header(pdf, "Vegetation vs. Soil Spectral Profiles (NDVI separation)")
        pdf.ln(1)
        pdf.set_font("Helvetica", size=8)
        pdf.set_text_color(80, 80, 80)
        pdf.multi_cell(
            0, 4,
            f"Pixels classified using NDVI > {vs.ndvi_threshold:.2f} "
            f"(NIR-Red)/(NIR+Red).  "
            f"Vegetation = {vs.veg_pct:.1f}% of sampled pixels "
            f"({vs.n_pairs_sampled} image pairs sampled).  "
            "Error bars show ±1 standard deviation.",
        )
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)

        # Summary table
        col_w2 = [32, 28, 28, 28, 28]
        hdrs2  = ["Band", "Veg mean", "Veg SD", "Soil mean", "Soil SD"]
        alns2  = ["L",    "R",        "R",       "R",         "R"]
        pdf.set_fill_color(190, 210, 190)
        pdf.set_font("Helvetica", style="B", size=8)
        for w, h_txt, align in zip(col_w2, hdrs2, alns2, strict=True):
            pdf.cell(w, 7, h_txt, border=1, fill=True,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align=align)
        pdf.ln()
        pdf.set_font("Helvetica", size=8)
        for band in _BAND_ORDER:
            vm  = vs.veg_mean.get(band,  float("nan"))
            vs_ = vs.veg_std.get(band,   float("nan"))
            sm  = vs.soil_mean.get(band, float("nan"))
            ss  = vs.soil_std.get(band,  float("nan"))
            r2, g2, b2 = _BAND_RGB[band]
            pdf.set_text_color(r2, g2, b2)
            pdf.cell(col_w2[0], 6, band, border=1,
                     new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
            pdf.set_text_color(0, 0, 0)
            for val, w in [(vm, col_w2[1]), (vs_, col_w2[2]),
                           (sm, col_w2[3]), (ss, col_w2[4])]:
                s_val = f"{val:.4f}" if not np.isnan(val) else "n/a"
                pdf.cell(w, 6, s_val, border=1,
                         new_x=XPos.RIGHT, new_y=YPos.TOP, align="R")
            pdf.ln()
        pdf.ln(4)

        # Spectral profile chart
        fig3 = Figure(figsize=(6.5, 3.2))
        FigureCanvasAgg(fig3)
        ax3 = fig3.add_subplot(1, 1, 1)

        x3     = np.arange(len(_BAND_ORDER))
        width3 = 0.32
        veg_means  = [vs.veg_mean.get(b,  float("nan")) for b in _BAND_ORDER]
        veg_stds   = [vs.veg_std.get(b,   float("nan")) for b in _BAND_ORDER]
        soil_means = [vs.soil_mean.get(b, float("nan")) for b in _BAND_ORDER]
        soil_stds  = [vs.soil_std.get(b,  float("nan")) for b in _BAND_ORDER]

        ax3.bar(x3 - width3 / 2, veg_means, width3,
                yerr=veg_stds, capsize=3,
                color="#2ca02c", alpha=0.85, label="Vegetation", zorder=2)
        ax3.bar(x3 + width3 / 2, soil_means, width3,
                yerr=soil_stds, capsize=3,
                color="#8c6d3f", alpha=0.75, label="Bare soil", zorder=2)

        ax3.set_xticks(x3)
        ax3.set_xticklabels(_BAND_ORDER, fontsize=9)
        ax3.set_ylabel("Mean reflectance", fontsize=9)
        ax3.set_title(
            f"Spectral profiles — vegetation (NDVI>{vs.ndvi_threshold:.2f}) "
            f"vs. bare soil",
            fontsize=9,
        )
        ax3.legend(fontsize=8)
        ax3.grid(True, axis="y", alpha=0.3)
        ax3.set_ylim(bottom=0)
        fig3.tight_layout()

        buf3 = _fig_to_bytes(fig3)
        pdf.image(buf3, x=pdf.l_margin + (page_w - fig_w) / 2, y=pdf.get_y(), w=fig_w)
        pdf.ln(68)  # 3.2/6.5 * 150mm ≈ 74mm, slight padding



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
