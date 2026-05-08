"""Gradio desktop GUI for m3m-radcal.

Launch with:
    m3m-radcal gui
    python -m m3m_radcal.gui
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Generator

import gradio as gr

from m3m_radcal.calibration import CalibrationMode, CalibrationResult, calibrate_image
from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.export import export_one_uint16
from m3m_radcal.metadata import read_metadata_batch
from m3m_radcal.panel import PanelCapture, PanelCertificate, extract_panel_roi

_VERSION = "0.1.0"
_GITHUB = "https://github.com/Eggpl4ntE4ter/m3m_radcal"
_ALL_BANDS: frozenset[str] = frozenset({"Green", "Red", "RedEdge", "NIR"})

# Sentera ~11% calibrated reflectance panel.
# Update these values if the panel is replaced or recertified.
_BUILTIN_PANEL = PanelCertificate(
    panel_serial="Sentera-11pct",
    calibration_date="2026-04-30",
    reflectance={"Green": 0.1096, "Red": 0.1081, "RedEdge": 0.1069, "NIR": 0.1049},
)

# Tkinter can only safely open one dialog at a time.
_tk_lock = threading.Lock()

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Native folder dialog
# ---------------------------------------------------------------------------


def _browse_dir() -> str:
    """Open a native folder-picker dialog; return path or empty string."""
    with _tk_lock:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.wm_attributes("-topmost", True)
            path = filedialog.askdirectory(title="Select folder")
            root.destroy()
            return path or ""
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# Core helpers (replicated from cli.py to avoid coupling to private API)
# ---------------------------------------------------------------------------


def _output_path(output_dir: Path, raw_path: Path) -> Path:
    return output_dir / (raw_path.stem + "_REFL" + raw_path.suffix)


def _discover_tiffs(directory: Path) -> list[tuple[Path, str]]:
    candidates = sorted(
        p for p in directory.glob("*.TIF") if not p.stem.endswith("_REFL")
    )
    if not candidates:
        return []
    try:
        all_md = read_metadata_batch(candidates)
    except Exception:
        return []
    return [(md.file_path, md.band_name) for md in all_md]


def _load_panel_dir(directory: Path) -> dict[str, PanelCapture]:
    captures: dict[str, PanelCapture] = {}
    for tiff in sorted(directory.glob("*.TIF")):
        sidecar = tiff.with_name(tiff.stem + "_roi.json")
        if not sidecar.exists():
            continue
        try:
            capture = extract_panel_roi(tiff)
            captures[capture.band] = capture
        except Exception as exc:
            log.warning("Skipping panel TIFF %s: %s", tiff.name, exc)
    return captures


# ---------------------------------------------------------------------------
# ROI extraction runner
# ---------------------------------------------------------------------------


def _run_extract_rois(
    panel_pre_str: str,
    panel_post_str: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[tuple[str, str], None, None]:
    """Draw ROI polygons for panel images; yields (status, log) updates.

    Opens a separate matplotlib window for each TIFF that does not already
    have a _roi.json sidecar. Double-click inside the polygon to confirm it.
    Images with existing sidecars are skipped automatically.
    """
    log_lines: list[str] = []

    def add(msg: str) -> tuple[str, str]:
        log_lines.append(msg)
        return msg, "\n".join(log_lines)

    progress(0, desc="Validating…")
    for label, val in [
        ("Pre-flight panel folder", panel_pre_str),
        ("Post-flight panel folder", panel_post_str),
    ]:
        if not val.strip():
            yield add(f"❌  {label} is required.")
            return

    folders: list[tuple[str, Path]] = [
        ("Pre-flight", Path(panel_pre_str.strip())),
        ("Post-flight", Path(panel_post_str.strip())),
    ]
    for _, folder in folders:
        if not folder.is_dir():
            yield add(f"❌  Folder not found:\n    {folder}")
            return

    # Count images needing ROIs for progress tracking
    pending: list[tuple[str, Path]] = []
    for label, folder in folders:
        for tiff in sorted(folder.glob("*.TIF")):
            sidecar = tiff.with_name(tiff.stem + "_roi.json")
            if not sidecar.exists():
                pending.append((label, tiff))

    if not pending:
        yield add("✓  All panel images already have ROI sidecars — nothing to do.")
        return

    yield add(
        f"Found {len(pending)} image(s) needing ROI extraction.\n"
        "A drawing window will open for each one.\n"
        "Draw a polygon over the white panel surface, then double-click to confirm.\n"
    )

    done = 0
    for label, tiff in pending:
        progress(done / len(pending), desc=f"Drawing ROI {done + 1}/{len(pending)}…")
        yield add(f"[{label}]  Opening: {tiff.name}")
        try:
            capture = extract_panel_roi(tiff, interactive=True)
            sidecar_name = tiff.stem + "_roi.json"
            yield add(
                f"  ✓  Saved {sidecar_name}  "
                f"({capture.n_pixels_used} px, "
                f"mean rel. refl. = {capture.mean_relative_reflectance:.5f})"
            )
        except CalibrationError as exc:
            yield add(f"  ✗  {tiff.name}: {exc}")
        done += 1

    progress(1.0, desc="Complete")
    yield add("\n✓  ROI extraction complete. Proceed to Step 2 — Calibrate.")


# ---------------------------------------------------------------------------
# Calibration runner
# ---------------------------------------------------------------------------


def _run_calibration(
    input_dir_str: str,
    output_dir_str: str,
    panel_pre_str: str,
    panel_post_str: str,
    mode_str: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[tuple[str, str, list[CalibrationResult]], None, None]:
    """Calibrate a flight directory; yields (status, log, results) updates.

    The third output feeds a gr.State so the QA button has access to the
    CalibrationResult objects without re-running the pipeline.
    """

    log_lines: list[str] = []
    _empty: list[CalibrationResult] = []

    def add(msg: str) -> tuple[str, str, list[CalibrationResult]]:
        log_lines.append(msg)
        return msg, "\n".join(log_lines), _empty

    progress(0, desc="Validating…")
    for label, val in [
        ("Input directory", input_dir_str),
        ("Output directory", output_dir_str),
    ]:
        if not val.strip():
            yield add(f"❌  {label} is required.")
            return

    input_dir = Path(input_dir_str.strip())
    output_dir = Path(output_dir_str.strip())
    if not input_dir.is_dir():
        yield add(f"❌  Input directory not found:\n    {input_dir}")
        return

    mode_map: dict[str, CalibrationMode] = {
        "Hybrid": CalibrationMode.HYBRID,
        "Panel-only": CalibrationMode.PANEL_ONLY,
        "DLS2-only": CalibrationMode.DLS_ONLY,
    }
    mode = mode_map.get(mode_str, CalibrationMode.HYBRID)
    needs_panel = mode in (CalibrationMode.HYBRID, CalibrationMode.PANEL_ONLY)

    certificate: PanelCertificate | None = None
    if needs_panel:
        certificate = _BUILTIN_PANEL
        yield add(
            f"✓  Panel: {certificate.panel_serial}  "
            f"(certified {certificate.calibration_date})"
        )

    # --- panel captures ---
    pre_captures: dict[str, PanelCapture] = {}
    post_captures: dict[str, PanelCapture] = {}
    if needs_panel:
        for label, val in [
            ("Pre-flight panel folder", panel_pre_str),
            ("Post-flight panel folder", panel_post_str),
        ]:
            if not val.strip():
                yield add(f"❌  {label} is required for Hybrid / Panel-only mode.")
                return

        progress(0.05, desc="Loading panel captures…")
        yield add("Loading panel captures…")
        try:
            pre_captures = _load_panel_dir(Path(panel_pre_str.strip()))
            post_captures = _load_panel_dir(Path(panel_post_str.strip()))
        except Exception as exc:
            yield add(f"❌  Error loading panel captures: {exc}")
            return

        if not pre_captures or not post_captures:
            yield add(
                "❌  No panel captures found — make sure _roi.json sidecars exist.\n"
                "    Run Step 1 (Extract ROIs) first."
            )
            return

        yield add(
            f"✓  Pre-flight bands:   {sorted(pre_captures)}\n"
            f"✓  Post-flight bands:  {sorted(post_captures)}"
        )

    # --- discover flight TIFFs ---
    progress(0.08, desc="Scanning images…")
    yield add(f"Scanning {input_dir}…")
    tiff_pairs = _discover_tiffs(input_dir)
    if not tiff_pairs:
        yield add(f"❌  No M3M TIFFs found in:\n    {input_dir}")
        return
    yield add(f"✓  Found {len(tiff_pairs)} image(s).")

    # --- build work list ---
    output_dir.mkdir(parents=True, exist_ok=True)
    work: list[tuple[Path, Path, PanelCapture | None, PanelCapture | None]] = []
    for raw_path, band in tiff_pairs:
        if band not in _ALL_BANDS:
            continue
        pre = pre_captures.get(band)
        post = post_captures.get(band)
        if needs_panel and (pre is None or post is None):
            log_lines.append(f"  ⚠  No panel for band {band!r} — skipping {raw_path.name}")
            continue
        work.append((raw_path, _output_path(output_dir, raw_path), pre, post))

    if not work:
        yield add("❌  No images remain after filtering — check panel band coverage.")
        return

    yield add(f"Processing {len(work)} image(s) with mode={mode.value}…\n")

    # --- calibrate ---
    cal_results: list[CalibrationResult] = []
    succeeded = 0
    failed = 0
    total = len(work)

    for i, (raw_path, out_path, pre, post) in enumerate(work):
        progress(0.10 + 0.85 * (i / total), desc=f"Calibrating {i + 1}/{total}…")
        try:
            result = calibrate_image(
                raw_image_path=raw_path,
                output_path=out_path,
                mode=mode,
                panel_certificate=certificate,
                panel_pre=pre,
                panel_post=post,
            )
            cal_results.append(result)
            log_lines.append(f"  ✓  [{i + 1:>{len(str(total))}}/{total}]  {raw_path.name}")
            succeeded += 1
        except Exception as exc:
            log_lines.append(
                f"  ✗  [{i + 1:>{len(str(total))}}/{total}]  {raw_path.name}: {exc}"
            )
            failed += 1

        yield f"Calibrating… {i + 1}/{total}", "\n".join(log_lines), _empty

    progress(1.0, desc="Complete")
    summary = f"\n✓  Complete — {succeeded} succeeded, {failed} failed."
    log_lines.append(summary)
    yield summary, "\n".join(log_lines), cal_results


# ---------------------------------------------------------------------------
# QA report runner
# ---------------------------------------------------------------------------


def _run_qa(
    output_dir_str: str,
    panel_pre_str: str,
    panel_post_str: str,
    mode_str: str,
    cal_results: list[CalibrationResult],
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[tuple[str, str], None, None]:
    """Generate a QA PDF report; yields (status, log) updates."""

    log_lines: list[str] = []

    def add(msg: str) -> tuple[str, str]:
        log_lines.append(msg)
        return msg, "\n".join(log_lines)

    if not output_dir_str.strip():
        yield add("❌  Output directory is required (run calibration first).")
        return

    calibrated_dir = Path(output_dir_str.strip())
    if not calibrated_dir.is_dir():
        yield add(f"❌  Directory not found:\n    {calibrated_dir}")
        return

    mode_map: dict[str, CalibrationMode] = {
        "Hybrid": CalibrationMode.HYBRID,
        "Panel-only": CalibrationMode.PANEL_ONLY,
        "DLS2-only": CalibrationMode.DLS_ONLY,
    }
    mode = mode_map.get(mode_str, CalibrationMode.HYBRID)
    needs_panel = mode in (CalibrationMode.HYBRID, CalibrationMode.PANEL_ONLY)

    pre_captures: dict[str, PanelCapture] = {}
    post_captures: dict[str, PanelCapture] = {}
    if needs_panel and panel_pre_str.strip() and panel_post_str.strip():
        try:
            pre_captures = _load_panel_dir(Path(panel_pre_str.strip()))
            post_captures = _load_panel_dir(Path(panel_post_str.strip()))
        except Exception as exc:
            yield add(f"⚠  Could not load panel captures: {exc}")

    report_path = calibrated_dir / "qa_report.pdf"
    yield add(f"Generating QA report → {report_path}\nThis may take up to 30 seconds…")
    progress(0.1, desc="Sampling images…")

    try:
        from m3m_radcal.qa import generate_qa_report
        generate_qa_report(
            calibrated_dir=calibrated_dir,
            output_path=report_path,
            results=cal_results or None,
            panel_certificate=_BUILTIN_PANEL if needs_panel else None,
            pre_captures=pre_captures,
            post_captures=post_captures,
            mode=mode,
        )
        progress(1.0, desc="Done")
        yield add(f"✓  Report saved:\n    {report_path}")
    except Exception as exc:
        yield add(f"❌  QA report failed: {exc}")


# ---------------------------------------------------------------------------
# Export runner
# ---------------------------------------------------------------------------


def _run_export(
    input_dir_str: str,
    output_dir_str: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[tuple[str, str], None, None]:
    """Convert Float32 *_REFL.TIF files to UInt16; yields (status, log) updates."""

    log_lines: list[str] = []

    def add(msg: str) -> tuple[str, str]:
        log_lines.append(msg)
        return msg, "\n".join(log_lines)

    progress(0, desc="Validating…")
    for label, val in [
        ("Input directory", input_dir_str),
        ("Output directory", output_dir_str),
    ]:
        if not val.strip():
            yield add(f"❌  {label} is required.")
            return

    input_dir = Path(input_dir_str.strip())
    output_dir = Path(output_dir_str.strip())
    if not input_dir.is_dir():
        yield add(f"❌  Input directory not found:\n    {input_dir}")
        return

    tiffs = sorted(input_dir.glob("*_REFL.TIF"))
    if not tiffs:
        tiffs = sorted(input_dir.glob("*_REFL.tif"))
    if not tiffs:
        yield add(f"❌  No *_REFL.TIF files found in:\n    {input_dir}")
        return

    yield add(f"✓  Found {len(tiffs)} file(s) to convert.\n")
    output_dir.mkdir(parents=True, exist_ok=True)

    succeeded = 0
    failed = 0
    total = len(tiffs)

    for i, src in enumerate(tiffs):
        progress(i / total, desc=f"Converting {i + 1}/{total}…")
        dst = output_dir / src.name
        try:
            export_one_uint16(src, dst)
            log_lines.append(f"  ✓  [{i + 1:>{len(str(total))}}/{total}]  {src.name}")
            succeeded += 1
        except Exception as exc:
            log_lines.append(
                f"  ✗  [{i + 1:>{len(str(total))}}/{total}]  {src.name}: {exc}"
            )
            failed += 1

        yield f"Converting… {i + 1}/{total}", "\n".join(log_lines)

    progress(1.0, desc="Complete")
    summary = f"\n✓  Complete — {succeeded} converted, {failed} failed."
    log_lines.append(summary)
    yield summary, "\n".join(log_lines)


# ---------------------------------------------------------------------------
# Calibrate tab UI
# ---------------------------------------------------------------------------


def _calibrate_tab() -> None:
    p = _BUILTIN_PANEL
    gr.Markdown("## Calibrate Flight")
    gr.Markdown(
        "Convert raw DJI Mavic 3M multispectral TIFFs to surface reflectance GeoTIFFs.\n\n"
        "Follow the two steps below in order."
    )

    mode_radio = gr.Radio(
        choices=["Hybrid", "Panel-only", "DLS2-only"],
        value="Hybrid",
        label="Calibration mode",
        info=(
            "Hybrid — recommended (DLS2 irradiance + panel scaling).  "
            "Panel-only — no DLS2.  "
            "DLS2-only — no panel (relative reflectance, not absolute)."
        ),
    )

    # Panel section — shared inputs for both steps, hidden for DLS2-only
    with gr.Group(visible=True) as panel_group:
        gr.Markdown(
            f"**Panel:** {p.panel_serial} · certified {p.calibration_date} · "
            f"Green {p.reflectance['Green']:.4f} / "
            f"Red {p.reflectance['Red']:.4f} / "
            f"RedEdge {p.reflectance['RedEdge']:.4f} / "
            f"NIR {p.reflectance['NIR']:.4f}"
        )

        with gr.Row():
            panel_pre_box = gr.Textbox(
                label="Pre-flight panel folder",
                placeholder="Folder containing pre-flight panel TIFFs",
                scale=5,
            )
            gr.Button("Browse…", size="sm", scale=1).click(
                fn=_browse_dir, outputs=panel_pre_box
            )

        with gr.Row():
            panel_post_box = gr.Textbox(
                label="Post-flight panel folder",
                placeholder="Folder containing post-flight panel TIFFs",
                scale=5,
            )
            gr.Button("Browse…", size="sm", scale=1).click(
                fn=_browse_dir, outputs=panel_post_box
            )

        # Step 1 — ROI extraction
        gr.Markdown(
            "### Step 1 — Extract Panel ROIs\n"
            "Click once per flight to draw the ROI polygon on each panel image. "
            "A drawing window will open for each image that doesn't already have "
            "a saved ROI — draw a polygon over the white panel surface and "
            "**double-click** to confirm. Images with existing ROIs are skipped."
        )
        extract_btn = gr.Button("Draw Panel ROIs", size="md")
        roi_status_box = gr.Textbox(label="Step 1 status", interactive=False, lines=1)
        roi_log_box = gr.Textbox(
            label="Step 1 log", lines=6, max_lines=12, interactive=False, autoscroll=True
        )

        extract_btn.click(
            fn=_run_extract_rois,
            inputs=[panel_pre_box, panel_post_box],
            outputs=[roi_status_box, roi_log_box],
        )

    def _toggle_panel(mode: str) -> dict:  # type: ignore[type-arg]
        return gr.update(visible=(mode != "DLS2-only"))

    mode_radio.change(fn=_toggle_panel, inputs=mode_radio, outputs=panel_group)

    # Step 2 — Calibration
    gr.Markdown("### Step 2 — Calibrate")

    with gr.Row():
        input_dir_box = gr.Textbox(
            label="Input directory  (raw TIFFs)",
            placeholder="Paste a path or click Browse…",
            scale=5,
        )
        gr.Button("Browse…", size="sm", scale=1).click(
            fn=_browse_dir, outputs=input_dir_box
        )

    with gr.Row():
        output_dir_box = gr.Textbox(
            label="Output directory  (calibrated TIFFs)",
            placeholder="Paste a path or click Browse…",
            scale=5,
        )
        gr.Button("Browse…", size="sm", scale=1).click(
            fn=_browse_dir, outputs=output_dir_box
        )

    calibrate_btn = gr.Button("▶  Calibrate", variant="primary", size="lg")
    cal_status_box = gr.Textbox(label="Status", interactive=False, lines=1)
    cal_log_box = gr.Textbox(
        label="Log", lines=14, max_lines=30, interactive=False, autoscroll=True
    )

    # Stores CalibrationResult objects between calibration and QA runs
    cal_results_state: gr.State = gr.State([])

    calibrate_btn.click(
        fn=_run_calibration,
        inputs=[
            input_dir_box,
            output_dir_box,
            panel_pre_box,
            panel_post_box,
            mode_radio,
        ],
        outputs=[cal_status_box, cal_log_box, cal_results_state],
    )

    # QA report section
    gr.Markdown("### Generate QA Report")
    gr.Markdown(
        "Run after calibration to produce a PDF quality report "
        "(reflectance distributions, panel validation, summary statistics). "
        "Report is saved as `qa_report.pdf` inside the output directory."
    )
    qa_btn = gr.Button("Generate QA Report", size="md")
    qa_status_box = gr.Textbox(label="QA status", interactive=False, lines=1)
    qa_log_box = gr.Textbox(
        label="QA log", lines=6, max_lines=12, interactive=False, autoscroll=True
    )

    qa_btn.click(
        fn=_run_qa,
        inputs=[
            output_dir_box,
            panel_pre_box,
            panel_post_box,
            mode_radio,
            cal_results_state,
        ],
        outputs=[qa_status_box, qa_log_box],
    )


# ---------------------------------------------------------------------------
# Export tab UI
# ---------------------------------------------------------------------------


def _export_tab() -> None:
    gr.Markdown("## Export for WebODM")
    gr.Markdown(
        "Convert calibrated Float32 reflectance TIFFs to UInt16 for WebODM compatibility.\n\n"
        "> **Note:** This conversion is lossy (~0.0015% quantisation error). "
        "Use only if your WebODM installation cannot accept Float32 inputs. "
        "The Float32 outputs from calibration are the authoritative products."
    )

    with gr.Row():
        export_input_box = gr.Textbox(
            label="Input directory  (calibrated Float32 *_REFL.TIF files)",
            placeholder="Paste a path or click Browse…",
            scale=5,
        )
        gr.Button("Browse…", size="sm", scale=1).click(
            fn=_browse_dir, outputs=export_input_box
        )

    with gr.Row():
        export_output_box = gr.Textbox(
            label="Output directory  (UInt16 TIFFs)",
            placeholder="Paste a path or click Browse…",
            scale=5,
        )
        gr.Button("Browse…", size="sm", scale=1).click(
            fn=_browse_dir, outputs=export_output_box
        )

    convert_btn = gr.Button("▶  Convert to UInt16", variant="primary", size="lg")
    export_status_box = gr.Textbox(label="Status", interactive=False, lines=1)
    export_log_box = gr.Textbox(
        label="Log", lines=14, max_lines=30, interactive=False, autoscroll=True
    )

    convert_btn.click(
        fn=_run_export,
        inputs=[export_input_box, export_output_box],
        outputs=[export_status_box, export_log_box],
    )


# ---------------------------------------------------------------------------
# App entry points
# ---------------------------------------------------------------------------


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="m3m-radcal  ·  Multispectral Calibration") as demo:
        gr.Markdown("# m3m-radcal  —  Multispectral Calibration")
        with gr.Tabs():
            with gr.Tab("Calibrate Flight"):
                _calibrate_tab()
            with gr.Tab("Export for WebODM"):
                _export_tab()

    return demo


def launch(*, open_browser: bool = True) -> None:
    build_ui().launch(
        inbrowser=open_browser,
        server_name="127.0.0.1",
        theme=gr.themes.Soft(),
        quiet=True,
    )


if __name__ == "__main__":
    launch()
