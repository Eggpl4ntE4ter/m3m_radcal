"""Gradio desktop GUI for m3m-radcal.

Launch with:
    m3m-radcal gui
    python -m m3m_radcal.gui
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from collections.abc import Generator
from pathlib import Path
from typing import Any

import gradio as gr
from rasterio.errors import NotGeoreferencedWarning

from m3m_radcal.batch import (
    BANDS,
    Check,
    Flight,
    Level,
    calibrate_flight,
    check_flight,
    find_tiffs,
    load_flight,
)
from m3m_radcal.calibration import CalibrationMode, CalibrationResult
from m3m_radcal.export import export_one_uint16
from m3m_radcal.io_geotiff import read_raw_image
from m3m_radcal.metadata import read_metadata_batch_lenient
from m3m_radcal.panel import (
    PanelCertificate,
    _load_sidecar,
    _save_sidecar,
    _sidecar_path,
    detect_panel_outline,
    draw_panel_outline,
    extract_panel_roi,
)
from m3m_radcal.settings import load_settings, save_settings
from m3m_radcal.vignette import VignetteCenter, apply_vignette_center

# Sentera ~11% calibrated reflectance panel, used until the user edits it.
_BUILTIN_PANEL = PanelCertificate(
    panel_serial="Sentera-11pct",
    calibration_date="2026-04-30",
    reflectance={"Green": 0.1096, "Red": 0.1081, "RedEdge": 0.1069, "NIR": 0.1049},
)

_MODES: dict[str, CalibrationMode] = {
    "Panel + sun sensor (recommended)": CalibrationMode.HYBRID,
    "Panel only (sun sensor unusable)": CalibrationMode.PANEL_ONLY,
    "Sun sensor only (indices like NDVI, not true reflectance)": (
        CalibrationMode.DLS_ONLY
    ),
}
_CENTERS: dict[str, VignetteCenter] = {
    "Best for each band (DJI for Green and Red, ODM for RedEdge and NIR)": (
        VignetteCenter.PER_BAND
    ),
    "DJI guide for all bands (CalibratedOpticalCenter)": VignetteCenter.OPTICAL,
    "Same as ODM for all bands (VignettingCenter)": VignetteCenter.CAMERA,
}
_ICON = {Level.OK: "✅", Level.WARN: "⚠️", Level.FAIL: "❌"}

# Tkinter can only safely open one dialog at a time.
_tk_lock = threading.Lock()
# Set by the Stop button.
_cancel = threading.Event()
# Held while outlining, calibrating or converting: one at a time, and no quitting.
_running = threading.Lock()
_BUSY = "❌ Another step is still running. Wait for it to finish, then try again."
# Set by the Quit button; launch() returns once it is set.
_quit = threading.Event()

log = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


class InputError(Exception):
    """A message to show the user as is."""


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _browse_dir(current: str) -> str:
    """Open a native folder picker; keep the current value if cancelled."""
    with _tk_lock:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.wm_attributes("-topmost", True)
            path = filedialog.askdirectory(
                title="Select folder", initialdir=current or None
            )
            root.destroy()
        except Exception:
            log.warning("Folder dialog unavailable", exc_info=True)
            return current
    return path or current


def _folder(text: str, label: str) -> Path:
    # Windows' "Copy as path" wraps the path in quotes.
    cleaned = (text or "").strip().strip('"')
    if not cleaned:
        raise InputError(f"Choose the {label} folder.")
    path = Path(cleaned)
    if not path.is_dir():
        raise InputError(f"The {label} folder was not found: {path}")
    return path


def _output_dirs(flight_dir: Path, text: str) -> tuple[Path, Path]:
    """Return (reflectance folder, WebODM copies folder)."""
    cleaned = (text or "").strip().strip('"')
    out = (
        Path(cleaned)
        if cleaned
        else flight_dir.with_name(flight_dir.name + "_reflectance")
    )
    return out, out.with_name(out.name + "_webodm")


def _certificate(
    serial: str, cal_date: str, values: tuple[float, ...]
) -> PanelCertificate:
    return PanelCertificate(
        panel_serial=serial.strip(),
        calibration_date=cal_date.strip(),
        reflectance={b: float(v or 0) for b, v in zip(BANDS, values, strict=True)},
    )


def _checks_markdown(checks: list[Check]) -> str:
    return "\n\n".join(f"{_ICON[c.level]} {c.text}" for c in checks)


def _load(
    flight_dir: str,
    pre_dir: str,
    post_dir: str,
    mode_label: str,
    center_label: str,
    serial: str,
    cal_date: str,
    *values: float,
) -> tuple[Path, Flight]:
    """Validate the form and read the flight, remembering the inputs."""
    source = _folder(flight_dir, "flight photos")
    mode = _MODES[mode_label]
    pre = post = None
    if mode is not CalibrationMode.DLS_ONLY:
        pre = _folder(pre_dir, "'before' panel")
        post = _folder(post_dir, "'after' panel")
    save_settings(
        {
            "flight_dir": flight_dir,
            "pre_dir": pre_dir,
            "post_dir": post_dir,
            "mode": mode_label,
            "vignette_center": center_label,
            "panel_serial": serial,
            "panel_date": cal_date,
            "panel_values": list(values),
        }
    )
    return source, load_flight(
        source,
        mode,
        _certificate(serial, cal_date, values),
        pre,
        post,
        center=_CENTERS[center_label],
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def _run_check(output_dir: str, webodm: bool, *form: Any) -> Generator[str, None, None]:
    yield "Reading photos…"
    try:
        source, flight = _load(*form)
        out, _ = _output_dirs(source, output_dir)
        checks = check_flight(flight, out, uint16=webodm)
    except Exception as exc:
        yield f"❌ {exc}"
        return
    ready = not any(c.level is Level.FAIL for c in checks)
    heading = "### Ready to calibrate" if ready else "### Fix these before calibrating"
    yield f"{heading}\n\n{_checks_markdown(checks)}"


def _run_outlines(
    pre_dir: str, post_dir: str, redo: bool
) -> Generator[str, None, None]:
    """Outline the panel photos, unless another step is running."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        yield from _outline_photos(pre_dir, post_dir, redo)
    finally:
        _running.release()


def _outline_photos(
    pre_dir: str, post_dir: str, redo: bool
) -> Generator[str, None, None]:
    """Find the panel in each photo, opening the drawing window where that fails.

    A drawn band starts from the previous band's outline, since the four cameras
    see the panel in nearly the same place.  redo skips detection and always
    draws, so a wrong automatic outline can be corrected.
    """
    lines: list[str] = []
    try:
        folders = [
            ("Before", _folder(pre_dir, "'before' panel")),
            ("After", _folder(post_dir, "'after' panel")),
        ]
    except InputError as exc:
        yield f"❌ {exc}"
        return

    for label, folder in folders:
        photos, problems = read_metadata_batch_lenient(find_tiffs(folder))
        lines += [f"⚠️ {label}: skipped {p.name} ({why})" for p, why in problems]
        previous: list[tuple[int, int]] | None = None
        for md in photos:
            name = f"{label}, {md.band_name}"
            sidecar = _sidecar_path(md.file_path)
            try:
                saved = _load_sidecar(sidecar) if sidecar.exists() else None
                if saved is not None and not redo:
                    previous = saved
                    lines.append(f"✅ {name}: outline already saved")
                    continue
                outline = (
                    None if redo else detect_panel_outline(read_raw_image(md.file_path))
                )
                how = "found automatically"
                if outline is None:
                    yield "\n\n".join(
                        [*lines, f"✏️ {name}: draw in the window that opened"]
                    )
                    outline = draw_panel_outline(md.file_path, saved or previous)
                    how = "drawn"
                capture = extract_panel_roi(
                    md.file_path, outline, metadata=apply_vignette_center(md)
                )
                _save_sidecar(sidecar, outline, capture.capture_time)
            except Exception as exc:
                lines.append(f"❌ {name}: {exc}")
                continue
            previous = outline
            lines.append(f"✅ {name}: {how}, {capture.n_pixels_used:,} pixels used")
    yield "\n\n".join(lines) or "❌ No panel photos found in those folders."


def _run_calibration(
    output_dir: str,
    webodm: bool,
    report: bool,
    *form: Any,
    progress: gr.Progress = gr.Progress(),
) -> Generator[str, None, None]:
    """Check, calibrate, make WebODM copies and write the report."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        _cancel.clear()
        yield "Reading photos…"
        source, flight = _load(*form)
        out, webodm_dir = _output_dirs(source, output_dir)
        checks = check_flight(flight, out, uint16=webodm)
        if any(c.level is Level.FAIL for c in checks):
            yield f"### Fix these before calibrating\n\n{_checks_markdown(checks)}"
            return
        notes = _checks_markdown([c for c in checks if c.level is Level.WARN])

        started = time.monotonic()
        total = len(flight.images)
        results: list[CalibrationResult] = []
        failures: list[str] = []
        for outcome in calibrate_flight(
            flight, out, uint16_dir=webodm_dir if webodm else None, cancel=_cancel
        ):
            if outcome.result is not None:
                results.append(outcome.result)
            else:
                failures.append(f"❌ {outcome.path.name}: {outcome.error}")
            done = len(results) + len(failures)
            left = (time.monotonic() - started) / done * (total - done)
            text = f"Calibrating {done} of {total} (about {_minutes(left)} left)"
            progress((done, total), desc=text)
            yield text
        done = len(results) + len(failures)
        if done < total:
            yield (
                f"### Stopped\n\n{done} of {total} photos were finished. "
                "Run it again to do the whole flight."
            )
            return

        lines = [
            "### Finished" if not failures else "### Finished with errors",
            f"{len(results)} of {total} photos calibrated in "
            f"{_minutes(time.monotonic() - started)}.",
            f"**Reflectance photos:** `{out}`",
        ]
        if webodm:
            lines.append(
                f"**Upload these to WebODM:** `{webodm_dir}`, with "
                "`radiometric-calibration` set to `none`"
            )
        if report and results:
            yield "\n\n".join([*lines, "Writing the quality report…"])
            lines.append(_write_report(out, flight, results))
        yield "\n\n".join([*lines, *failures[:10], notes])
    except Exception as exc:
        log.exception("Calibration stopped")
        yield f"❌ {exc}"
    finally:
        _running.release()


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def _write_report(out: Path, flight: Flight, results: list[CalibrationResult]) -> str:
    path = out / "qa_report.pdf"
    try:
        from m3m_radcal.qa import generate_qa_report

        generate_qa_report(
            calibrated_dir=out,
            output_path=path,
            results=results,
            panel_certificate=flight.certificate if flight.needs_panel else None,
            pre_captures=flight.pre.captures,
            post_captures=flight.post.captures,
            mode=flight.mode,
        )
    except Exception as exc:
        log.exception("QA report failed")
        return f"⚠️ The quality report could not be written: {exc}"
    return f"**Quality report:** `{path}`"


def _stop() -> str:
    _cancel.set()
    return "Stopping after the photos in progress…"


def _quit_app() -> str:
    """Close the app, unless a step is running."""
    if not _running.acquire(blocking=False):
        return (
            "❌ Not closed: a step is still running. Wait for it to finish, or press "
            "Stop if it is a calibration, then try again."
        )
    # The lock stays held so nothing new starts. The delay lets this reply reach
    # the browser before the server goes away.
    threading.Timer(1.0, _quit.set).start()
    return "### M3M RadCal has closed\n\nYou can close this browser tab."


def _run_export(
    input_dir: str, progress: gr.Progress = gr.Progress()
) -> Generator[str, None, None]:
    """Convert an already calibrated folder, unless another step is running."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        yield from _convert_folder(input_dir, progress)
    finally:
        _running.release()


def _convert_folder(
    input_dir: str, progress: gr.Progress
) -> Generator[str, None, None]:
    try:
        source = _folder(input_dir, "calibrated photos")
    except InputError as exc:
        yield f"❌ {exc}"
        return
    photos = sorted(p for p in source.iterdir() if p.name.lower().endswith("_refl.tif"))
    if not photos:
        yield "❌ No calibrated photos (names ending in _REFL.TIF) in that folder."
        return
    target = source.with_name(source.name + "_webodm")
    failures: list[str] = []
    for i, photo in enumerate(photos, 1):
        try:
            export_one_uint16(photo, target / photo.name)
        except Exception as exc:
            failures.append(f"❌ {photo.name}: {exc}")
        progress((i, len(photos)), desc="Converting")
        yield f"Converting {i} of {len(photos)}"
    yield "\n\n".join(
        [
            "### Finished\n\n"
            f"{len(photos) - len(failures)} of {len(photos)} converted.",
            f"**Upload these to WebODM:** `{target}`",
            *failures[:10],
        ]
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _folder_row(label: str, value: str, hint: str) -> gr.Textbox:
    with gr.Row(equal_height=False):
        box = gr.Textbox(label=label, value=value, placeholder=hint, scale=6)
        gr.Button("Browse", scale=1, min_width=90).click(_browse_dir, box, box)
    return box


def _pick(saved: dict[str, Any], key: str, options: dict[str, Any]) -> str:
    value = saved.get(key)
    return value if value in options else next(iter(options))


def build_ui() -> gr.Blocks:
    saved = load_settings()
    values = saved.get("panel_values")
    if not (isinstance(values, list) and len(values) == len(BANDS)):
        values = [_BUILTIN_PANEL.reflectance[b] for b in BANDS]

    demo: gr.Blocks
    with gr.Blocks(title="M3M RadCal") as demo:
        gr.Markdown("# Mavic 3M calibration")
        with gr.Tab("Calibrate a flight"):
            gr.Markdown("## 1. Choose folders")
            flight_box = _folder_row(
                "Flight photos",
                saved.get("flight_dir", ""),
                "Folder with the DJI _MS_ .TIF files",
            )
            mode = gr.Radio(
                list(_MODES), value=_pick(saved, "mode", _MODES), label="Calibrate with"
            )
            needs_panel = _MODES[mode.value] is not CalibrationMode.DLS_ONLY
            with gr.Column(visible=needs_panel) as panel_folders:
                pre_box = _folder_row(
                    "Panel photos taken before the flight",
                    saved.get("pre_dir", ""),
                    "Four .TIF files, one per band",
                )
                post_box = _folder_row(
                    "Panel photos taken after the flight",
                    saved.get("post_dir", ""),
                    "Four .TIF files, one per band",
                )
            with gr.Accordion("Panel certificate values", open=False):
                with gr.Row():
                    serial = gr.Textbox(
                        label="Panel serial",
                        value=saved.get("panel_serial", _BUILTIN_PANEL.panel_serial),
                    )
                    cal_date = gr.Textbox(
                        label="Certificate date (YYYY-MM-DD)",
                        value=saved.get("panel_date", _BUILTIN_PANEL.calibration_date),
                    )
                with gr.Row():
                    reflectance = [
                        gr.Number(
                            label=f"{band} reflectance (0 to 1)",
                            value=value,
                            minimum=0,
                            maximum=1,
                            step=0.0001,
                            min_width=120,
                        )
                        for band, value in zip(BANDS, values, strict=True)
                    ]
            with gr.Accordion("More options", open=False):
                output_box = _folder_row(
                    "Output folder",
                    "",
                    "Leave blank for a new folder beside the flight photos",
                )
                center = gr.Radio(
                    list(_CENTERS),
                    value=_pick(saved, "vignette_center", _CENTERS),
                    label="Vignetting centre",
                    info="M3M files store two centres. Use the same choice for every "
                    "flight you compare. Earlier versions used DJI's for all bands.",
                )

            with gr.Column(visible=needs_panel) as outline_step:
                gr.Markdown(
                    "## 2. Outline the panel\n"
                    "The panel is found by its printed marker. If the marker is not "
                    "found, a window opens to draw around the panel. The other bands "
                    "start from that outline, so you usually just press Enter."
                )
                with gr.Row():
                    outline_btn = gr.Button("Outline panel photos")
                    redo = gr.Checkbox(
                        label="Draw by hand, replacing saved outlines", scale=1
                    )
                outline_status = gr.Markdown()

            gr.Markdown("## 3. Calibrate")
            with gr.Row():
                webodm = gr.Checkbox(
                    value=bool(saved.get("webodm", True)),
                    label="Make copies for WebODM on Windows",
                )
                report = gr.Checkbox(
                    value=bool(saved.get("report", True)),
                    label="Write a quality report",
                )
            with gr.Row():
                check_btn = gr.Button("Check flight")
                run_btn = gr.Button("Calibrate", variant="primary")
                stop_btn = gr.Button("Stop", variant="stop")
            status = gr.Markdown(min_height=120)

            form = [
                flight_box,
                pre_box,
                post_box,
                mode,
                center,
                serial,
                cal_date,
                *reflectance,
            ]
            mode.change(
                lambda m: (
                    [gr.update(visible=_MODES[m] is not CalibrationMode.DLS_ONLY)] * 2
                ),
                mode,
                [panel_folders, outline_step],
            )
            # Refill after a page reload, not only when the app starts.
            demo.load(
                lambda: [
                    load_settings().get(k, "")
                    for k in ("flight_dir", "pre_dir", "post_dir")
                ],
                None,
                [flight_box, pre_box, post_box],
            )
            outline_btn.click(_run_outlines, [pre_box, post_box, redo], outline_status)
            check_btn.click(_run_check, [output_box, webodm, *form], status)
            run_btn.click(
                lambda w, r: save_settings({"webodm": w, "report": r}), [webodm, report]
            )
            run_btn.click(_run_calibration, [output_box, webodm, report, *form], status)
            stop_btn.click(_stop, None, status, queue=False)

        with gr.Tab("Convert older results"):
            gr.Markdown(
                "Make WebODM copies of a folder that was already calibrated. "
                "New calibrations can do this in step 3."
            )
            export_box = _folder_row(
                "Calibrated photos", "", "Folder with _REFL.TIF files"
            )
            export_btn = gr.Button("Convert", variant="primary")
            export_status = gr.Markdown()
            export_btn.click(_run_export, export_box, export_status)

        gr.Markdown(
            "Closing this browser tab leaves M3M RadCal running. Use Quit to close it."
        )
        quit_btn = gr.Button("Quit M3M RadCal")
        quit_status = gr.Markdown()
        quit_btn.click(_quit_app, None, quit_status, queue=False)
    return demo


def launch(*, open_browser: bool = True) -> None:
    """Serve the app until the Quit button or Ctrl+C."""
    demo = build_ui()
    demo.launch(
        inbrowser=open_browser,
        server_name="127.0.0.1",
        theme=gr.themes.Soft(),
        quiet=True,
        prevent_thread_lock=True,
    )
    try:
        # Waiting in short steps keeps Ctrl+C working on Windows.
        while not _quit.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    demo.close()


if __name__ == "__main__":
    launch()
