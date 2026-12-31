"""Gradio desktop GUI for m3m-radcal.

Launch with:
    m3m-radcal gui
    python -m m3m_radcal.gui
"""

from __future__ import annotations

import html
import logging
import threading
import time
import warnings
import webbrowser
from collections.abc import Callable, Generator
from dataclasses import dataclass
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
from m3m_radcal.desktop import show_window
from m3m_radcal.export import export_one_uint16
from m3m_radcal.gui_theme import CSS, FORCE_LIGHT, build_theme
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
    calibration_date="2025-04-30",
    reflectance={"Green": 0.1096, "Red": 0.1081, "RedEdge": 0.1069, "NIR": 0.1049},
)
# The date above had the wrong year up to 0.2.0 and was saved with the settings.
_WRONG_BUILTIN_DATE = "2026-04-30"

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


@dataclass(frozen=True, slots=True)
class _Format:
    float32: bool
    uint16: bool


_FORMATS: dict[str, _Format] = {
    "UInt16, for WebODM": _Format(float32=False, uint16=True),
    "Float32, for analysis in other software": _Format(float32=True, uint16=False),
    "Both": _Format(float32=True, uint16=True),
}
_ICON = {Level.OK: "✅", Level.WARN: "⚠️", Level.FAIL: "❌"}

# Tkinter can only safely open one dialog at a time.
_tk_lock = threading.Lock()
# Set by the Stop button, or by closing the window during a step.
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
    """Return (Float32 folder, UInt16 folder for WebODM)."""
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


def _run_check(
    output_dir: str, format_label: str, *form: Any
) -> Generator[str, None, None]:
    yield "Reading photos…"
    try:
        source, flight = _load(*form)
        _, _, checks = _check_output(source, flight, output_dir, format_label)
    except Exception as exc:
        yield f"❌ {exc}"
        return
    ready = not any(c.level is Level.FAIL for c in checks)
    heading = "### Ready to calibrate" if ready else "### Fix these before calibrating"
    yield f"{heading}\n\n{_checks_markdown(checks)}"


def _check_output(
    source: Path, flight: Flight, output_dir: str, format_label: str
) -> tuple[Path | None, Path | None, list[Check]]:
    """Return the Float32 and UInt16 folders, None if not wanted, and the checks."""
    chosen = _FORMATS[format_label]
    float_dir, uint_dir = _output_dirs(source, output_dir)
    checks = check_flight(
        flight,
        float_dir if chosen.float32 else uint_dir,
        uint16=chosen.uint16,
        float32=chosen.float32,
    )
    return (
        float_dir if chosen.float32 else None,
        uint_dir if chosen.uint16 else None,
        checks,
    )


def _run_outlines(
    pre_dir: str, post_dir: str, redo: bool
) -> Generator[str, None, None]:
    """Outline the panel photos, unless another step is running."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        _cancel.clear()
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
    yield "Looking for the panel…"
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
            if _cancel.is_set():
                break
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
    format_label: str,
    report: bool,
    *form: Any,
) -> Generator[str, None, None]:
    """Check, calibrate in the chosen formats and write the report."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        _cancel.clear()
        yield "Reading photos…"
        source, flight = _load(*form)
        float_dir, uint_dir, checks = _check_output(
            source, flight, output_dir, format_label
        )
        if any(c.level is Level.FAIL for c in checks):
            yield f"### Fix these before calibrating\n\n{_checks_markdown(checks)}"
            return
        notes = _checks_markdown([c for c in checks if c.level is Level.WARN])

        started = time.monotonic()
        total = len(flight.images)
        results: list[CalibrationResult] = []
        failures: list[str] = []
        for outcome in calibrate_flight(
            flight, float_dir, uint16_dir=uint_dir, cancel=_cancel
        ):
            if outcome.result is not None:
                results.append(outcome.result)
            else:
                failures.append(f"❌ {outcome.path.name}: {outcome.error}")
            done = len(results) + len(failures)
            left = (time.monotonic() - started) / done * (total - done)
            yield _progress(
                f"Calibrating {done} of {total} (about {_minutes(left)} left)",
                done / total,
            )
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
        ]
        if uint_dir is not None:
            lines.append(
                f"**Upload these to WebODM (UInt16):** `{uint_dir}`, with "
                "`radiometric-calibration` set to `none`"
            )
        if float_dir is not None:
            lines.append(f"**For analysis (Float32):** `{float_dir}`")
        report_dir = float_dir or uint_dir
        if report and results and report_dir is not None:
            yield "\n\n".join([*lines, "Writing the quality report…"])
            lines.append(_write_report(report_dir, flight, results, len(failures)))
        yield "\n\n".join([*lines, *failures[:10], notes])
    except Exception as exc:
        log.exception("Calibration stopped")
        yield f"❌ {exc}"
    finally:
        _running.release()


def _progress(text: str, fraction: float) -> str:
    """Return a line of text with a progress bar under it."""
    return (
        f'{text}\n\n<div class="progress"><div style="width: {fraction:.1%}">'
        "</div></div>"
    )


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def _write_report(
    out: Path, flight: Flight, results: list[CalibrationResult], n_failed: int
) -> str:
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
            n_failed=n_failed,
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
    return "### M3M RadCal has closed\n\nYou can close this page."


def _may_close(ask: Callable[[str], bool]) -> bool:
    """Decide whether the window may close now; ask first if a step is running."""
    if _running.acquire(blocking=False):
        return True  # The lock stays held so nothing new starts.
    if ask(
        "A step is still running.\n\nPress OK to stop it. The app closes once the "
        "photos in progress are finished. Press Cancel to keep it running."
    ):
        _cancel.set()
        threading.Thread(target=_quit_when_idle, daemon=True).start()
    return False


def _quit_when_idle() -> None:
    _running.acquire()
    _quit.set()


def _run_export(input_dir: str) -> Generator[str, None, None]:
    """Convert an already calibrated folder, unless another step is running."""
    if not _running.acquire(blocking=False):
        yield _BUSY
        return
    try:
        _cancel.clear()
        yield from _convert_folder(input_dir)
    finally:
        _running.release()


def _convert_folder(input_dir: str) -> Generator[str, None, None]:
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
        if _cancel.is_set():
            yield f"### Stopped\n\n{i - 1} of {len(photos)} photos were converted."
            return
        try:
            export_one_uint16(photo, target / photo.name)
        except Exception as exc:
            failures.append(f"❌ {photo.name}: {exc}")
        yield _progress(f"Converting {i} of {len(photos)}", i / len(photos))
    yield "\n\n".join(
        [
            "### Finished\n\n"
            f"{len(photos) - len(failures)} of {len(photos)} converted.",
            f"**Upload these to WebODM:** `{target}`",
            *failures[:10],
        ]
    )


# ---------------------------------------------------------------------------
# What each step still needs
# ---------------------------------------------------------------------------


def _head(number: int, title: str, note: str, state: str, tag: str) -> str:
    """Return a step's heading; state is "todo", "ready", "done" or "off"."""
    mark = "✓" if state == "done" else str(number)
    return (
        f'<div class="step-head {state}"><div class="step-num">{mark}</div>'
        f'<div><h2>{title}</h2><p class="step-note">{html.escape(note)}</p>'
        f'</div><span class="step-tag">{tag}</span></div>'
    )


def _photos(text: str, label: str) -> list[Path]:
    """Return a chosen folder's photos, or raise InputError saying what is wrong."""
    folder = _folder(text, label)
    try:
        photos = find_tiffs(folder)
    except OSError as exc:
        raise InputError(f"The {label} folder could not be read.") from exc
    if not photos:
        raise InputError(f"There are no .TIF photos in the {label} folder.")
    return photos


def _panel_note(pre_dir: str, post_dir: str) -> tuple[bool, str]:
    try:
        photos = [
            *_photos(pre_dir, "'before' panel"),
            *_photos(post_dir, "'after' panel"),
        ]
    except InputError as exc:
        return False, str(exc)
    todo = sum(1 for p in photos if not _sidecar_path(p).exists())
    if todo:
        return False, (
            f"{todo} of {len(photos)} panel photos still need an outline. "
            "Press Outline the panel."
        )
    return True, f"All {len(photos)} panel photos are outlined."


def _step_heads(
    flight_dir: str, pre_dir: str, post_dir: str, mode_label: str
) -> list[str]:
    """Return the three step headings, each saying what is still missing.

    This only looks at file names, so it is quick.  Check flight reads the photos.
    """
    try:
        count = len(_photos(flight_dir, "flight photos"))
        flight_ok, flight_note = True, (
            f"{count:,} photo{'' if count == 1 else 's'} found."
        )
    except InputError as exc:
        flight_ok, flight_note = False, str(exc)

    if _MODES[mode_label] is CalibrationMode.DLS_ONLY:
        panel_ok = True
        panel = "Not needed when calibrating with the sun sensor only.", "off", "Skip"
    else:
        panel_ok, note = _panel_note(pre_dir, post_dir)
        panel = (note, "done", "Done") if panel_ok else (note, "todo", "To do")

    missing = [
        step
        for step, ok in (("step 1", flight_ok), ("step 2", panel_ok))
        if not ok
    ]
    run = (
        (f"Finish {' and '.join(missing)} first.", "off", "Waiting")
        if missing
        else ("Everything is in place.", "ready", "Ready")
    )
    return [
        _head(
            1,
            "Flight photos",
            flight_note,
            "done" if flight_ok else "todo",
            "Done" if flight_ok else "To do",
        ),
        _head(2, "Reflectance panel", *panel),
        _head(3, "Calibrate", *run),
    ]


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _folder_row(label: str, value: str, hint: str) -> gr.Textbox:
    with gr.Row(elem_classes="folder-row"):
        box = gr.Textbox(label=label, value=value, placeholder=hint, scale=6)
        gr.Button("Browse").click(_browse_dir, box, box)
    return box


def _panel_date(saved: dict[str, Any]) -> str:
    """The saved certificate date, unless it is the old wrong default."""
    value = str(saved.get("panel_date", _BUILTIN_PANEL.calibration_date))
    untouched = saved.get("panel_serial") == _BUILTIN_PANEL.panel_serial and saved.get(
        "panel_values"
    ) == [_BUILTIN_PANEL.reflectance[b] for b in BANDS]
    if value == _WRONG_BUILTIN_DATE and untouched:
        return _BUILTIN_PANEL.calibration_date
    return value


def _pick(saved: dict[str, Any], key: str, options: dict[str, Any]) -> str:
    value = saved.get(key)
    return value if value in options else next(iter(options))


def _run_buttons(*, running: bool) -> list[Any]:
    """Return updates for Check, Calibrate and Stop."""
    return [gr.update(interactive=not running)] * 2 + [gr.update(interactive=running)]


def build_ui() -> gr.Blocks:
    demo: gr.Blocks
    with gr.Blocks(title="M3M RadCal", fill_width=True) as demo:
        with gr.Row(elem_id="app-header"):
            gr.HTML(
                "<h1>Mavic 3M calibration</h1>"
                "<p>Turn raw drone photos into reflectance, ready for WebODM.</p>"
            )
            quit_btn = gr.Button("Quit", elem_id="quit")
        quit_status = gr.Markdown(elem_classes="result")
        quit_btn.click(_quit_app, None, quit_status, queue=False)
        with gr.Tab("Calibrate a flight"):
            with gr.Column(elem_id="steps"):
                _build_calibrate_tab(demo)
        with gr.Tab("Convert older results"):
            _build_convert_tab()
    return demo


def _build_calibrate_tab(demo: gr.Blocks) -> None:
    saved = load_settings()
    values = saved.get("panel_values")
    if not (isinstance(values, list) and len(values) == len(BANDS)):
        values = [_BUILTIN_PANEL.reflectance[b] for b in BANDS]
    folders = [saved.get(k, "") for k in ("flight_dir", "pre_dir", "post_dir")]
    mode_label = _pick(saved, "mode", _MODES)
    heads = _step_heads(folders[0], folders[1], folders[2], mode_label)

    with gr.Column(elem_classes="step"):
        head_1 = gr.HTML(heads[0])
        flight_box = _folder_row(
            "Flight photos folder",
            folders[0],
            "Folder with the DJI _MS_ .TIF files",
        )
        mode = gr.Radio(
            list(_MODES),
            value=mode_label,
            label="Calibrate with",
            elem_classes="choices",
        )

    with gr.Column(elem_classes="step"):
        head_2 = gr.HTML(heads[1])
        with gr.Column(
            visible=_MODES[mode_label] is not CalibrationMode.DLS_ONLY
        ) as panel_step:
            pre_box = _folder_row(
                "Panel photos from before the flight",
                folders[1],
                "Four .TIF files, one per band",
            )
            post_box = _folder_row(
                "Panel photos from after the flight",
                folders[2],
                "Four .TIF files, one per band",
            )
            with gr.Row(elem_classes="action-row"):
                outline_btn = gr.Button("Outline the panel", variant="primary")
                redo = gr.Checkbox(
                    label="Draw by hand, replacing saved outlines", container=False
                )
            gr.Markdown(
                "The panel is found by its printed marker. If that fails, a window "
                "opens for you to draw around it."
            )
            outline_status = gr.Markdown(elem_classes="result")
            with gr.Accordion("Panel certificate values", open=False):
                with gr.Row():
                    serial = gr.Textbox(
                        label="Panel serial",
                        value=saved.get("panel_serial", _BUILTIN_PANEL.panel_serial),
                    )
                    cal_date = gr.Textbox(
                        label="Certificate date (YYYY-MM-DD)",
                        value=_panel_date(saved),
                    )
                with gr.Row():
                    reflectance = [
                        gr.Number(
                            label=f"{band} (0 to 1)",
                            value=value,
                            minimum=0,
                            maximum=1,
                            step=0.0001,
                            min_width=120,
                        )
                        for band, value in zip(BANDS, values, strict=True)
                    ]

    with gr.Column(elem_classes="step"):
        head_3 = gr.HTML(heads[2])
        output_format = gr.Radio(
            list(_FORMATS),
            value=_pick(saved, "output_format", _FORMATS),
            label="Save photos as",
            info="WebODM on Windows only reads UInt16; in Docker it reads both. "
            "Float32 keeps full precision and values outside 0 to 1.",
            elem_classes="choices",
        )
        report = gr.Checkbox(
            value=bool(saved.get("report", True)),
            label="Write a quality report",
            container=False,
        )
        with gr.Accordion("More options", open=False):
            output_box = _folder_row(
                "Output folder",
                "",
                "Leave blank for a new folder beside the flight photos",
            )
            gr.Markdown(
                "UInt16 photos go to a folder of the same name ending in `_webodm`."
            )
            center = gr.Radio(
                list(_CENTERS),
                value=_pick(saved, "vignette_center", _CENTERS),
                label="Vignetting centre",
                info="M3M files store two centres. Use the same choice for every "
                "flight you compare. Earlier versions used DJI's for all bands.",
                elem_classes="choices",
            )
        with gr.Row(elem_classes="action-row"):
            check_btn = gr.Button("Check flight", min_width=110)
            run_btn = gr.Button("Calibrate", variant="primary", scale=2, min_width=110)
            stop_btn = gr.Button(
                "Stop", variant="stop", interactive=False, min_width=80
            )
        status = gr.Markdown(elem_classes="result")

    form = [flight_box, pre_box, post_box, mode, center, serial, cal_date, *reflectance]
    step_inputs = [flight_box, pre_box, post_box, mode]
    step_heads = [head_1, head_2, head_3]
    run_buttons = [check_btn, run_btn, stop_btn]

    mode.change(
        lambda m: gr.update(visible=_MODES[m] is not CalibrationMode.DLS_ONLY),
        mode,
        panel_step,
    )
    gr.on(
        [flight_box.change, pre_box.change, post_box.change, mode.change],
        _step_heads,
        step_inputs,
        step_heads,
        show_progress="hidden",
    )
    # Refill after a page reload, not only when the app starts.
    demo.load(
        lambda: [
            *(
                load_settings().get(k, "")
                for k in ("flight_dir", "pre_dir", "post_dir")
            ),
            _pick(load_settings(), "mode", _MODES),
        ],
        None,
        step_inputs,
    ).then(_step_heads, step_inputs, step_heads, show_progress="hidden")
    demo.load(lambda: _run_buttons(running=_running.locked()), None, run_buttons)

    outline_btn.click(
        _run_outlines, [pre_box, post_box, redo], outline_status, show_progress="hidden"
    ).then(
        _step_heads, step_inputs, step_heads, show_progress="hidden"
    )
    check_btn.click(
        _run_check, [output_box, output_format, *form], status, show_progress="hidden"
    )
    run_btn.click(
        lambda f, r: save_settings({"output_format": f, "report": r}),
        [output_format, report],
    )
    run_btn.click(
        lambda: _run_buttons(running=True), None, run_buttons, show_progress="hidden"
    ).then(
        _run_calibration,
        [output_box, output_format, report, *form],
        status,
        show_progress="hidden",
    ).then(
        lambda: _run_buttons(running=False), None, run_buttons, show_progress="hidden"
    )
    stop_btn.click(_stop, None, status, queue=False)


def _build_convert_tab() -> None:
    with gr.Column(elem_classes="step"):
        gr.Markdown(
            "Make WebODM copies of a folder that was already calibrated. "
            "New calibrations can save UInt16 directly in step 3."
        )
        export_box = _folder_row(
            "Folder with the calibrated photos", "", "Folder with _REFL.TIF files"
        )
        export_btn = gr.Button("Convert", variant="primary")
        export_status = gr.Markdown(elem_classes="result")
        export_btn.click(
            _run_export, export_box, export_status, show_progress="hidden"
        )


def launch(*, open_browser: bool = True) -> None:
    """Serve the app until it is closed, the Quit button is pressed or Ctrl+C.

    The app opens in its own window on Windows, or in the browser if that is not
    possible.  open_browser=False opens neither.
    """
    demo = build_ui()
    _, url, _ = demo.launch(
        inbrowser=False,
        server_name="127.0.0.1",
        theme=build_theme(),
        css=CSS,
        js=FORCE_LIGHT,
        quiet=True,
        prevent_thread_lock=True,
    )
    try:
        if open_browser:
            if show_window("M3M RadCal", url, _quit, _may_close):
                _quit.set()
            else:
                webbrowser.open(url)
        # Waiting in short steps keeps Ctrl+C working on Windows.
        while not _quit.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    demo.close()


if __name__ == "__main__":
    launch()
