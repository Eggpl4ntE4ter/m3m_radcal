"""PyInstaller entry point – frozen environment setup then GUI launch."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _setup_frozen_paths() -> None:
    """Prepend MEIPASS to PATH so the bundled exiftool.exe is found first."""
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", ""))
        os.environ["PATH"] = str(meipass) + os.pathsep + os.environ.get("PATH", "")

        # The bundled exiftool.exe ships as a portable Perl build with its
        # modules in exiftool_files/lib. Its own self-location logic fails
        # when it's spawned (via subprocess) from inside a PyInstaller
        # _MEIPASS extraction directory, leaving @INC empty and causing
        # "Can't locate strict.pm in @INC". Setting PERL5LIB explicitly
        # fixes this.
        if sys.platform == "win32":
            os.environ["PERL5LIB"] = str(meipass / "exiftool_files" / "lib")

        # console=False sets sys.stdout/stderr to None; uvicorn calls
        # sys.stdout.isatty() during logging setup and crashes without this.
        import io
        if sys.stdout is None:
            sys.stdout = io.StringIO()
        if sys.stderr is None:
            sys.stderr = io.StringIO()


def _fatal(msg: str) -> None:
    """Show a Windows error dialog then exit."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("M3M RadCal — Startup Error", msg)
        root.destroy()
    except Exception:
        pass
    sys.exit(1)


if __name__ == "__main__":
    _setup_frozen_paths()

    # Hidden flag: spawned by _interactive_roi to run the ROI drawing window on
    # its own main thread, separate from the Gradio server's thread pool.
    if len(sys.argv) == 4 and sys.argv[1] == "--_roi-worker":
        try:
            from m3m_radcal._roi_worker import run as _roi_run

            _roi_run(Path(sys.argv[2]), Path(sys.argv[3]))
        except Exception as exc:  # noqa: BLE001
            _fatal(str(exc))
        sys.exit(0)

    # Hidden flag: spawned by gui._run_calibration to run a CLI subcommand
    # (e.g. "calibrate") as a subprocess. The frozen exe has no `-m` flag, so
    # this re-invokes the Typer app directly with the remaining argv.
    if len(sys.argv) >= 2 and sys.argv[1] == "--_cli":
        from m3m_radcal.cli import app

        app(sys.argv[2:])
        sys.exit(0)

    try:
        from m3m_radcal.gui import launch

        launch()
    except Exception as exc:  # noqa: BLE001
        _fatal(str(exc))
