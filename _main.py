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
    try:
        from m3m_radcal.gui import launch

        launch()
    except Exception as exc:  # noqa: BLE001
        _fatal(str(exc))
