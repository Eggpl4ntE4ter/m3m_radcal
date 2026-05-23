# PyInstaller runtime hook – executes before any imports in the frozen exe.
# Prepends MEIPASS to PATH so the bundled exiftool.exe shadows any system copy.
import os
import sys

if getattr(sys, "frozen", False):
    _meipass = getattr(sys, "_MEIPASS", "")
    if _meipass:
        os.environ["PATH"] = _meipass + os.pathsep + os.environ.get("PATH", "")
