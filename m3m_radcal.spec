# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for M3M_RadCal standalone Windows executable."""

import pathlib
import sys as _sys

# Allow analysis to import m3m_radcal from the source tree.
_src = str(pathlib.Path("src").resolve())
if _src not in _sys.path:
    _sys.path.insert(0, _src)

# Locate site-packages so we can collect rasterio.libs DLLs explicitly.
_sp = pathlib.Path(_sys.exec_prefix) / "Lib" / "site-packages"

from PyInstaller.utils.hooks import collect_all, collect_submodules  # noqa: E402

block_cipher = None

# ---------------------------------------------------------------------------
# Collect heavy packages (code + data + binaries)
# ---------------------------------------------------------------------------

gradio_datas, gradio_binaries, gradio_hiddenimports = collect_all("gradio")
rasterio_datas, rasterio_binaries, rasterio_hiddenimports = collect_all("rasterio")
httpx_datas, httpx_binaries, httpx_hiddenimports = collect_all("httpx")
safehttpx_datas, safehttpx_binaries, safehttpx_hiddenimports = collect_all("safehttpx")
groovy_datas, groovy_binaries, groovy_hiddenimports = collect_all("groovy")
uvicorn_datas, uvicorn_binaries, uvicorn_hiddenimports = collect_all("uvicorn")
cv2_datas, cv2_binaries, cv2_hiddenimports = collect_all("cv2")

# rasterio uses delvewheel: DLLs live in rasterio.libs/ next to the package dir.
# Preserve that layout so rasterio.__init__'s os.add_dll_directory() still works.
_rasterio_libs = _sp / "rasterio.libs"
if _rasterio_libs.exists():
    rasterio_binaries += [
        (str(dll), "rasterio.libs")
        for dll in _rasterio_libs.glob("*.dll")
    ]

# opencv-contrib-python uses the same delvewheel layout.
_cv2_libs = _sp / "cv2" / "libs"
if _cv2_libs.exists():
    cv2_binaries += [
        (str(dll), "cv2/libs")
        for dll in _cv2_libs.glob("*.dll")
    ]

m3m_hiddenimports = collect_submodules("m3m_radcal")

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

a = Analysis(
    ["_main.py"],
    pathex=["src"],
    binaries=[
        ("exiftool.exe", "."),  # bundled exiftool; runtime hook adds . to PATH
    ] + rasterio_binaries + gradio_binaries + httpx_binaries + safehttpx_binaries + groovy_binaries + uvicorn_binaries + cv2_binaries,
    datas=[
        ("src/m3m_radcal", "m3m_radcal"),
        ("README.md", "."),
        ("exiftool_files", "exiftool_files"),  # bundled exiftool's Perl runtime/modules
    ] + gradio_datas + rasterio_datas + httpx_datas + safehttpx_datas + groovy_datas + uvicorn_datas + cv2_datas,
    hiddenimports=m3m_hiddenimports + [
        # rasterio Cython extensions often missed by static analysis
        "rasterio._shim",
        "rasterio.control",
        "rasterio.crs",
        "rasterio.features",
        "rasterio.fill",
        "rasterio.merge",
        "rasterio.plot",
        "rasterio.profiles",
        "rasterio.sample",
        "rasterio.transform",
        "rasterio.vrt",
        "rasterio.warp",
        "rasterio.windows",
        # matplotlib backends: Agg/SVG/PDF for QA report, TkAgg for ROI window
        "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_svg",
        "matplotlib.backends.backend_pdf",
        "matplotlib.backends.backend_tkagg",
        "matplotlib.backends._backend_tk",
        # common misses
        "PIL._imaging",
        "yaml",
        "click",
        "typer",
        "exiftool",
        "exiftool.helper",
        "fpdf",
        "fpdf.output",
        "tqdm",
        "tkinter",
        "tkinter.filedialog",
        "tkinter.messagebox",
        # app window; the DLLs come from the hooks for webview and pythonnet
        "webview.platforms.winforms",
        "webview.platforms.edgechromium",
        "clr",
        # opencv-contrib-python (ArUco panel detection)
        "cv2",
        "cv2.aruco",
    ] + gradio_hiddenimports + rasterio_hiddenimports + httpx_hiddenimports + safehttpx_hiddenimports + groovy_hiddenimports + uvicorn_hiddenimports + cv2_hiddenimports,
    hookspath=["installer"],
    hooksconfig={},
    runtime_hooks=["installer/runtime_hook.py"],
    excludes=[
        "pytest",
        "pytest_cov",
        "IPython",
        "ipykernel",
        "jupyter",
        "sphinx",
        "mypy",
        "ruff",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="M3M_RadCal",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX is optional – if not installed PyInstaller skips it silently.
    # Set upx=False to avoid antivirus false-positives on shared machines.
    upx=True,
    upx_exclude=["*.dll", "*.pyd"],  # DLLs/pyds can break if UPX-compressed
    runtime_tmpdir=None,
    console=False,   # No console window; startup errors shown via tkinter dialog.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="icon.ico",
)
