# m3m_radcal

**Status**: Active development | Tests: 231/231 passing

Converts raw DJI Mavic 3M multispectral TIFFs into surface reflectance GeoTIFFs ready for WebODM/OpenDroneMap orthomosaic processing.

Calibration uses DJI's documented per-image math (vignetting correction, dark current subtraction, exposure normalization, irradiance scaling) plus a Sentera Calibrated Reflectance Panel for absolute reflectance scaling.

See [docs/SPEC.md](docs/SPEC.md) for the full specification.

---

## What this does

1. **Reads** raw DJI Mavic 3M multispectral TIFFs (G, R, RE, NIR bands)
2. **Corrects** sensor artifacts (vignetting, dark current, exposure variation)
3. **Scales** to absolute surface reflectance using a calibrated panel
4. **Outputs** calibrated reflectance GeoTIFFs ready for orthomosaic generation
5. **Reports** a QA PDF with reflectance distributions, panel correction quality, and vegetation/soil spectral profiles

Typical use: field trial imagery → m3m_radcal → WebODM → georeferenced reflectance maps → NDVI/vegetation indices

---

## Requirements

- Python 3.12+
- [exiftool](https://exiftool.org/) installed system-wide
  - Windows: download the standalone `.exe` from [exiftool.org](https://exiftool.org) and add to PATH
  - macOS: `brew install exiftool`

---

## Installation (fresh clone)

```bash
git clone https://github.com/Eggpl4ntE4ter/m3m_radcal.git
cd m3m_radcal
python -m venv venv
venv\Scripts\Activate.ps1   # Windows
# source venv/bin/activate  # macOS/Linux
pip install -e .
python -m pytest            # verify installation
```

---

## Usage

### Desktop GUI (recommended)

Launch the GUI with:

```bash
m3m-radcal gui
```

The browser opens automatically at `http://127.0.0.1:7860`.

**Workflow inside the GUI:**

1. **Select mode** — Hybrid (default), Panel-only, or DLS2-only
2. **Enter panel folders** — point to the pre-flight and post-flight panel image directories
3. **Step 1 — Draw Panel ROIs**: click "Draw Panel ROIs". A window opens for each panel image that doesn't already have a saved ROI. Left-click to place vertices around the white panel surface, Backspace to undo, **Enter** to confirm. The polygon is saved as a `_roi.json` sidecar and reused on future runs.
4. **Step 2 — Calibrate**: enter the raw image directory and an output directory, then click Calibrate. Progress streams live into the log box.
5. **Export to UInt16** (Export tab) — required only if uploading to native Windows WebODM
6. **Generate QA Report** — produces a PDF with reflectance histograms, panel correction quality (rho consistency), before/after distributions, and NDVI-based vegetation/soil spectral profiles

### CLI workflow (advanced use)

```bash
# 0. Draw panel ROIs once per panel session (interactive)
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_G.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_R.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_RE.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_NIR.TIF
# repeat for panel-post/

# 1. Calibrate raw images to reflectance
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/ \
  --workers 1

# 2. (Optional) Convert to UInt16 for native Windows WebODM
m3m-radcal export-uint16 calibrated/ calibrated_uint16/

# 3. Generate QA report
m3m-radcal qa calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/

# 4. Upload calibrated/*.TIF to WebODM with radiometric-calibration: none
```

Run `m3m-radcal --help` for all commands and options.

> **Note on `--workers`**: the default worker count uses `ThreadPoolExecutor`. If you encounter issues on Windows, pass `--workers 1` to use the single-threaded path.

---

## Panel YAML format

```yaml
panel_serial: "SN-12345"
calibration_date: "2025-04-30"
reflectance:
  Green:   0.1096
  Red:     0.1081
  RedEdge: 0.1069
  NIR:     0.1049
```

Band names must match the XMP `BandName` field in your TIFFs (typically `Green`, `Red`, `RedEdge`, `NIR`).

---

## Building the standalone .exe (no Python required for end users)

Creates `dist\M3M_RadCal.exe` — a single file that bundles the GUI, all
dependencies, and exiftool. End users double-click it; no Python needed.

**Prerequisites (build machine only):**
- Python 3.12+ with the package installed (`pip install -e .`)
- Internet access on first build (downloads exiftool ~5 MB automatically)

**One command to build:**

```bat
build_exe.bat
```

That's it. The script handles everything:
1. Installs PyInstaller
2. Downloads and bundles exiftool
3. Generates the app icon
4. Builds `dist\M3M_RadCal.exe` (~200–250 MB, takes 3–8 min)

Test it: `dist\M3M_RadCal.exe`

**Optional installer** (adds Start Menu + desktop shortcut):
1. Install [Inno Setup 6](https://jrsoftware.org/isdl.php) (free)
2. Run: `"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss`
3. Output: `installer_output\M3M_RadCal_Setup_v0.1.0.exe`

For full build/test/release details see:
- `docs/TESTING_STANDALONE.md` — what to verify before distributing
- `docs/RELEASE_PROCESS.md` — step-by-step GitHub release process
- `docs/INSTALLATION_STANDALONE.md` — end-user installation guide

---

## Validation data

Flight data (`m3m_validation/`) is not included in this repository — add it manually on each machine. Only `tests/data/` (small reference images used by the test suite) is version-controlled.

---

## Author

Theodore, Agricultural Research, Vegreville, AB
Developed for RCBD field trial analysis (fungicide efficacy, varietal morphology, ascochyta blight detection)
