# m3m_radcal

**Status**: Active development | Tests: 231/231 passing

Converts raw DJI Mavic 3M multispectral TIFFs into surface reflectance GeoTIFFs ready for WebODM/OpenDroneMap orthomosaic processing.

Calibration uses DJI's documented per-image math (vignette correction, dark current subtraction, exposure normalization, irradiance scaling) plus a Sentera Calibrated Reflectance Panel for absolute reflectance scaling.

See [docs/SPEC.md](docs/SPEC.md) for the full specification.

---

## What this does

1. **Reads** raw DJI Mavic 3M multispectral TIFFs (G, R, RE, NIR bands)
2. **Corrects** sensor artifacts (vignetting, dark current, exposure variation)
3. **Scales** to absolute surface reflectance using a calibrated panel
4. **Outputs** calibrated reflectance GeoTIFFs ready for orthomosaic generation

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
python -m pytest            # verify installation (should show 204 passing)
```

---

## Usage

### Basic workflow (Docker WebODM or post-processing in QGIS/Python)

```bash
# 0. Draw panel ROIs once per panel session (interactive, 8 images total)
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_G.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_R.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_RE.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_NIR.TIF
# repeat for panel-post/

# 1. Calibrate raw images to reflectance
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/

# 2. Upload calibrated/*.TIF to WebODM with radiometric-calibration: none
```

### Windows WebODM native (requires UInt16 conversion)

```bash
# 1. Calibrate as above
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/

# 2. Convert to UInt16 (native Windows WebODM limitation)
m3m-radcal export-uint16 calibrated/ calibrated_uint16/

# 3. Upload calibrated_uint16/*.TIF to WebODM with radiometric-calibration: none
```

Run `m3m-radcal --help` for all commands and options.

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
