# m3m_radcal

Converts raw DJI Mavic 3M multispectral TIFFs into surface reflectance GeoTIFFs ready for WebODM/OpenDroneMap orthomosaic processing.

Calibration uses DJI's documented per-image math (vignetting correction, dark current subtraction, exposure normalization, irradiance scaling) plus a Sentera Calibrated Reflectance Panel for absolute reflectance scaling.

See [docs/SPEC.md](docs/SPEC.md) for the full specification.

---

## What this does

1. **Reads** raw DJI Mavic 3M multispectral TIFFs (G, R, RE, NIR bands)
2. **Corrects** sensor artifacts (vignetting, dark current, exposure variation)
3. **Scales** to absolute surface reflectance using a calibrated panel
4. **Outputs** calibrated reflectance GeoTIFFs ready for orthomosaic generation
5. **Reports** a quality PDF: panel change, whether overlapping photos agree, drift during the flight, and reflectance values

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
pip install -e ".[dev,aruco]"   # aruco: finds the panel automatically
python -m pytest                 # verify installation
```

---

## Usage

### Desktop GUI (recommended)

Launch the GUI with:

```bash
m3m-radcal gui
```

On Windows the app opens in its own window. Elsewhere, or if Microsoft Edge
WebView2 is not installed, it opens in the browser at `http://127.0.0.1:7860`.

![The app: flight photos, reflectance panel, calibrate](docs/images/gui-start.png)

**Workflow inside the GUI:**

Each numbered step shows whether it is done and what it still needs.

1. **Flight photos**: choose the flight folder and what to calibrate with.
   Folders, panel values and options are remembered next time.
2. **Reflectance panel**: choose the panel photos from before and after the
   flight, then press **Outline the panel**. The panel is found by its printed
   ArUco marker. If the marker is not found, a window opens to draw it (click
   each corner, then the first corner again, then Enter); each other band starts
   from that outline. Outlines are saved as `_roi.json` beside each photo. Tick
   **Draw by hand** to replace an outline that landed in the wrong place. The
   certificate values are here too.
3. **Calibrate**: **Check flight** lists problems before a long run: swapped or
   missing panel folders, unreadable files, invalid sun sensor, overexposed or
   uneven panel outlines, before/after drift, disk space. **Calibrate** runs
   everything in one go, with the quality report. **Save photos as** sets the
   format: UInt16 for WebODM (in `<flight>_reflectance_webodm`), Float32 for
   analysis in other software (in `<flight>_reflectance`), or both. WebODM on
   Windows only reads UInt16; WebODM in Docker reads both. The output folder and vignetting centre are under **More options**.

**Convert older results** makes WebODM copies of a folder calibrated earlier.

**Quit** or closing the window closes the app, asking first if a step is running.
In the browser, use **Quit**: closing only the tab leaves the app running.

### CLI workflow (advanced use)

```bash
# 0. Outline the panel once per panel session. The marker is found automatically;
#    a drawing window opens if it is not. Add --draw to draw by hand.
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_G.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_R.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_RE.TIF
m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_NIR.TIF
# repeat for panel-post/

# 1. Calibrate, writing WebODM copies and the QA report in the same run
#    (add --dry-run to check the flight without writing anything)
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/ \
  --uint16-dir calibrated_uint16/ \
  --qa-report calibrated/qa_report.pdf

# 2. (Optional) Which vignetting centre suits this camera? Use a full flight.
#    calibrate uses DJI's for Green and Red and ODM's for RedEdge and NIR. Add
#    --vignette-center optical to match folders calibrated before that default.
m3m-radcal compare-vignette raw/

# 3. Quality report for a folder calibrated earlier (Float32 or UInt16). It checks the
#    panel, whether overlapping photos agree, and whether the flight drifted over time
m3m-radcal qa calibrated/ \
  --panel-config panel.yaml \
  --panel-pre  raw_panels/panel-pre/ \
  --panel-post raw_panels/panel-post/

# 4. Upload calibrated/*.TIF to WebODM with radiometric-calibration: none
```

Run `m3m-radcal --help` for all commands and options.

> **Note on `--workers`**: the default is one thread per CPU core, up to 8. Eight
> threads used about 1.5 GB in testing; lower it if the computer runs short of memory.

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
3. Output: `installer_output\M3M_RadCal_Setup_v0.2.0.exe`

For full build/test/release details see:
- `docs/TESTING_STANDALONE.md` — what to verify before distributing
- `docs/RELEASE_PROCESS.md` — step-by-step GitHub release process (no release has been published yet)
- `docs/INSTALLATION_STANDALONE.md` — end-user installation guide

---

## Validation data

Flight data (`m3m_validation/`) is not included in this repository — add it manually on each machine. Only `tests/data/` (small reference images used by the test suite) is version-controlled.

---

## Author

Theodore, Agricultural Research, Vegreville, AB
Developed for RCBD field trial analysis (fungicide efficacy, varietal morphology, ascochyta blight detection)
