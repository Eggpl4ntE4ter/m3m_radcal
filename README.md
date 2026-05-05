# m3m_radcal

**Status**: Active development | Tests: 204/204 passing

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
# 1. Calibrate raw images to reflectance
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-rois panel_rois.json

# 2. Upload calibrated/*.TIF to WebODM with radiometric-calibration: none
```

### Windows WebODM native (requires UInt16 conversion)

```bash
# 1. Calibrate as above
m3m-radcal calibrate raw/ calibrated/ \
  --panel-config panel.yaml \
  --panel-rois panel_rois.json

# 2. Convert to UInt16 (native Windows WebODM limitation)
m3m-radcal export-uint16 calibrated/ calibrated_uint16/

# 3. Upload calibrated_uint16/*.TIF to WebODM with radiometric-calibration: none
```

Run `m3m-radcal --help` for all commands and options.

---

## Validation data

Flight data (`m3m_validation/`) is not included in this repository — add it manually on each machine. Only `tests/data/` (small reference images used by the test suite) is version-controlled.

---

## Author

Theodore, Agricultural Research, Vegreville, AB
Developed for RCBD field trial analysis (fungicide efficacy, varietal morphology, ascochyta blight detection)
