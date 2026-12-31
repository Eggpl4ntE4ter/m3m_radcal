# M3M Radiometric Calibration Tool — Specification

A Python CLI tool that converts raw DJI Mavic 3M multispectral images (`.TIF`) into surface reflectance GeoTIFFs ready for orthomosaic processing in WebODM. Calibration uses DJI's documented per-image correction model combined with a Sentera Calibrated Reflectance Panel for absolute reflectance scaling.

This document is the build spec. Hand it to Claude Code along with `CLAUDE.md`, and Claude Code builds it module by module against your real flight data.

---

## 1. Background and rationale

The DJI Mavic 3M's multispectral camera produces 16-bit single-band TIFFs (one each for Green 560, Red 650, Red Edge 730, NIR 860). DJI's official `Mavic 3M Image Processing Guide` (2023) documents the per-image correction math, and the XMP metadata embedded in every TIFF carries all the per-image parameters needed (exposure, gain, black level, vignetting polynomial, DLS2 irradiance).

**However, two important facts shape this tool's design:**

1. **The M3M produces *relative* radiance, not absolute reflectance.** DJI's processing guide gives you everything you need to compute a per-pixel value proportional to band reflectance (Eq. 4–6 in the guide), but the absolute scaling factor (called `ρ_NIR` in the guide) is not provided per camera and cannot be derived from metadata alone. Without a calibrated reflectance panel, you can only compute correct *band ratios* (NDVI, NDRE, etc.) — not correct *absolute reflectance*.
2. **The community consensus (ODM forum, Pix4D community) confirms this.** Users report 1–3% reflectance over vegetation when running M3M images through DLS-only calibration, an order of magnitude too low. The fix is a panel-based correction factor applied after DJI's per-image math.

**This tool's job is therefore to:**
- Apply DJI's documented per-image corrections (vignetting, black level, exposure, gain, DLS2 irradiance) to produce relative reflectance values.
- Anchor those relative values to absolute reflectance using a Sentera panel captured before and after each flight, with linear time-interpolation between the two captures.
- Output 32-bit float GeoTIFFs preserving all metadata needed by WebODM for downstream orthomosaic processing.

The output is *per-image calibrated TIFFs*, not a calibrated orthomosaic. WebODM consumes these files directly with `radiometric-calibration: none` (since calibration is already applied).

---

## 2. References (authoritative sources)

These are the references Claude Code should consult when implementing or verifying behavior:

- **DJI Mavic 3M Image Processing Guide** (PDF, v1.0 2023.08): https://dl.djicdn.com/downloads/DJI_Mavic_3_Enterprise/20230829/Mavic_3M_Image_Processing_Guide_EN.pdf — primary source for vignetting (Eq. 7–8), per-band radiance (Eq. 9), and the NDVI formula. Every formula in `calibration.py` should cite the equation number from this guide.
- **DJI Mavic 3M product specs**: https://ag.dji.com/mavic-3-m/specs — sensor dimensions (2592×1944, 16-bit), band wavelengths, FOV (73.91°), focal length (25 mm equiv.).
- **OpenDroneMap `multispectral.py`**: https://github.com/OpenDroneMap/ODM/blob/master/opendm/multispectral.py — reference implementation of `dn_to_reflectance()` for DJI sensors. Cross-check against this for the vignetting and DLS sign conventions.
- **OpenDroneMap forum thread on M3M low-reflectance issue**: https://community.opendronemap.org/t/radiometric-calibration-seems-wrong-for-the-dji-mavic-3m/22693 — confirms the relative-vs-absolute issue and the panel-correction approach.
- **Sentera Calibrated Reflectance Panel calibration certificate** — user-provided, contains per-band reflectance values for the specific panel serial.

---

## 3. Calibration math

This is the full math the tool implements. Every term is sourced from the DJI guide unless noted otherwise.

### 3.1 Step 1 — Black level subtraction and normalization

For each pixel of raw 16-bit DN value `I_raw`:

```
I_normalized = (I_raw - BlackLevel) / 2^BitsPerSample
```

Where `BlackLevel` is from XMP `drone-dji:BlackLevel` (typically 3200) and `BitsPerSample` is from EXIF `IFD0:BitsPerSample` (typically 16, so divisor is 65536).

Pixels where `I_raw < BlackLevel` should be clamped to 0, not allowed to go negative.

### 3.2 Step 2 — Vignetting correction (DJI Eq. 7–8)

For each pixel `(x, y)`:

```
r = sqrt((x - CenterX)^2 + (y - CenterY)^2)

V(r) = k[5]·r^6 + k[4]·r^5 + k[3]·r^4 + k[2]·r^3 + k[1]·r^2 + k[0]·r + 1.0

I_devignetted = I_normalized × V(r)
```

Where:
- `CenterX, CenterY` depend on the band. Every file stores two centres, and they do not agree (§10 item 6):
  - **Green, Red:** XMP `drone-dji:CalibratedOpticalCenterX/Y` (e.g. 1296.0, 972.0), the one the DJI guide names.
  - **RedEdge, NIR:** XMP-Camera `VignettingCenter` (e.g. 1334, 915 in NIR), the one ODM uses. This deviates from the DJI guide because it fits the measured vignetting better.
  - Panel photos use the same centre as flight photos of their band.
- `k[0]` through `k[5]` are the six coefficients in XMP `drone-dji:VignettingData`, comma-separated. **Order is `k[0], k[1], k[2], k[3], k[4], k[5]`** per the DJI guide. Equivalent field in XMP-Camera namespace is `VignettingPolynomial`.
- The polynomial is in `r` (not `r^2`) — this is unusual; double-check by visualizing a corrected image and confirming the corner darkening is removed without overshoot.

**Important sanity check for Claude Code:** after implementing, run on a real image and confirm:
1. The center pixel correction factor is ≈1.0 (V(r=0) = k[0]·0 + ... + 1.0 = 1.0).
2. The corners of the image become brighter, not darker, and the brightness gradient flattens.
3. The corrected image has no abrupt transitions or rings, which would indicate sign or order errors.

### 3.3 Step 3 — Exposure and gain normalization (DJI Eq. 9)

```
I_radiance = I_devignetted / (SensorGain × ExposureTime / 1e6)
```

Where:
- `SensorGain` from XMP `drone-dji:SensorGain` (e.g. 1.310). Note: this is the analog gain, not ISO, despite EXIF also containing an ISO value.
- `ExposureTime` from XMP `drone-dji:ExposureTime` in **microseconds** (e.g. 1953 = 1.953 ms). The `1e6` divisor converts to seconds. Do NOT use the EXIF `ExposureTime` field which is in seconds — use the XMP value.

The result `I_radiance` is proportional to spectral radiance, in the M3M's internal units.

### 3.4 Step 4 — Sensor calibration parameter (DJI Eq. 4 / Sensor Gain Adjustment)

DJI calibrates each band's sensor against the standard NIR module. The per-band correction factor is:

```
I_camera = I_radiance × pCam
```

Where `pCam` is from XMP `drone-dji:SensorGainAdjustment` (e.g. 0.809563 for NIR). This is `pCam_NIR`, `pCam_Red`, etc. depending on which band's TIFF you're processing.

### 3.5 Step 5 — DLS2 irradiance normalization (DJI Eq. 4)

The DLS2 sun sensor's irradiance value (already calibrated by DJI for sensor-to-DLS2 sensitivity) is in XMP `drone-dji:Irradiance` (e.g. 10481.659). DJI's guide saves this as the product `X_LS × pLS_X`, so we use it directly:

```
I_relative_reflectance = I_camera / Irradiance
```

This produces a value proportional to band reflectance — DJI's `X_camera × pCam_X / (X_LS × pLS_X)` term in Eq. 4. **It is missing only the absolute scaling factor `ρ_X`**, which we obtain from the panel.

**DLS2 attitude check:** the DLS2 has a cosine response. Severe banking (large `SunSensorRoll` or `SunSensorPitch`) makes the irradiance reading unreliable. The DLS2 reports attitude relative to level flight (0° = level), not relative to gimbal pitch. Flag images where `|Roll| > 15°` OR `|Pitch| > 20°` as suspect, but do not exclude them by default — the calibration mode chosen by the user determines what to do. Separate thresholds are used because roll baseline is near zero during cruise while forward cruise pitch is typically 10–20°.

### 3.6 Step 6 — Panel-based absolute scaling

For each panel capture (one before flight, one after), the user (or an interactive ROI tool) selects a polygon over the panel surface in the panel image. The tool then:

1. Runs Steps 1–5 above on the panel image.
2. Computes the mean `I_relative_reflectance` over the ROI pixels (with outlier rejection — drop pixels outside median ± 2×MAD to remove specular hotspots and dust).
3. Computes the panel scaling factor:

```
ρ_band = R_panel_band / mean(I_relative_reflectance_panel)
```

Where `R_panel_band` is the Sentera certificate's reflectance value for that band (e.g. 0.485 for NIR — actual value comes from the panel's certificate file).

For two panel captures (pre-flight and post-flight), compute `ρ_pre` and `ρ_post` separately. Then for each flight image at time `t`, linearly interpolate:

```
ρ(t) = ρ_pre + (ρ_post - ρ_pre) × (t - t_pre) / (t_post - t_pre)
```

Where times come from XMP `drone-dji:UTCAtExposure` (microsecond precision).

The final calibrated reflectance is:

```
R(x, y) = I_relative_reflectance(x, y) × ρ(t)
```

### 3.7 Three calibration modes (user-selectable)

| Mode | Math | When to use |
|---|---|---|
| `panel-only` | Skip Step 5 (DLS2). Use exposure-normalized values directly. ρ comes from panel ELM. | Clear stable days, when you don't trust DLS2 |
| `dls-only` | Apply Steps 1–5 with no panel correction. Output is in M3M relative units (NOT absolute reflectance). | Vegetation index calculations only (NDVI, NDRE) where absolute scaling cancels out |
| `hybrid` (default) | Full Steps 1–6. Panel anchors absolute scale, DLS2 corrects within-flight irradiance variability. | Most flights, especially research-grade work |

The mode is set via CLI flag `--mode {panel-only,dls-only,hybrid}`.

---

## 4. Project structure

```
m3m_radcal/
├── pyproject.toml
├── README.md
├── CLAUDE.md                           # project conventions for Claude Code
├── docs/
│   ├── SPEC.md                         # this document
│   ├── VALIDATION.md                   # validation procedure and results
│   ├── NEXT_STEPS.md                   # open work
│   ├── GIT_WORKFLOW.md                 # git cheat sheet
│   ├── images/                         # screenshot used by the README
│   ├── INSTALLATION_STANDALONE.md      # end-user install guide (standalone exe)
│   ├── RELEASE_PROCESS.md              # step-by-step GitHub release process
│   └── TESTING_STANDALONE.md           # pre-distribution test checklist
├── config/
│   ├── sentera_panel_default.yaml      # template — user copies and edits
│   └── m3m_bands.yaml                  # band metadata (read-only reference)
├── src/m3m_radcal/
│   ├── __init__.py
│   ├── exceptions.py                   # domain exception types (MetadataError, CalibrationError)
│   ├── metadata.py                     # XMP/EXIF parsing → ImageMetadata dataclass
│   ├── vignette.py                     # vignetting correction (DJI Eq. 7–8)
│   ├── exposure.py                     # black level, exposure, gain (DJI Eq. 9)
│   ├── irradiance.py                   # DLS2 normalization (DJI Eq. 4)
│   ├── panel.py                        # panel ROI extraction, ρ computation
│   ├── calibration.py                  # orchestrator: ties steps together per mode
│   ├── batch.py                        # whole-flight checks and parallel run (CLI + GUI)
│   ├── exif.py                         # in-process EXIF/GPS copy
│   ├── vignette_check.py               # compares the two vignetting centres
│   ├── settings.py                     # remembers GUI inputs
│   ├── interpolation.py                # time-based ρ interpolation
│   ├── io_geotiff.py                   # reading raw TIFF, writing calibrated TIFF
│   ├── export.py                       # Float32 → UInt16 compatibility export (§5.11)
│   ├── qa.py                           # quality report: judging and PDF (§5.9)
│   ├── qa_photos.py                    # quality report: reads the calibrated files
│   ├── qa_consistency.py               # quality report: compares overlapping photos
│   ├── _roi_worker.py                  # panel drawing window (own process)
│   ├── gui.py                          # Gradio desktop GUI (launched by `m3m-radcal gui`)
│   ├── gui_theme.py                    # GUI colours and styling
│   ├── desktop.py                      # shows the GUI in its own window (Windows)
│   └── cli.py                          # Typer-based CLI entry point
├── tests/
│   ├── conftest.py                     # fixtures including paths to sample data
│   ├── simulated_flight.py             # synthetic flight for the QA tests
│   ├── test_*.py                       # one per module
│   └── data/                           # small sample images for unit tests
├── scripts/visualize_panel_roi.py      # draws the detected panel outline on a photo
├── _main.py                            # entry point of the standalone exe
├── create_icon.py, icon.ico            # app icon and the script that draws it
├── build_exe.bat                       # one-command Windows standalone exe builder
├── installer.iss                       # Inno Setup 6 installer script
└── m3m_radcal.spec                     # PyInstaller spec file
```

---

## 5. Module specifications

### 5.1 `metadata.py`

Parses XMP and EXIF metadata from a single M3M multispectral TIFF and returns a typed dataclass.

**Public API:**

```python
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

@dataclass(frozen=True)
class M3MImageMetadata:
    # Identity
    file_path: Path
    capture_uuid: str           # XMP drone-dji:CaptureUUID — links bands across one trigger
    band_name: str              # "Green" | "Red" | "RedEdge" | "NIR"
    sensor_index: int           # 1=G, 2=R, 3=RE, 4=NIR
    central_wavelength_nm: int  # 560 | 650 | 730 | 860
    bandwidth_fwhm_nm: int      # 16 | 16 | 16 | 26

    # Timing
    utc_at_exposure: datetime   # microsecond precision, from drone-dji:UTCAtExposure

    # Geolocation
    gps_lat: float
    gps_lon: float
    gps_altitude_m: float       # absolute altitude
    relative_altitude_m: float  # above takeoff
    rtk_flag: int               # 0/16/32-49/50

    # Attitude (NED, ZYX)
    gimbal_roll: float
    gimbal_pitch: float
    gimbal_yaw: float
    flight_roll: float
    flight_pitch: float
    flight_yaw: float

    # Radiometric parameters (REQUIRED for calibration)
    bits_per_sample: int        # 16
    black_level: int            # 3200
    sensor_gain: float          # SensorGain
    sensor_gain_adjustment: float  # SensorGainAdjustment (= pCam)
    exposure_time_us: int       # microseconds
    irradiance: float           # DLS2 compensated value
    sun_sensor_yaw: float
    sun_sensor_pitch: float
    sun_sensor_roll: float

    # Vignetting
    vignetting_center_x: float
    vignetting_center_y: float
    vignetting_coefficients: tuple[float, ...]  # length 6, k[0]..k[5]

    # Lens distortion (used downstream by WebODM, not this tool)
    calibrated_focal_length_px: float
    dewarp_data: str            # raw string, not parsed here

    # Image dimensions
    width: int
    height: int


def read_metadata(path: Path) -> M3MImageMetadata:
    """Parse XMP and EXIF from an M3M multispectral TIFF.

    Raises FileNotFoundError if the file doesn't exist.
    Raises MetadataError if any required field is missing or malformed.
    Verifies that drone-dji:DroneModel == "M3M" — raises if not.
    """
```

**Implementation notes:**
- Use `pyexiftool` (wraps the `exiftool` perl binary). It's the only Python lib that reliably parses DJI's XMP namespaces.
- `exiftool` is a system package on Linux/Mac; the standalone exe bundles it.
- Cache parsed metadata to avoid spawning exiftool processes for every image — for a 1000-image flight this matters a lot. Use `pyexiftool.ExifToolHelper` in batch mode.

**Tests:**
- Verify all fields parse correctly from the sample NIR TIFF in `tests/data/`.
- Verify a `MetadataError` is raised for a non-DJI TIFF.
- Verify `vignetting_coefficients` is exactly length 6 and floats.

### 5.2 `vignette.py`

Implements DJI Eq. 7–8.

**Public API:**

```python
import numpy as np
from m3m_radcal.metadata import M3MImageMetadata

def compute_vignetting_correction(metadata: M3MImageMetadata) -> np.ndarray:
    """Return a (height, width) float32 array of correction factors.

    Multiply this elementwise against the normalized image to apply correction.
    The center pixel's factor is exactly 1.0; corners have factors > 1.0.
    """

def apply_vignetting(image: np.ndarray, metadata: M3MImageMetadata) -> np.ndarray:
    """Apply vignetting correction to a normalized image.

    Equivalent to: image * compute_vignetting_correction(metadata)
    """
```

**Implementation notes:**
- Pre-compute the correction matrix once per unique `(width, height, center_x, center_y, coefficients)` tuple — vectorize with `np.meshgrid`.
- The polynomial is in `r` (pixel distance), not `r/r_max` normalized. Verify on real data.
- Cache by metadata hash if processing many images from the same camera.

**Tests:**
- Center pixel correction factor == 1.0 ± 1e-6.
- Correction factor at known corner is > 1.0.
- Correction matrix is symmetric about (CenterX, CenterY).
- Visual smoke test: load a sample image, apply correction, verify corners brightened.

### 5.3 `exposure.py`

Implements black level subtraction, normalization, and exposure/gain normalization (DJI Eq. 9).

**Public API:**

```python
def normalize_to_radiance(
    raw_image: np.ndarray,
    metadata: M3MImageMetadata,
) -> np.ndarray:
    """Apply black level, normalization, and exposure/gain corrections.

    Returns float32 array proportional to spectral radiance (DJI Eq. 9 result).
    Pixels below black level are clamped to 0.
    """
```

**Tests:**
- Clamping: input pixels at `BlackLevel - 100` produce output 0.
- Linearity: doubling input DN above black level doubles output radiance.
- Scale: output mean for typical NIR image is in the expected range (0.0001–0.01 in M3M relative units).

### 5.4 `irradiance.py`

Implements DLS2 irradiance normalization (DJI Eq. 4 last step).

**Public API:**

```python
def normalize_by_irradiance(
    radiance_image: np.ndarray,
    metadata: M3MImageMetadata,
) -> np.ndarray:
    """Divide radiance by DLS2 irradiance and apply SensorGainAdjustment.

    Returns float32 array of relative reflectance (still missing absolute ρ).
    """

def is_attitude_suspect(
    metadata: M3MImageMetadata,
    roll_threshold_deg: float = 15.0,
    pitch_threshold_deg: float = 20.0,
) -> bool:
    """Return True if aircraft attitude during DLS2 reading is severe enough
    to make the irradiance value unreliable.

    DLS2 attitude is relative to level flight (0° = level).
    Separate thresholds for roll (15°) and pitch (20°) because forward
    cruise pitch is typically 10–20°, while roll baseline is near zero.
    """
```

### 5.5 `panel.py`

Handles panel image ROI extraction and ρ computation.

**Public API:**

```python
@dataclass(frozen=True)
class PanelCertificate:
    """Sentera (or other) panel reflectance values per band."""
    panel_serial: str
    calibration_date: str  # ISO date
    reflectance: dict[str, float]  # {"Green": 0.485, "Red": 0.485, ...}

    @classmethod
    def from_yaml(cls, path: Path) -> "PanelCertificate":
        ...

@dataclass(frozen=True)
class PanelCapture:
    """A single panel image (one band) with ROI and computed mean."""
    image_path: Path
    band: str
    capture_time: datetime
    roi_polygon: list[tuple[int, int]]  # pixel coordinates
    mean_relative_reflectance: float    # after Steps 1-5 of calibration
    std_relative_reflectance: float
    n_pixels_used: int                  # after outlier rejection

def extract_panel_roi(
    panel_image_path: Path,
    roi_polygon: list[tuple[int, int]] | None = None,
    interactive: bool = False,
) -> PanelCapture:
    """Extract panel ROI and compute mean relative reflectance.

    If roi_polygon is None, uses the saved sidecar, then the panel's ArUco
    marker. If neither works and interactive=True, opens a matplotlib window
    to draw a polygon. Otherwise raises CalibrationError.

    The polygon is then saved to a sidecar JSON alongside the panel image
    so subsequent runs can use it without prompting.

    Outlier rejection: drop pixels outside median ± 2 × MAD.
    """

def compute_rho(
    panel_capture: PanelCapture,
    panel_certificate: PanelCertificate,
) -> float:
    """Return ρ_band = R_panel / mean(relative_reflectance)."""
```

**Implementation notes:**
- Use `matplotlib.widgets.PolygonSelector` for interactive ROI.
- The ROI sidecar JSON (`<stem>_roi.json`) is saved next to the panel TIFF. It contains three fields: `capture_time` (ISO timestamp), `roi_polygon` (list of `[x, y]` pixel coordinates), and `created_utc` (when the sidecar was written). Panel serial is not stored — the convention of keeping sidecars alongside their TIFFs prevents misapplication.
- Outlier rejection uses Median Absolute Deviation (MAD) for robustness against specular highlights.
- v1 applies the same polygon to all four bands. Per-band offset correction (to account for sub-pixel sensor offsets) is deferred to v2.

### 5.6 `interpolation.py`

Time-based interpolation of ρ between pre- and post-flight panel captures.

```python
def interpolate_rho(
    rho_pre: float,
    t_pre: datetime,
    rho_post: float,
    t_post: datetime,
    t_target: datetime,
) -> float:
    """Linearly interpolate ρ at t_target between pre- and post-flight values.

    Clamps t_target to [t_pre, t_post] — extrapolation is not allowed.
    Logs a warning if t_target is outside the panel-bracketed window.
    """
```

### 5.7 `calibration.py`

Orchestrator. Ties everything together for a single image, given the calibration mode.

```python
from enum import Enum

class CalibrationMode(str, Enum):
    PANEL_ONLY = "panel-only"
    DLS_ONLY = "dls-only"
    HYBRID = "hybrid"

def calibrate_image(
    raw_image_path: Path,
    output_path: Path,
    mode: CalibrationMode,
    panel_certificate: PanelCertificate | None = None,
    panel_pre: PanelCapture | None = None,
    panel_post: PanelCapture | None = None,
) -> CalibrationResult:
    """Apply full calibration to one M3M image and write output GeoTIFF.

    Modes:
      - panel-only: requires panel_certificate, panel_pre, panel_post (same band)
      - dls-only: no panel needed
      - hybrid: requires all panel arguments (same as panel-only but uses DLS2 too)

    Returns a CalibrationResult dataclass with diagnostics (mean reflectance,
    std, attitude flags, ρ used, etc.) for QA aggregation.
    """
```

### 5.8 `io_geotiff.py`

Reading raw TIFFs and writing calibrated GeoTIFFs that WebODM accepts.

**Critical design choice:** the output TIFF must preserve the original XMP metadata exactly, with one modification: add a custom XMP field `m3m_radcal:Calibrated=true` to mark the file as already-calibrated. WebODM's radiometric calibration should be set to `none` for these files.

```python
def read_raw_image(path: Path) -> np.ndarray:
    """Read a single-band 16-bit M3M TIFF as uint16 numpy array."""

def write_calibrated_image(
    output_path: Path,
    reflectance_image: np.ndarray,
    source_metadata: M3MImageMetadata,
    calibration_info: dict,
) -> None:
    """Write a 32-bit float GeoTIFF with reflectance values.

    - Copies all XMP from source TIFF
    - Adds m3m_radcal namespace with calibration parameters used (mode, ρ, etc.)
    - Preserves GPS tags, capture timestamp, vignetting/dewarp data (latter for WebODM)
    - LZW compression to keep file sizes reasonable
    - Embeds nodata = -9999 for pixels that failed calibration (e.g. pre-clamp)
    """
```

**Implementation notes:**
- Read source XMP via rasterio's `xml:XMP` metadata domain (`src.tags(ns="xml:XMP")`), inject the `m3m_radcal:Calibrated=true` marker and any `calibration_info` values directly into the XMP string, and write it back via `dst.update_tags(ns="xml:XMP", ...)` in the same rasterio pass as the pixel data. **Do not use exiftool for XMP copying.** DJI M3M TIFFs embed multispectral metadata (BandName, Irradiance, VignettingData, etc.) in a second XMP packet that exiftool's `-tagsfromfile` silently skips; additionally, exiftool's tag database does not include custom namespaces (like `m3m_radcal`) as writable. The rasterio `xml:XMP` domain reads both XMP packets as a single string, so raw string injection is the only approach that handles both constraints reliably.
- Output dtype: `float32` (sufficient precision for reflectance, half the size of float64).
- File size will be ~5x the input due to dtype change. Document this.

### 5.9 `qa.py`

Generates a per-flight quality report as a five-page PDF (`fpdf2` + `matplotlib`).
`qa_photos.py` reads the calibrated files, `qa_consistency.py` compares overlapping
photos, and `qa.py` judges and draws the results.

```python
def generate_qa_report(
    calibrated_dir: Path,
    output_path: Path,
    *,
    results: list[CalibrationResult] | None = None,
    panel_certificate: PanelCertificate | None = None,
    pre_captures: dict[str, PanelCapture] | None = None,
    post_captures: dict[str, PanelCapture] | None = None,
    mode: CalibrationMode = CalibrationMode.HYBRID,
    sample_every: int = 5,
    n_failed: int = 0,
) -> Path:
```

It works from the calibrated files alone (Float32 or UInt16), which record their own
mode and ρ. Each page has its finding at the top:

| Page | Content | Marked "Check" when |
|---|---|---|
| 1 Summary | All checks, what to do, flight facts | |
| 2 Reflectance panel | ρ before and after, change per band | change > 10% ("Note" > 5%) |
| 3 Spatial consistency | Overlapping photos compared; the average photo, centre to corner | median difference > 0.02 |
| 4 Temporal consistency | Same ground on later flight lines, sun sensor, ρ per photo | estimated drift > 0.02 |
| 5 Reflectance values | Histograms, pixels outside 0-1, plants vs. other ground | > 5% outside ("Problem" > 10%) |

Pages 3 and 4 lay each photo out on flat ground at take-off height, using GPS
position, height and heading (gimbal yaw + roll: straight down, DJI writes the same
direction as roll 0 or as yaw turned by 180 with roll 180). They take the median
difference over the ground two photos share (at least 25% of the frame). If the
shared ground correlates below 0.5, the result is "Not checked".

Drift is fitted to pairs at least 60 s apart (Huber regression of difference on time
gap), together with flight direction and linear slopes across the frame, which
otherwise look like drift. Its standard error is a delete-group jackknife over 10
stretches of the flight. "Check" needs a drift above 0.02 and above twice that error.
The 0.02 limit is the project's tolerance for unchanged ground (docs/VALIDATION.md).
Relative (dls-only) values are shown but not judged. Comparing
flights on different dates is outside this report.

### 5.10 `cli.py`

Typer-based CLI.

```
Usage:
  m3m-radcal calibrate <input_dir> <output_dir>
    [--panel-config PATH]
    [--panel-pre DIR]
    [--panel-post DIR]
    [--mode {panel-only,dls-only,hybrid}]
    [--bands G,R,RE,NIR]
    [--workers N]
    [--qa-report PATH]
    [--uint16-dir DIR]            # also write UInt16 WebODM copies
    [--vignette-center {per-band,optical,camera}]
    [--dry-run]
    [--verbose / -v]

  m3m-radcal compare-vignette <input_dir>
    [--max-images N]
    # shows which vignetting centre suits this camera; see §10 item 6

  m3m-radcal extract-panel-roi <panel_image>
    [--save-roi PATH]
    [--draw]                      # draw by hand, replacing a saved outline
    [--verbose / -v]

  m3m-radcal inspect <image_path>
    [--verbose / -v]
    # prints all parsed metadata for one image — useful for debugging

  m3m-radcal export-uint16 <input_dir> <output_dir>
    [--workers N]
    [--verbose / -v]
    # converts Float32 *_REFL.TIF files to UInt16 for WebODM compatibility
    # see §5.11 for details

  m3m-radcal fix-band-order <orthomosaic>
    [--output-dir / -o DIR]
    [--verbose / -v]
    # splits a multi-band WebODM orthomosaic into named single-band GeoTIFFs
    # prompts interactively for band names; see §16 for context

  m3m-radcal qa <calibrated_dir>
    [--output / -o PATH]          # default: qa_report.pdf
    [--panel-config PATH]
    [--panel-pre DIR]
    [--panel-post DIR]
    [--mode {panel-only,dls-only,hybrid}]
    [--sample-every N]            # every N-th capture for the distributions (default 5)
    [--vignette-center {per-band,optical,camera}]
    [--verbose / -v]
    # generates a multi-page PDF QA report; see §5.9 for report contents

  m3m-radcal gui
    [--no-browser]
    # launches the Gradio desktop GUI; see §5.12 for details
```

**Implementation notes:**
- `batch.calibrate_flight` uses a `ThreadPoolExecutor` (NumPy and GDAL release the GIL). Default `--workers` is the CPU count, up to 8.
- `--dry-run` does everything except writing output files — for sanity-checking before a long batch.
- `--panel-pre DIR` and `--panel-post DIR` each take a **directory** containing panel TIFFs. The CLI discovers TIFFs in that directory that have a `<stem>_roi.json` sidecar alongside them (written by `extract-panel-roi`). One TIFF per band is expected; if multiple TIFFs exist for the same band, the last one in alphabetical order is used.
- `extract-panel-roi` processes one image at a time (one band). Run it once per panel TIFF — i.e. four times per panel capture (G, R, RE, NIR), eight times total for a pre+post session.

---

### 5.11 `export.py`

**Compatibility export — not part of the core calibration pipeline.**

Converts Float32 reflectance GeoTIFFs produced by `calibrate` to UInt16 for
downstream tools (specifically native Windows WebODM builds) that cannot accept
Float32 input.

```python
def export_one_uint16(input_path: Path, output_path: Path) -> None:
    """Convert one Float32 reflectance GeoTIFF to UInt16.

    Scaling: clip to [0, 1], then multiply by 65535 and cast to uint16.
    NODATA (-9999) maps to 0; output nodata is set to 0.
    Preserves: CRS, transform, GCPs, XMP metadata, LZW compression.
    """

def export_uint16_batch(
    input_dir: Path,
    output_dir: Path,
    workers: int = 4,
) -> tuple[int, int]:
    """Convert all *_REFL.TIF files in input_dir. Returns (succeeded, failed)."""
```

**Important constraints:**

- This conversion is **lossy** — quantisation step is 1/65535 ≈ 0.0015%.
  For vegetation science or precision agriculture, use the Float32 outputs.
- The `calibrate` command always produces Float32. `export-uint16` is a
  separate, optional post-processing step. The GUI offers UInt16 only (the
  default, for WebODM), Float32 only, or both. UInt16-only runs skip the Float32
  file; the pixels are the same as exporting afterwards.
- Input files must be `*_REFL.TIF` (the output of `calibrate`). Raw TIFFs
  should never be passed to this command.
- Values outside [0, 1] are clipped before scaling (calibration edge cases
  near the panel or overexposed pixels). A debug log entry is not emitted per
  pixel — clip silently.
- Uses `ThreadPoolExecutor` (I/O-bound, not CPU-bound like calibration).

---

### 5.12 `gui.py`

**Gradio desktop GUI — a point-and-click wrapper around the CLI.**

Launched via `m3m-radcal gui` or by double-clicking the standalone `.exe`. Two tabs: "Calibrate a flight" (with the WebODM copies and quality report) and "Convert older results" (UInt16 copies of an earlier folder). All processing is delegated to the same Python functions used by the CLI — the GUI adds no calibration logic of its own.

The calibrate tab is three numbered steps (flight photos, reflectance panel, calibrate). Each holds its own inputs and buttons, and its heading says what is still missing. The steps fill the window: stacked when it is narrow, side by side from 1250 px. Colours are InnoTech Alberta's, from the Alberta Innovates Brand Guidelines (January 2020), pp. 26 and 29; see `gui_theme.py`.

```python
def launch(open_browser: bool = True) -> None:
    """Build and launch the Gradio app.

    On Windows the app opens in its own window (desktop.py: pywebview with Edge
    WebView2) and closing the window quits. If WebView2 is missing or the window
    fails to open, it opens in the browser instead, where the Quit button closes it.
    open_browser=False opens neither.
    """
```

The standalone exe bundles this GUI together with all dependencies and a copy of `exiftool.exe` so end users need no Python installation. See `build_exe.bat`, `docs/INSTALLATION_STANDALONE.md`, and `docs/RELEASE_PROCESS.md` for build and distribution details.

---

## 6. Configuration files

### 6.1 `config/sentera_panel_default.yaml`

```yaml
# Sentera Calibrated Reflectance Panel
# Copy this file, edit with values from YOUR panel's calibration certificate,
# and pass to m3m-radcal via --panel-config.
panel_serial: "REPLACE_WITH_YOUR_SERIAL"
calibration_date: "YYYY-MM-DD"
manufacturer: "Sentera"
model: "Calibrated Reflectance Panel"

# Per-band reflectance values from the certificate.
# Sentera certificates typically give values in 5 or 10 nm increments;
# use the value closest to the M3M band center, OR integrate over the band's FWHM.
# M3M band centers: Green=560, Red=650, RedEdge=730, NIR=860 nm.
reflectance:
  Green: 0.485     # at 560 nm — REPLACE WITH YOUR CERTIFICATE'S VALUE
  Red: 0.485       # at 650 nm
  RedEdge: 0.485   # at 730 nm
  NIR: 0.485       # at 860 nm

# Panel age warning: tool warns if calibration_date is older than this many years.
max_age_years: 2
```

### 6.2 `config/m3m_bands.yaml`

```yaml
# DJI Mavic 3M multispectral band reference. Read-only — do not edit.
# Source: DJI Mavic 3M product specs and Image Processing Guide.
bands:
  Green:
    sensor_index: 1
    center_wavelength_nm: 560
    bandwidth_fwhm_nm: 16
    filename_token: "MS_G"
  Red:
    sensor_index: 2
    center_wavelength_nm: 650
    bandwidth_fwhm_nm: 16
    filename_token: "MS_R"
  RedEdge:
    sensor_index: 3
    center_wavelength_nm: 730
    bandwidth_fwhm_nm: 16
    filename_token: "MS_RE"
  NIR:
    sensor_index: 4
    center_wavelength_nm: 860
    bandwidth_fwhm_nm: 26
    filename_token: "MS_NIR"
```

---

## 7. File naming convention

The tool consumes DJI's default file naming. **Do not rename input files.** DJI's pattern is:

- Multispectral: `DJI_<YYYYMMDDHHMMSS>_<NNNN>_MS_<BAND>.TIF`
  - e.g. `DJI_20250611160251_0001_MS_NIR.TIF`
- RGB: `DJI_<YYYYMMDDHHMMSS>_<NNNN>_D.JPG`

The tool determines the band from XMP metadata (`drone-dji:BandName`), not the filename — files renamed by the user still work correctly. The filename is preserved on output with a suffix:

- Input: `DJI_20250611160251_0001_MS_NIR.TIF`
- Output: `DJI_20250611160251_0001_MS_NIR_REFL.TIF`

This makes it impossible to accidentally overwrite originals and trivially clear from a directory listing which files have been calibrated.

---

## 8. End-user workflow

This is what Theodore will actually do, day to day. The README describes the same steps in the app:

1. **Once per panel:** edit `sentera_panel.yaml` with your panel's certificate values. Save in your project directory.
2. **Each flight, on the field:**
   - Before takeoff: hover the M3M ~1.5–2 m above the panel, capture at least one image per band with good exposure.
   - Fly the mission as normal.
   - After return-to-home but before landing: hover over the panel again, capture another set.
3. **Back at the office:**
   - Copy SD card contents to a flight directory, e.g. `~/flights/2025-06-11_canola_VS01/`.
   - Identify the pre- and post-flight panel images. Move them into separate directories:
     ```
     raw_panels/panel-pre/   ← pre-flight panel TIFFs (4 bands)
     raw_panels/panel-post/  ← post-flight panel TIFFs (4 bands)
     ```
   - Run `extract-panel-roi` once for each panel TIFF (4 per panel session = 8 total):
     ```
     m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_G.TIF
     m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_R.TIF
     m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_RE.TIF
     m3m-radcal extract-panel-roi raw_panels/panel-pre/DJI_..._MS_NIR.TIF
     # repeat for panel-post
     ```
     A `_roi.json` sidecar is saved next to each TIF automatically.
   - Run calibration:
     ```
     m3m-radcal calibrate ./raw ./calibrated \
       --panel-config sentera_panel.yaml \
       --panel-pre  raw_panels/panel-pre/ \
       --panel-post raw_panels/panel-post/ \
       --mode hybrid
     ```
   - Review the QA report (`./calibrated/qa_report.pdf`) — check ρ drift between pre/post (large drift = inconsistent illumination, consider re-flying or accepting larger uncertainty).
4. **In WebODM:** create a project, drag in `./calibrated/*.TIF` and `./raw/*_D.JPG` (RGB), set `radiometric-calibration: none`, process as normal.

---

## 9. Test strategy

### 9.1 Unit tests
Each module gets unit tests with synthetic inputs where possible (e.g. test exposure normalization with a known DN/exposure/gain → known output).

### 9.2 Integration tests
- `tests/data/` contains 2-3 sample M3M TIFFs (one per band, ideally a small flight with ~10 images). These are real files committed to the repo for reproducibility.
- An end-to-end integration test that calibrates the sample data and snapshots the output mean/std per band. Regression detection: if any future code change moves the output by > 0.1% from the snapshot, the test fails.

### 9.3 Cross-validation against external tools
This is the gold standard: run the same flight through DJI Terra OR Pix4D OR ODM with their built-in radiometric calibration, and compare per-pixel reflectance against this tool's output. Document expected differences (Pix4D and DJI Terra both apply panel correction, so should match closely; ODM's relative-only mode will be off by ρ).

This validation is a **manual, periodic step**, not an automated test. `docs/VALIDATION.md` holds the validation done so far.

### 9.4 Visual sanity checks
- Open the calibrated TIFF in QGIS, set min/max stretch to 0.0–1.0.
- Vegetation should read 0.4–0.7 in NIR, 0.05–0.15 in Red.
- Bare soil should read 0.20–0.35 across all bands.
- Calibrated reflectance panel pixels should read very close to the certificate values.

---

## 10. Open questions and decision points

These are points where Claude Code should pause and ask Theodore (or verify against ODM source) before guessing.

**Resolved:**

1. **Vignetting polynomial sign convention.** *(Resolved.)* The implementation applies the DJI polynomial as written (multiply radiance by `k[5]·r⁶ + ... + k[0]·r + 1.0`). Validated against real M3M data — corner brightening is correct.
2. **`SensorGainAdjustment` semantics.** *(Resolved.)* Treated as a multiplicative per-band factor (`pCam` in DJI Eq. 4), applied after exposure normalisation. Validated against real data producing sensible vegetation reflectance values.
3. **Panel reflectance band-matching.** *(Resolved.)* v1 uses the M3M band-center wavelength value from the Sentera certificate. No FWHM integration. Users should note this in their methodology.
4. **Time interpolation of ρ.** *(Resolved.)* v1 uses linear interpolation between pre- and post-flight ρ. The QA report (§5.9) plots the DLS2 irradiance time series so the user can judge whether linear is reasonable.
5. **Multi-image panel averaging.** *(Resolved for v1.)* The CLI loads one panel TIFF per band per session (the last alphabetically if multiple exist). Multi-image averaging (median across 3–4 captures) is deferred to v2.

6. **Vignetting centre.** *(Resolved for one aircraft; changes RedEdge and NIR pixel values.)*
   Every M3M file holds two: `drone-dji:CalibratedOpticalCenterX/Y` (the DJI guide's
   wording) and `Camera:VignettingCenter` (used by ODM). The default, `per-band`, uses the
   one nearer the best-fitting centre of each band, measured on two full flights
   (2025-07-04 and 2025-08-01, about 194 photos per band on the first):

   | Band | Best fit, Jul 4 / Aug 1 | Pixels from DJI's | Pixels from ODM's | Default |
   |---|---|---|---|---|
   | Green | (1286, 964) / (1286, 965) | 13 / 12 | 49 / 49 | DJI |
   | Red | (1298, 950) / (1298, 950) | 23 / 22 | 28 / 28 | DJI (near tie) |
   | RedEdge | (1253, 958) / (1254, 959) | 45 / 44 | 19 / 19 | ODM |
   | NIR | (1337, 915) / (1339, 915) | 70 / 71 | 3 / 5 | ODM |

   Effect of leaving DJI's centre for RedEdge and NIR: pixels change by -11% to +14%
   and -15% to +20% at the farthest corners (median about 2%); Green and Red do not
   change. Over the 194 July 4 captures, the typical pixel moves by 0.009 in NDVI and
   0.016 in NDRE (95% within 0.028 and 0.040). The average left-to-right difference
   across a photo falls from 0.041 to 0.013 in NDVI and from 0.079 to 0.016 in NDRE.

   Another aircraft may differ: run `m3m-radcal compare-vignette` on a full flight.
   `--vignette-center optical` forces DJI's centre for every band and reproduces results
   made before this change. Never mix the two when comparing flights.

---

## 11. Dependencies

```toml
# pyproject.toml dependencies
[project]
dependencies = [
    "numpy>=1.26",
    "rasterio>=1.3",
    "pyexiftool>=0.5",
    "typer>=0.12",
    "pyyaml>=6.0",
    "matplotlib>=3.8",      # for interactive ROI selection and QA plots
    "fpdf2>=2.7",           # for PDF QA report generation (qa.py)
    "gradio>=6.0",          # for desktop GUI (gui.py / m3m-radcal gui)
    "pywebview>=6.0; sys_platform == 'win32'",  # shows the GUI in its own window
    "tqdm>=4.66",           # progress bars for batch
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "ruff>=0.5",
    "mypy>=1.10",
]
aruco = [
    "opencv-contrib-python>=4.7",  # automatic panel detection; optional
]
```

System dependency: `exiftool` (Perl-based, install via `apt`/`brew`/`choco`).

---

## 12. Implementation order (suggested for Claude Code)

Build and validate one module at a time. Don't try to write the whole thing then debug at the end.

1. `metadata.py` + tests — most surprises hide here. Validate against the sample TIFF in `tests/data/`.
2. `vignette.py` + tests — verify visually with a single image.
3. `exposure.py` + tests.
4. `irradiance.py` + tests.
5. `io_geotiff.py` + tests — important to verify XMP preservation works before building things that depend on output files.
6. `panel.py` + tests — needs interactive ROI, save sample ROI JSON to repo.
7. `interpolation.py` + tests.
8. `calibration.py` — orchestrator, ties it all together.
9. `cli.py` — Typer wrapper.
10. `export.py` — UInt16 compatibility export; add `export-uint16` and `fix-band-order` CLI commands.
11. `qa.py` — PDF QA report; add standalone `qa` CLI command.
12. `gui.py` — Gradio desktop GUI; add `gui` CLI command.

After each module is done, commit to git. After steps 5 and 8, run a manual visual validation in QGIS.

---

## 13. Out of scope for v1

These are deliberately not in v1, to keep scope contained. Later ideas are in `docs/NEXT_STEPS.md`:

- Lens distortion correction (DJI's `DewarpData` and `DewarpHMatrix`) — WebODM handles this.
- Band alignment (DJI's `CalibratedHMatrix`) — WebODM handles this.
- DJI Cloud API or Pix4D Cloud direct integration.
- A QGIS plugin wrapper.
- Batch processing of multiple flights with auto-detection of pre/post panel captures.
- Advanced atmospheric correction (DOS, FLAASH, etc.).
- Multi-panel ELM (using two panels of different reflectance for a two-point fit).
- Confidence intervals or per-pixel uncertainty propagation.
- Real-time processing during flight.

---

## 14. Performance targets

For a typical 600-image multispectral flight (150 captures × 4 bands):
- Calibration: under 5 minutes on an 8-core workstation.
- Memory: under 4 GB peak (process images in parallel, not all at once).
- Output disk: ~5 GB (4× input size due to float32 vs uint16).

---

## 15. Implementation history

Key decisions made during v1 implementation that diverged from or refined the original spec:

- **`XMP:BandName` value for Red Edge is `"RedEdge"` (no space).** The spec and early code used `"Red Edge"`. Corrected to `"RedEdge"` after validating against real M3M TIFFs. All band-name comparisons in the codebase use `"RedEdge"`.

- **ROI sidecar format is flat (`roi_polygon`), not per-band.** Early design sketches suggested a `rois_by_band` dict to allow per-band offsets. v1 instead saves a single `roi_polygon` list in each per-image sidecar (`<stem>_roi.json`), applied identically to all four bands. This is sufficient because M3M sensor offsets are small relative to typical panel sizes. Per-band offset correction is deferred to v2.

- **`--panel-pre` / `--panel-post` take a directory, not a JSON file.** The original §8 workflow showed `--panel-pre ./pre_panel_roi.json`. The implementation takes a directory; the CLI discovers TIFFs that have accompanying `_roi.json` sidecars. This makes the workflow more natural (no manual file renaming or aggregation step).

- **`extract-panel-roi` processes one image at a time.** The original spec implied a single invocation could handle all four bands via `[--bands G,R,RE,NIR]`. The actual command takes one TIFF per call and infers the band from metadata. Users run it four times per panel session.

- **Panel identification is manual in v1.** The spec mentioned automatic detection of pre/post panel captures. v1 requires the user to identify panel images and place them in `panel-pre/` and `panel-post/` directories. Automatic partitioning (altitude-based or time-bracket fallback) is deferred to v2.


### v0.2.0

- **The vignetting centre depends on the band** (§3.2, §10 item 6). RedEdge and NIR now
  use `Camera:VignettingCenter`, so their pixels differ from v0.1.0. Green and Red do
  not. `--vignette-center optical` restores the v0.1.0 values.
- **No exiftool process per image.** Metadata for the whole flight is read once. EXIF is
  copied in-process by `exif.py`, falling back to exiftool for unfamiliar TIFF layouts.
  Pixels are identical to v0.1.0. Make, Model, capture time and the Exif IFD (focal
  length) are now copied as well as GPS.
- **CLI and GUI share `batch.py`.** The GUI no longer starts
  `sys.executable -m m3m_radcal.cli`. In the frozen exe, `sys.executable` is the app
  itself, so that call opened a second GUI instead of calibrating. `_main.py` also
  accepts a hidden `--_cli` flag to run a CLI command from the exe.
- **The panel is found by its ArUco marker** (`DICT_6X6_100`), with the drawing window
  as the fallback. The rectangle's position relative to the marker (`_TARGET_TEMPLATE`)
  was fitted to one outline from one panel session (2025-08-01): its 8 sidecars hold
  the same polygon, which overlaps the target's black rim in NIR and RedEdge. A brightness
  search only suggests a starting outline in the window, because it also finds bright
  ground in photos with no panel.
- **`RtkFlag` is optional.** Some pre-flight panel photos lack it and no formula uses it.
- **Problems are reported before the run** by `batch.check_flight`; FAIL items stop it.

---

## 16. Deployment Notes

Lessons learned during the first real-data validation (2025-08-01 Pulses flight,
Vegreville AB). See `docs/VALIDATION.md` for measured reflectance values.

### Float32 → UInt16 export

Native Windows WebODM cannot ingest Float32 GeoTIFFs. Use the `export-uint16`
subcommand before uploading:

```
m3m-radcal export-uint16 calibrated/ calibrated_uint16/
```

Docker WebODM handles Float32 directly — skip this step if using Docker.
The conversion is lossy (~0.0015% quantisation error) and is for compatibility
only; the Float32 outputs from `calibrate` remain the authoritative products.

### WebODM band ordering

WebODM assigns bands in alphabetical order by filename. For the `2_NIR_RE_R`
folder, DJI filenames sort as: `MS_NIR` → `MS_R` → `MS_RE`, producing:

| WebODM Band | Spectral band |
|-------------|---------------|
| Band 1      | NIR           |
| Band 2      | Red           |
| Band 3      | RedEdge       |

Rename bands in QGIS after loading (Layer Properties → Symbology → Band labels),
or use `m3m-radcal fix-band-order` to split the orthomosaic into named
single-band GeoTIFFs.

`sort_for_odmt.bat` (kept with the flight data, not in this repository) uses anchored glob patterns (`*_MS_NIR_REFL.TIF`
etc.) and includes a post-sort verification step that warns if Green files end
up in `2_NIR_RE_R/` before you upload.

### fix-band-order utility

If you already have a processed orthomosaic with scrambled bands:

```
m3m-radcal fix-band-order path/to/orthomosaic.tif
```

The command reads the band count, prompts for each band name, confirms the
mapping, then writes one single-band GeoTIFF per band named
`<stem>_<band_name>.tif`. Georeferencing is preserved.

### EXIF GPS requirement

WebODM reads GPS from the EXIF GPS IFD (tag 0x8825), not from XMP
`drone-dji:GpsLatitude`. Rasterio does not copy EXIF IFDs when writing new
TIFFs. Both `write_calibrated_image` (io_geotiff.py) and `export_one_uint16`
(export.py) copy the EXIF from the source file after each write (`exif.py`), using
exiftool only for unfamiliar TIFF layouts. If both fail, a warning is logged and
WebODM will fall back to bag-of-words feature matching with no geolocation.

### Validation reference

See `docs/VALIDATION.md` for the validation procedure and confirmed reflectance
values from the 2025-08-01 flight.
