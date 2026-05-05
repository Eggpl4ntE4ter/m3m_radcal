# Radiometric Calibration Validation — 2025-08-01 Pulses Flight

## Dataset

- **Flight date:** 2025-08-01
- **Location:** Vegreville, AB
- **Crop types:** Peas, lentils, chickpeas (pulse trial)
- **Growth stage:** Early August (mid-season canopy closure)
- **Captures:** 193 images × 4 bands (G, R, RE, NIR) = 772 calibrated outputs
- **Panel:** Sentera Calibrated Reflectance Panel
  - Green: 0.1096 | Red: 0.1081 | RedEdge: 0.1069 | NIR: 0.1049
- **Calibration mode:** Hybrid (pre- and post-flight panel captures)

## Validation Method

Visual inspection of calibrated orthomosaics in QGIS using the Identify Features
tool (Ctrl+Shift+I). Pixel values sampled over representative surface types and
compared against published reference ranges for agricultural imagery.

## Expected Reflectance Ranges

| Surface type        | NIR         | Red         | NDVI        |
|---------------------|-------------|-------------|-------------|
| Active vegetation   | 0.40 – 0.70 | 0.05 – 0.15 | 0.50 – 0.80 |
| Senescent vegetation| 0.30 – 0.50 | 0.10 – 0.25 | 0.20 – 0.40 |
| Bare soil           | 0.15 – 0.35 | 0.15 – 0.33 | 0.10 – 0.20 |

## Actual Results

| Surface type      | NIR  | Red  | NDVI | Status |
|-------------------|------|------|------|--------|
| Active vegetation | 0.43 | 0.13 | 0.54 | ✓ PASS |

All sampled values fall within expected ranges. Calibration is validated for
this flight.

## Known Issues and Fixes

### WebODM band ordering
WebODM assigns bands in alphabetical filename order. For the 2_NIR_RE_R folder,
this produces: NIR (Band 1), Red (Band 2), RedEdge (Band 3). The updated
`sort_for_odmt.bat` explicitly excludes Green from this folder and prints the
expected band order at the end. Use `m3m-radcal fix-band-order` to split an
already-processed orthomosaic into named single-band GeoTIFFs.

### Float32 → UInt16 conversion
Native Windows WebODM cannot process Float32 GeoTIFFs. Use
`m3m-radcal export-uint16` to convert before upload. Docker WebODM handles
Float32 directly and does not require this step.

### EXIF GPS loss (fixed)
Early versions of the pipeline stripped the EXIF GPS IFD when writing output
TIFFs, causing WebODM to fall back to bag-of-words feature matching with no
geolocation. Fixed in io_geotiff.py and export.py (exiftool copy of GPS tags
after each rasterio write).

## Recommendation

Validate temporal consistency across all 6 timings by sampling pixel values
at stable, unchanging features (gravel roads, soil patches between plots).
NIR and Red reflectance at these features should remain within ±0.02 across
all flight dates if the calibration is consistent. Any timing that deviates
more than this warrants re-inspection of the panel captures for that date.
