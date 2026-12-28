# Next Steps

## Immediate (remaining 5 flight timings)

- [ ] Process each timing through the full pipeline:
  1. `m3m-radcal extract-panel-roi` for pre/post panel images
  2. `m3m-radcal calibrate` with the Sentera panel YAML
  3. `m3m-radcal export-uint16` (native Windows WebODM only)
  4. Run `sort_for_odmt.bat`, verify no Green in `2_NIR_RE_R\`
  5. Upload to WebODM, set `radiometric-calibration: none`
  6. `m3m-radcal fix-band-order` if needed to separate bands
- [ ] Validate temporal consistency: sample roads and bare soil patches across
  all 6 timings. NIR and Red should stay within ±0.02 across dates.
- [ ] Compute NDVI for all timings (Raster Calculator in QGIS or Python/rasterio)
- [ ] Begin statistical analysis of treatment effects (RCBD model)

- [ ] Run `m3m-radcal compare-vignette` on one full flight and settle SPEC §10 item 6
  before calibrating the remaining timings, so all six use the same centre.
- [ ] Rebuild and test the standalone exe on Windows (v0.2.0 was tested on Linux only).

## Future enhancements (not blocking analysis)

- **Docker WebODM instructions**: add to README so the UInt16 conversion step
  can be skipped entirely.
- **Automated panel ROI extraction** (done in v0.2.0; check `_TARGET_TEMPLATE` on more panel sessions): replace manual `extract-panel-roi` clicks
  with fiducial marker detection (OpenCV). Would eliminate the most tedious
  manual step in the workflow.
- **Batch processing script**: run all 6 timings in sequence with a single
  invocation, auto-detecting panel captures by altitude.

## Maintenance reminders

- Recalibrate the Sentera panel every 2 years (or after any physical damage).
- Archive raw flight data separately — do not rely solely on calibrated outputs.
  Raw TIFFs are needed if recalibration is ever required.
- Check XMP metadata field names after any M3M firmware update. DJI has changed
  namespace structure in past firmware versions; the fields read by `metadata.py`
  may shift. Run `m3m-radcal inspect` on a sample image from the new firmware
  and compare against the field list in `metadata.py`.
