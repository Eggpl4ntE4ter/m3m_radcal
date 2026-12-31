# Next Steps

## Immediate (remaining 5 flight timings)

- [ ] Process each timing through the full pipeline:
  1. Calibrate in the app (outlines the panel, writes the UInt16 WebODM copies and the quality report)
  2. Run `sort_for_odmt.bat`, verify no Green in `2_NIR_RE_R\`
  3. Upload to WebODM, set `radiometric-calibration: none`
  4. `m3m-radcal fix-band-order` if needed to separate bands
- [ ] Validate temporal consistency: sample roads and bare soil patches across
  all 6 timings. NIR and Red should stay within ±0.02 across dates.
- [ ] Compute NDVI for all timings (Raster Calculator in QGIS or Python/rasterio)
- [ ] Begin statistical analysis of treatment effects (RCBD model)

- [ ] Calibrate all six timings with the same `--vignette-center` (default `per-band`,
  SPEC §10 item 6). Recalibrate any timing processed before that default.

## Future enhancements (not blocking analysis)

- **Automatic panel outline**: check `_TARGET_TEMPLATE` on more panel sessions with
  `scripts/visualize_panel_roi.py`.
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
