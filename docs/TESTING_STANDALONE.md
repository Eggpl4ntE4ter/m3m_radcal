# Testing the Standalone Executable

Run through this checklist before uploading a release build.

## Pre-release checklist

### Build machine (your development PC)

- [ ] `build_exe.bat` completed without errors
- [ ] `dist\M3M_RadCal.exe` exists and is < 400 MB
- [ ] Double-click `dist\M3M_RadCal.exe` — GUI opens within 30 s
- [ ] No console window appears
- [ ] GUI title shows "m3m-radcal — Multispectral Calibration"
- [ ] "Browse" buttons open native folder-picker dialogs
- [ ] Load a flight folder — image count and band list populate
- [ ] Step 1 — click "Draw Panel ROIs": a matplotlib window opens for each panel image, left-click to place vertices around the white panel, press **Enter** to confirm; `_roi.json` sidecars appear next to the panel TIFFs
- [ ] Step 2 — Calibrate: progress streams live into the log box; `_REFL.TIF` files appear in the output directory
- [ ] Export tab: convert calibrated folder to uint16 — `_REFL.TIF` files appear in the uint16 output directory
- [ ] Generate QA Report: PDF is created in the calibrated output directory with reflectance histograms and panel correction summary
- [ ] Close the GUI — process exits cleanly (no orphan Python processes)

### Clean Windows machine (no Python installed)

Test on a second PC or a Windows VM with no Python, no exiftool, no GDAL.

- [ ] Copy `dist\M3M_RadCal.exe` to the clean machine
- [ ] Double-click — no "missing DLL" or "missing Python" error
- [ ] GUI opens within 30 s (first launch may be slower — temp extraction)
- [ ] Run full calibration on a 10-image test set
- [ ] Verify output reflectance values are in physically plausible range:
  - NIR: 0.10 – 0.70 (varies with vegetation density; dense canopy ~0.5, sparse/mixed ~0.15–0.30)
  - Red: 0.03 – 0.15 for vegetated areas
  - Bare soil: 0.10 – 0.35 across all bands
  - Check the QA report Page 4 before/after chart: DLS2-only values should cluster near zero; panel-corrected should spread across the full reflectance range

### Installer (if built)

- [ ] `M3M_RadCal_Setup_v0.1.0.exe` runs without UAC errors
- [ ] Installs to `C:\Program Files\M3M_RadCal\` by default
- [ ] Start Menu shortcut appears under "M3M RadCal"
- [ ] Desktop shortcut appears (if option selected)
- [ ] Launch from Start Menu — GUI opens
- [ ] Uninstaller removes all files

## Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| `FileNotFoundError: exiftool` | exiftool.exe not bundled | Verify `exiftool.exe` is in project root before building |
| `ImportError: rasterio._shim` | Missing hidden import | Add to `hiddenimports` in `m3m_radcal.spec` |
| GUI opens then immediately closes | Exception at startup | Temporarily set `console=True` in spec to see error |
| `GDAL_DATA not found` | rasterio.libs DLLs not collected | Check `rasterio_binaries` population in spec |
| "Windows protected your PC" | Missing code signing | Click More Info → Run Anyway; normal for unsigned apps |
| Blank white GUI | Gradio templates not collected | Verify `collect_all('gradio')` ran and datas include templates |

## Size expectations

| Component | Approximate contribution |
|---|---|
| Python runtime | ~15 MB |
| rasterio + GDAL DLLs | ~80–100 MB |
| Gradio (frontend + backend) | ~40–60 MB |
| matplotlib + numpy | ~30–40 MB |
| fpdf2, PIL, other deps | ~10 MB |
| m3m_radcal source | < 1 MB |
| exiftool.exe | ~5 MB |
| **Total** | **~200–250 MB** |

If the exe exceeds 400 MB, something is being double-collected. Run
`pyinstaller m3m_radcal.spec --clean` with `debug=True` to inspect.
