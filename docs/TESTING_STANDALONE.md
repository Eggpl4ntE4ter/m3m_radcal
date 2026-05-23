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
- [ ] Run calibration on 5–10 test images — `_REFL.TIF` files appear in output
- [ ] Export tab: convert calibrated folder to uint16 — `_REFL_uint16.TIF` files appear
- [ ] QA tab (if present): generates a PDF report without errors
- [ ] Close the GUI — process exits cleanly (no orphan Python processes)

### Clean Windows machine (no Python installed)

Test on a second PC or a Windows VM with no Python, no exiftool, no GDAL.

- [ ] Copy `dist\M3M_RadCal.exe` to the clean machine
- [ ] Double-click — no "missing DLL" or "missing Python" error
- [ ] GUI opens within 30 s (first launch may be slower — temp extraction)
- [ ] Run full calibration on a 10-image test set
- [ ] Verify output reflectance values are in expected range:
  - NIR: 0.4 – 0.7 for green vegetation
  - Red: 0.05 – 0.15 for green vegetation
  - Bare soil: 0.20 – 0.35 across all bands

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
