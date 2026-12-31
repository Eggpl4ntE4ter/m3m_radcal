# Testing the Standalone Executable

Run through this checklist before uploading a release build.

## Pre-release checklist

### Build machine (your development PC)

- [ ] `build_exe.bat` completed without errors
- [ ] `dist\M3M_RadCal.exe` exists and is < 400 MB
- [ ] Double-click `dist\M3M_RadCal.exe` — GUI opens within 30 s
- [ ] No console window appears
- [ ] The app opens in its own window, not the browser. The window title shows "M3M RadCal" and the page heading "Mavic 3M calibration"
- [ ] "Browse" buttons open native folder-picker dialogs
- [ ] Choose a flight folder: step 1 turns green and shows the number of photos
- [ ] Choose both panel folders: step 2 says how many photos still need an outline
- [ ] A folder path too long for its box is shown in full on two or more lines, without scrollbars
- [ ] Outline the panel: photos with a visible marker are outlined without a window
- [ ] Outline the panel with "Draw by hand" ticked: a window opens **in front of the app window** for the first photo; click corners, close the shape, press **Enter**; later bands open with the outline in place; `_roi.json` files appear beside the photos
- [ ] In the app window, the drawing window has the keyboard: for a later band, Enter accepts the outline without clicking first
- [ ] Check flight: swapping the two panel folders is reported as an error
- [ ] Calibrate: progress counts up **in the same window** (a second app window must not open); `_REFL.TIF` files appear in the folder for the chosen format (both folders with "Both")
- [ ] Maximise the window: the three steps sit side by side and fill it. On a screen wider than 1920 px there must be no empty bands at the sides. At the starting size they are stacked and fill the width
- [ ] Stop: ends the run within a few seconds
- [ ] Close and reopen: folders and panel values are remembered
- [ ] Convert older results: a calibrated folder gets a `_webodm` copy
- [ ] Generate QA Report: PDF is created in the calibrated output directory. It has 5 pages (summary, panel, spatial consistency, temporal consistency, reflectance values) and none is empty for a full flight
- [ ] Quit during a calibration: it refuses and the calibration carries on
- [ ] Quit when idle: `M3M_RadCal.exe` disappears from Task Manager within a few seconds 
- [ ] Close the window when idle: the app closes and `M3M_RadCal.exe` disappears from Task Manager
- [ ] Close the window during a calibration: it asks first. Cancel keeps the run going; OK stops it and closes the app once the photos in progress are finished
- [ ] Copy a result folder path from the window with Ctrl+C
- [ ] On a computer without WebView2 (or with `pywebview` left out of the build): the app opens in the browser instead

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
  - Check the QA report's page 5: the band means and the plant values should fall in these ranges

### Installer (if built)

- [ ] `M3M_RadCal_Setup_v0.2.0.exe` runs without UAC errors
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
