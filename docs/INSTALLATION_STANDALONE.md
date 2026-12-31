# M3M RadCal — Standalone Installation

**No Python installation required.**

No release has been published on GitHub yet. Until one is, get the files from whoever
built them, or build them with `build_exe.bat` (see the [README](../README.md)).

---

## Option 1: Portable Executable (recommended for quick use)

1. Download `M3M_RadCal.exe` from
   [GitHub Releases](https://github.com/Eggpl4ntE4ter/m3m_radcal/releases)
2. Save to any folder, e.g. `C:\Tools\M3M_RadCal\`
3. Double-click `M3M_RadCal.exe` to launch
4. First launch may take 10–20 seconds while dependencies are unpacked to a
   temporary folder. Subsequent launches are faster.

To remove: delete the `.exe` file. Nothing is written to the registry.

---

## Option 2: Installer (recommended for regular use)

1. Download `M3M_RadCal_Setup_v0.2.0.exe` from
   [GitHub Releases](https://github.com/Eggpl4ntE4ter/m3m_radcal/releases)
2. Run the installer. It may request administrator privileges to write to
   `C:\Program Files\`.
3. Follow the wizard. A Start Menu shortcut and optional desktop shortcut
   are created automatically.
4. Launch from the Start Menu → M3M RadCal, or from the desktop shortcut.

To remove: Windows Settings → Apps → M3M RadCal → Uninstall,
or use the Start Menu uninstaller.

---

## System Requirements

| Requirement | Minimum |
|---|---|
| Windows version | Windows 10 (build 17763, Oct 2018) or Windows 11 |
| Architecture | 64-bit only |
| RAM | 8 GB (16 GB recommended for flights > 200 images) |
| Disk (application) | 500 MB free |
| Disk (flight data) | ~2–5 GB per 200-image flight (raw + calibrated) |
| Internet | Not required after installation |

---

## Troubleshooting

**"Windows protected your PC" SmartScreen warning**

This appears because the `.exe` is not digitally code-signed.

- Click **More info** → **Run anyway**

The installer is not signed either, so it can show the same warning.

**Application does not start**

1. Right-click the `.exe` → **Run as administrator** to rule out write-permission
   issues with the temp extraction folder.
2. Check `%TEMP%` for a `_MEIxxxxxx` folder — if a stale extraction exists from
   a crashed previous run, delete it.
3. Open Windows Event Viewer → Windows Logs → Application for crash details.

**"GDAL not found" or rasterio errors**

The executable bundles its own GDAL DLLs. If you see GDAL errors:

- Ensure the `.exe` is not inside a folder path that contains Unicode or
  special characters.
- Try running from `C:\M3M_RadCal\M3M_RadCal.exe` (short ASCII path).

**Slow on first launch (> 30 seconds)**

Normal on the first run — the exe is unpacking ~200 MB of dependencies to
`%TEMP%`. If it hangs permanently, check antivirus software is not scanning
every extracted file in real-time. Add an exclusion for `%TEMP%\_MEI*`.

---

## Quick start workflow

The application opens in its own window, or in your browser if Microsoft Edge WebView2 is not installed:

Each numbered step shows whether it is done and what it still needs.

1. **Flight photos**: choose the flight folder. "Panel + sun sensor" is recommended for most flights.

2. **Reflectance panel**: choose the folder with the panel photos from before the flight and the one from after it. Each should have four `.TIF` files (one per band: G, R, RE, NIR).

3. **Outline the panel**: click "Outline the panel", in the same step. The panel is found by its printed marker. If a window opens instead, click each corner of the panel's calibrated surface, then the first corner again, then press Enter. Each other band opens with that outline already placed; press Enter if it fits. Saved outlines are reused.

4. **Check flight**: fix anything marked with a red cross.

5. **Calibrate**: under "Save photos as", choose "UInt16, for WebODM" (WebODM in Docker also reads Float32), "Float32, for analysis in other software", or "Both". The upload folder is shown when it finishes.

6. **Quality report** — written automatically when "Write a quality report" is ticked. The PDF is saved in your output folder containing:
   - A summary of all checks and what to do about them
   - The panel before and after the flight
   - Whether overlapping photos agree
   - Whether the flight drifted over time
   - Reflectance values per band, and plants compared with other ground

7. **Sort for WebODM** — run `sort_for_odmt.bat` (not part of this repository; copy it from a previous flight) to separate NIR/RE/R images from Green images into separate folders before uploading to WebODM.

---

## Python users (pip install)

The package is not on PyPI. With Python 3.12+, install it from GitHub:

```
pip install "m3m-radcal[aruco] @ git+https://github.com/Eggpl4ntE4ter/m3m_radcal"
m3m-radcal gui
```

You will also need [exiftool](https://exiftool.org/) installed and on your PATH.
See the [project README](../README.md) for full setup instructions.
