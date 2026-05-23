# M3M RadCal — Standalone Installation

**No Python installation required.**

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

1. Download `M3M_RadCal_Setup_v0.1.0.exe` from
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

This appears because the `.exe` is not digitally code-signed (signing
certificates cost ~$300/year). It does not mean the file is malicious.

- Click **More info** → **Run anyway**

If you're deploying to colleagues who cannot click through the warning, the
Inno Setup installer (`M3M_RadCal_Setup_v*.exe`) will bypass SmartScreen on
most corporate machines because it's recognised as an installer.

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

## Python users (pip install)

If you have Python 3.12+ and prefer a pip install:

```
pip install m3m-radcal
m3m-radcal gui
```

You will also need [exiftool](https://exiftool.org/) installed and on your PATH.
See the [project README](../README.md) for full setup instructions.
