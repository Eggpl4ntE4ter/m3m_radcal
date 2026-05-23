# Creating a Release

## Prerequisites

- A clean build machine (the machine that ran `pip install -e .`)
- Inno Setup 6 installed (for the installer; skip if shipping `.exe` only)
- Git repository up to date with `main`

---

## Step 1 — Bump the version

Update the version string in two places:

```
pyproject.toml          version = "0.1.1"
src/m3m_radcal/__init__.py   _VERSION = "0.1.1"  (if present)
installer.iss           #define AppVersion "0.1.1"
```

Commit:

```
git add pyproject.toml src/m3m_radcal/__init__.py installer.iss
git commit -m "Bump version to 0.1.1"
git push origin main
```

---

## Step 2 — Run the test suite

```
pytest
```

All tests must pass. Fix any failures before continuing.

---

## Step 3 — Build the standalone executable

```
build_exe.bat
```

The script will:
- Install/upgrade PyInstaller and hooks
- Download exiftool (if not present)
- Generate `icon.ico` (if not present)
- Build `dist\M3M_RadCal.exe`

Check the reported file size is between 150–400 MB.

---

## Step 4 — Test the executable

Follow the checklist in [`docs/TESTING_STANDALONE.md`](TESTING_STANDALONE.md).

Minimum: test on your build machine **and** on one machine without Python.

---

## Step 5 — Build the installer (optional)

```
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
```

Output: `installer_output\M3M_RadCal_Setup_v0.1.1.exe`

---

## Step 6 — Create the GitHub Release

1. Go to <https://github.com/Eggpl4ntE4ter/m3m_radcal/releases/new>
2. **Tag**: `v0.1.1`  (creates tag on `main` at the current commit)
3. **Title**: `M3M RadCal v0.1.1`
4. **Description**: paste release notes (key changes, bug fixes)
5. **Attach files**:
   - `dist\M3M_RadCal.exe` — portable executable
   - `installer_output\M3M_RadCal_Setup_v0.1.1.exe` — installer (if built)
6. Check **Set as latest release**
7. Click **Publish release**

Share the release URL with colleagues:
`https://github.com/Eggpl4ntE4ter/m3m_radcal/releases/latest`

---

## Step 7 — Post-release

- Verify the download link works in a private browser window
- Test the installer on a second machine
- Close any GitHub Issues that are resolved by the release

---

## Notes on code signing

The executable will trigger Windows SmartScreen on first run because it is not
signed with a code-signing certificate. For internal distribution to colleagues
this is acceptable — they click **More info → Run anyway**.

For broader distribution, a certificate from DigiCert or Sectigo costs
~$300–500/year and eliminates the SmartScreen warning. It also prevents some
corporate antivirus products from blocking the exe.

If you ever add CI/CD (GitHub Actions), the build workflow can sign automatically
using a certificate stored as a GitHub secret.
