# Creating a Release

## Prerequisites

- A clean build machine (the machine that ran `pip install -e .`)
- Inno Setup 6 installed (for the installer; skip if shipping `.exe` only)
- Git repository up to date with `main`

---

`X.Y.Z` stands for the new version, e.g. `0.2.0`.

---

## Step 1 — Bump the version

Update the version string in two places:

```
pyproject.toml          version = "X.Y.Z"
installer.iss           #define AppVersion "X.Y.Z"
```

Commit:

```
git add pyproject.toml installer.iss
git commit -m "Bump version to X.Y.Z"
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

Output: `installer_output\M3M_RadCal_Setup_vX.Y.Z.exe`

---

## Step 6 — Create the GitHub Release

1. Go to <https://github.com/Eggpl4ntE4ter/m3m_radcal/releases/new>
2. **Tag**: `vX.Y.Z`  (creates tag on `main` at the current commit)
3. **Title**: `M3M RadCal vX.Y.Z`
4. **Description**: paste release notes (key changes, bug fixes)
5. **Attach files**:
   - `dist\M3M_RadCal.exe` — portable executable
   - `installer_output\M3M_RadCal_Setup_vX.Y.Z.exe` — installer (if built)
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

For broader distribution, consider signing it with a code-signing certificate.

If you ever add CI/CD (GitHub Actions), the build workflow can sign automatically
using a certificate stored as a GitHub secret.
