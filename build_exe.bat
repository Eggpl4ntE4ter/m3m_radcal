@echo off
setlocal enabledelayedexpansion

echo ========================================
echo  Building M3M RadCal Standalone .exe
echo ========================================
echo.

REM ---- Check Python ----------------------------------------------------------
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.12+ and re-run.
    pause & exit /b 1
)
for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Python %PYVER% found.
echo.

REM ---- Install build dependencies -------------------------------------------
echo Installing build dependencies...
pip install --upgrade pyinstaller pyinstaller-hooks-contrib pillow opencv-contrib-python -e .
if errorlevel 1 (
    echo ERROR: pip install failed.
    pause & exit /b 1
)
echo.

REM ---- Generate icon (if icon.ico is missing or create_icon.py changed) ------
if not exist icon.ico (
    echo Generating icon.ico...
    python create_icon.py
    if errorlevel 1 (
        echo WARNING: icon generation failed - build will use PyInstaller default icon.
        echo          Install Pillow manually: pip install pillow
    )
) else (
    echo icon.ico already present - skipping icon generation.
)
echo.

REM ---- Download exiftool (if not already present) ---------------------------
if not exist exiftool_files (
    if exist exiftool.exe (
        echo ERROR: exiftool.exe is present but exiftool_files\ is missing.
        echo        Delete exiftool.exe and re-run so both are extracted together.
        pause & exit /b 1
    )
)
if not exist exiftool.exe (
    echo Downloading exiftool 13.58...
    curl -L --progress-bar "https://exiftool.org/exiftool-13.58_64.zip" -o exiftool_dl.zip
    if errorlevel 1 (
        echo ERROR: Could not download exiftool. Check internet connection.
        echo        Alternatively, download manually from https://exiftool.org/
        echo        and place exiftool.exe in this directory.
        pause & exit /b 1
    )

    echo Extracting exiftool...
    tar -xf exiftool_dl.zip
    del exiftool_dl.zip

    REM exiftool ships as exiftool-k.exe to discourage drag-and-drop use.
    REM Parentheses in filenames inside if-blocks break CMD parser, so no parens here.
    ren "exiftool(-k).exe" exiftool.exe 2>nul
    if not exist exiftool.exe (
        echo ERROR: exiftool.exe not found after extraction.
        echo        Contents of current directory:
        dir /b *.exe
        pause & exit /b 1
    )
    echo exiftool.exe ready.
) else (
    echo exiftool.exe already present - skipping download.
)
echo.

REM ---- Build -----------------------------------------------------------------
echo Building standalone executable with PyInstaller...
echo This typically takes 3-8 minutes on first build.
echo.
pyinstaller m3m_radcal.spec --clean --noconfirm

if errorlevel 1 (
    echo.
    echo ========================================
    echo  BUILD FAILED
    echo ========================================
    echo.
    echo Common causes:
    echo   1. Missing hidden import - add to m3m_radcal.spec hiddenimports list
    echo   2. DLL not found       - run: python -c "import rasterio" to check
    echo   3. Gradio version mismatch - update collect_all in spec
    echo.
    pause & exit /b 1
)

echo.
echo ========================================
echo  BUILD COMPLETE
echo ========================================
echo.
echo Executable: dist\M3M_RadCal.exe
set EXEPATH=dist\M3M_RadCal.exe
for %%f in (%EXEPATH%) do (
    set /a SIZE_MB=%%~zf / 1048576
    echo File size : !SIZE_MB! MB
)
echo.
echo Next steps:
echo   1. Test locally:       dist\M3M_RadCal.exe
echo   2. Test on clean VM:   see docs\TESTING_STANDALONE.md
echo   3. Build installer:    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
echo   4. Create release:     see docs\RELEASE_PROCESS.md
echo.
pause
