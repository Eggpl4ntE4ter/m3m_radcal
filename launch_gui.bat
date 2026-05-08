@echo off
python -m m3m_radcal.gui
if errorlevel 1 (
    echo.
    echo Failed to launch. Make sure m3m-radcal is installed:
    echo   pip install -e .
    echo.
    pause
)
