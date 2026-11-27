@echo off
setlocal
cd /d "%~dp0"
title Crop Disease AI

echo ==============================================
echo   Crop Disease AI - setup and start
echo ==============================================

rem ---- 1. Find Python -------------------------------------------------------
set "PYCMD="
py -3 --version >nul 2>&1 && set "PYCMD=py -3"
if not defined PYCMD (
    python --version >nul 2>&1 && set "PYCMD=python"
)
if not defined PYCMD (
    echo.
    echo [ERROR] Python was not found. Install Python 3.10-3.12 from https://www.python.org/downloads/
    echo         and tick "Add python.exe to PATH" during installation. Then run this file again.
    pause
    exit /b 1
)
echo Using: %PYCMD%
%PYCMD% --version

rem ---- 2. Create the virtual environment (first run only) -------------------
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Creating virtual environment in .venv ...
    %PYCMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment.
        pause
        exit /b 1
    )
)
set "VPY=.venv\Scripts\python.exe"

rem ---- 3. Install dependencies (first run only) -----------------------------
if not exist ".venv\.core_installed" (
    echo.
    echo Installing core dependencies - this needs internet and may take a few minutes ...
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Installing core dependencies failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
    echo ok> ".venv\.core_installed"
)

if not exist ".venv\.tf_checked" (
    echo.
    echo Installing TensorFlow for the disease-detection module - large download ...
    "%VPY%" -m pip install -r requirements-tensorflow.txt
    if errorlevel 1 (
        echo.
        echo [WARNING] TensorFlow could not be installed. The application will still start, but the
        echo           Disease Detection module will say it is unavailable. See README.md - Troubleshooting.
    )
    echo checked> ".venv\.tf_checked"
)

rem ---- 4. Start the application ---------------------------------------------
echo.
echo Starting the application at http://127.0.0.1:5000  (press Ctrl+C in this window to stop)
start "" /min cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:5000"
"%VPY%" app.py

echo.
echo The application has stopped.
pause
endlocal
