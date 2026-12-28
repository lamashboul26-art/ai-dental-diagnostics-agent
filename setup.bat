@echo off
setlocal
cd /d "%~dp0"
title AI Dental Agent - Setup
echo ================================================
echo   AI Diagnostics Agent for Dentistry - Setup
echo   This installs everything. It can take 20-30 min.
echo ================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.12 from python.org and tick "Add python.exe to PATH".
  goto :fail
)

if not exist "C:\dv\Scripts\python.exe" (
  echo [1/3] Creating the Python environment in C:\dv ...
  python -m venv C:\dv
  if errorlevel 1 goto :fail
) else (
  echo [1/3] Python environment C:\dv already exists.
)

echo.
echo [2/3] Installing the Python packages ...
"C:\dv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"C:\dv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo [3/3] Downloading the model files from GitHub Releases ...
set "URL=https://github.com/lamashboul26-art/ai-dental-diagnostics-agent/releases/download/v1.0"
for %%M in (best.pt best_perio.pt best_dentex.pt best_bone.pt best_teeth.pt best_crack.pt best_wear.pt best_fc.pt sam2.1_t.pt) do (
  if exist "%%M" (
    echo   %%M is already here.
  ) else (
    echo   Downloading %%M ...
    curl -L --fail -o "%%M" "%URL%/%%M"
    if errorlevel 1 (
      if exist "%%M" del "%%M"
      goto :fail
    )
  )
)

echo.
echo ================================================
echo   Setup finished. Starting the app ...
echo ================================================
call start_app.bat
exit /b 0

:fail
echo.
echo ************************************************
echo   Setup stopped because of an error.
echo   Take a photo of this window. You can run
echo   setup.bat again: finished steps are skipped.
echo ************************************************
pause
exit /b 1
