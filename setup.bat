@echo off
setlocal
cd /d "%~dp0"
title AI Dental Agent - Setup
echo ================================================
echo   AI Diagnostics Agent for Dentistry - Setup
echo   Installs everything. The first time takes 20-30 min.
echo   Keep this window open until it says "Setup finished".
echo ================================================
echo.

rem ---------- 1. Python 3.12 ----------
set "PY="
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto :have_python
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3.12"
if defined PY goto :have_python
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY goto :have_python

echo [1/5] Python 3.12 was not found. Downloading and installing it ...
curl -L --fail -o "%TEMP%\python-3.12.8-amd64.exe" "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe"
if errorlevel 1 goto :fail
"%TEMP%\python-3.12.8-amd64.exe" /passive InstallAllUsers=0 PrependPath=1 Include_launcher=1
if errorlevel 1 goto :fail
if not exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" goto :fail
set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"

:have_python
echo [1/5] Python 3.12 is ready.

rem ---------- 2. Microsoft Visual C++ Redistributable (needed by PyTorch) ----------
if exist "%SystemRoot%\System32\vcruntime140_1.dll" if exist "%SystemRoot%\System32\msvcp140.dll" goto :have_vc
echo.
echo [2/5] Installing Microsoft Visual C++ Redistributable (Windows may ask "Yes") ...
curl -L --fail -o "%TEMP%\vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
if errorlevel 1 goto :fail
"%TEMP%\vc_redist.x64.exe" /install /passive /norestart
:have_vc
echo [2/5] Visual C++ Redistributable is ready.

rem ---------- 3. Python environment ----------
echo.
if exist "C:\dv\Scripts\python.exe" goto :have_env
echo [3/5] Creating the Python environment in C:\dv ...
%PY% -m venv C:\dv
if errorlevel 1 goto :fail
:have_env
echo [3/5] Python environment C:\dv is ready.

rem ---------- 4. Packages ----------
echo.
echo [4/5] Installing the Python packages (the longest step) ...
"C:\dv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"C:\dv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

rem ---------- 5. Model files ----------
echo.
echo [5/5] Downloading the model files from GitHub Releases ...
set "URL=https://github.com/lamashboul26-art/ai-dental-diagnostics-agent/releases/download/v1.0"
set "MODELFAIL="
for %%M in (best.pt best_perio.pt best_dentex.pt best_bone.pt best_teeth.pt best_crack.pt best_wear.pt best_fc.pt sam2.1_t.pt) do call :getmodel %%M
if defined MODELFAIL goto :fail

echo.
echo ================================================
echo   Setup finished. Starting the app ...
echo   The browser opens by itself. The first start can
echo   take 1-3 minutes: if the page does not load, wait
echo   and press Refresh.
echo ================================================
call start_app.bat
exit /b 0

:getmodel
if exist "%~1" (
  echo   %~1 is already here.
  exit /b 0
)
echo   Downloading %~1 ...
curl -L --fail -o "%~1" "%URL%/%~1"
if errorlevel 1 (
  if exist "%~1" del "%~1"
  set "MODELFAIL=1"
  exit /b 1
)
exit /b 0

:fail
echo.
echo ************************************************
echo   Setup stopped because of an error.
echo   Check the internet connection and run setup.bat
echo   again: finished steps are skipped.
echo ************************************************
pause
exit /b 1
