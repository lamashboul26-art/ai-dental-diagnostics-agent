@echo off
setlocal
cd /d "%~dp0"
title AI Dental Agent - Setup
echo ================================================
echo   AI Diagnostics Agent for Dentistry - Setup
echo   Installs everything by itself. The first time takes 20-30 min.
echo   Keep this window open until it says "Setup finished".
echo ================================================
echo.

rem ---------- 1. Python 3.12 ----------
call :find_python
if defined PY goto :have_python
echo [1/5] Python 3.12 is not installed. Installing it now ...
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
call :find_python
if defined PY goto :have_python
echo.
echo   Python could not be installed automatically.
echo   The Python 3.12.8 page opens now:
echo     1. Scroll to "Files" and click "Windows installer (64-bit)".
echo     2. Tick "Add python.exe to PATH" and click Install Now.
echo     3. Run setup.bat again.
start "" "https://www.python.org/downloads/release/python-3128/"
goto :stop
:have_python
echo [1/5] Python 3.12 is ready.

rem ---------- 2. Microsoft Visual C++ Redistributable (PyTorch needs it) ----------
if exist "%SystemRoot%\System32\vcruntime140_1.dll" goto :have_vc
echo [2/5] Installing Microsoft Visual C++ Redistributable (Windows may ask "Yes") ...
winget install -e --id Microsoft.VCRedist.2015+.x64 --accept-package-agreements --accept-source-agreements
if exist "%SystemRoot%\System32\vcruntime140_1.dll" goto :have_vc
echo.
echo   Visual C++ could not be installed automatically.
echo   The Microsoft download starts now in your browser:
echo     1. Open vc_redist.x64.exe and click Install.
echo     2. Run setup.bat again.
start "" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
goto :stop
:have_vc
echo [2/5] Visual C++ Redistributable is ready.

rem ---------- 3. Python environment ----------
if exist "C:\dv\Scripts\python.exe" goto :have_env
echo [3/5] Creating the Python environment in C:\dv ...
%PY% -m venv C:\dv
if errorlevel 1 goto :error
:have_env
echo [3/5] Python environment is ready.

rem ---------- 4. Packages ----------
echo [4/5] Installing the Python packages (the longest step) ...
"C:\dv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
"C:\dv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error

rem ---------- 5. Model files ----------
echo [5/5] Getting the model files from GitHub Releases ...
"C:\dv\Scripts\python.exe" get_models.py
if errorlevel 1 goto :error

echo.
echo ================================================
echo   Setup finished. Starting the app ...
echo   The first start can take 1-3 minutes: if the page
echo   does not load, wait and press Refresh.
echo ================================================
call start_app.bat
exit /b 0

:find_python
set "PY="
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python" & exit /b 0
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3.12" & exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
exit /b 0

:error
echo.
echo   Setup stopped because of an error (see above).
echo   Check the internet connection and run setup.bat again.
:stop
echo.
pause
exit /b 1
