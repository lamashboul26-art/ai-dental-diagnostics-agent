@echo off
title AI Dental Diagnostics Agent
cd /d "%~dp0"
echo Starting the app. Keep this window open while you use it.
echo.
echo On this computer open: http://localhost:8000
echo On a phone (same Wi-Fi) open: http://THE-ADDRESS-BELOW:8000
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do echo     address:%%a
echo.
C:\dv\Scripts\python.exe -m pip install -q segno
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8000"
C:\dv\Scripts\python.exe -m uvicorn server:app --host 0.0.0.0 --port 8000
echo.
echo The server stopped. Press any key to close.
pause >nul
