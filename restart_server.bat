@echo off
title Restart the Dental AI server
echo Stopping the running server...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do taskkill /F /PID %%p >nul 2>&1
timeout /t 2 /nobreak >nul
set "VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\dental_app_server.vbs"
if exist "%VBS%" (
  wscript "%VBS%"
  echo Done. The server is starting again in the background.
  echo Wait about one minute, then open the app and press F5.
) else (
  echo Autostart is not installed, so the server opens in a new window.
  start "" "%~dp0start_app.bat"
)
echo.
pause
