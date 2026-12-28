@echo off
title Start the app automatically with Windows (run once)
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "VBS=%STARTUP%\dental_app_server.vbs"
echo Set s = CreateObject("WScript.Shell") > "%VBS%"
echo s.Run "cmd /c cd /d ""%~dp0"" && C:\dv\Scripts\python.exe -m uvicorn server:app --host 0.0.0.0 --port 8000", 0, False >> "%VBS%"
echo.
echo Done. From now on the server starts by itself when Windows starts (no window).
echo Restart the computer once, then open the installed app or http://localhost:8000
pause
