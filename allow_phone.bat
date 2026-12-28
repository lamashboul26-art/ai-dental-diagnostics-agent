@echo off
title Allow phone access (run once)
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -Command "Start-Process '%~f0' -Verb RunAs"
  exit /b
)
netsh advfirewall firewall delete rule name="Dental App 8000" >nul 2>&1
netsh advfirewall firewall add rule name="Dental App 8000" dir=in action=allow protocol=TCP localport=8000 remoteip=LocalSubnet profile=any
echo.
echo Done. The phone can now open the app on the same Wi-Fi.
pause
