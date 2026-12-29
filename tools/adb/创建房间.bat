@echo off
setlocal
cd /d "%~dp0\..\.."
python tools\adb\create_host_room.py %*
exit /b %errorlevel%
