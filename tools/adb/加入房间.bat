@echo off
setlocal
cd /d "%~dp0\..\.."
python tools\adb\join_room.py %*
exit /b %errorlevel%
