@echo off
setlocal
cd /d "%~dp0\..\.."
python tools\adb\clean_lobby.py %*
exit /b %errorlevel%
