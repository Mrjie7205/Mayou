@echo off
setlocal
cd /d "%~dp0\..\.."
python tools\adb\long_run_watchdog.py --seconds 43200 --poll 10
exit /b %errorlevel%
