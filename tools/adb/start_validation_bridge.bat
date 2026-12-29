@echo off
cd /d "%~dp0\..\.."
python tools\run_validation_bridge.py --target V1-5
pause
