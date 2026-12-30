@echo off
cd /d "%~dp0\..\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m tools.run_single
) else (
  python -m tools.run_single
)
if errorlevel 1 pause
