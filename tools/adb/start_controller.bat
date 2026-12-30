@echo off
rem Read-only standalone diagnostics. For the full panel use start_single.bat.
cd /d "%~dp0\..\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m tools.adb.controller %*
) else (
  python -m tools.adb.controller %*
)
pause
