@echo off
rem Integrate remote changes then push. Use when push was rejected (non-fast-forward).
cd /d "%~dp0..\.."
echo Repo: %CD%
echo === pull (merge remote, no editor) ===
git pull --no-rebase --no-edit origin main
echo === push ===
git push origin main
echo.
echo If you see CONFLICT above, tell Claude and DO NOT close.
pause
