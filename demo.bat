@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" "main.py" --demo
) else (
  echo Run install.ps1 first.
  pause
)
