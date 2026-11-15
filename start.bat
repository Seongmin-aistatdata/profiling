@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || goto folder_error
if not exist ".venv\Scripts\pythonw.exe" goto python_error
if not exist "main.py" goto source_error
start "" /d "%CD%" "%CD%\.venv\Scripts\pythonw.exe" "%CD%\main.py" %*
set "launch_result=%errorlevel%"
if not "%launch_result%"=="0" (
  echo Failed to launch the app. Check the project folder and logs.
  pause
)
exit /b %launch_result%

:python_error
echo Project Python is missing. Run install.ps1 from this project folder.
goto launch_error

:source_error
echo main.py is missing from the project folder.
goto launch_error

:folder_error
echo Cannot open the project folder "%~dp0".
pause
exit /b 1

:launch_error
pause
exit /b 1
