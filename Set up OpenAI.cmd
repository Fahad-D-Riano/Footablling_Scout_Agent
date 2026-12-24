@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Install the Touchline environment first. See README.md.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0openai_key.py"
set "result=%errorlevel%"
pause
exit /b %result%
