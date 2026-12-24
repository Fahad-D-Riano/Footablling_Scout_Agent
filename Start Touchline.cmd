@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Set up the Python environment first. See README.md for instructions.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -I -X utf8 -m streamlit run streamlit_app.py %*
if errorlevel 1 pause
