@echo off
REM Double-click to start AI-AI Checker on Windows.
REM First run: sets up a private Python environment in this folder (1-2 minutes).
REM Later runs: starts in a few seconds. Close this window to stop the app.

cd /d "%~dp0"
title AI-AI Checker
echo === AI-AI Checker ===

set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=py -3"
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo Python 3.10 or newer is needed and wasn't found.
  echo Opening the download page. Install Python - tick "Add python.exe to PATH" -
  echo then double-click this file again.
  start "" "https://www.python.org/downloads/"
  pause
  exit /b 1
)

if not exist ".venv\.installed" (
  echo First-time setup: installing what the app needs - 1-2 minutes...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Could not create the environment.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
  if errorlevel 1 (
    echo.
    echo Setup failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
  echo done> ".venv\.installed"
)

echo Starting... your browser will open at http://localhost:8501
echo Leave this window open while you use the app. Close it to stop.
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
pause
