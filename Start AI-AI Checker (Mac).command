#!/bin/bash
# Double-click to start AI-AI Checker on a Mac.
# First run: sets up a private Python environment in this folder (1-2 minutes).
# Later runs: starts in a few seconds. Close this window to stop the app.

cd "$(dirname "$0")" || exit 1
echo "=== AI-AI Checker ==="

PY=""
for cand in python3 /usr/local/bin/python3 /opt/homebrew/bin/python3 /Library/Frameworks/Python.framework/Versions/Current/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done

if [ -z "$PY" ]; then
  echo
  echo "Python 3.10 or newer is needed and wasn't found."
  echo "Opening the download page. Install Python, then double-click this file again."
  open "https://www.python.org/downloads/"
  read -r -p "Press Enter to close..."
  exit 1
fi

if [ ! -x ".venv/bin/python" ] || [ ! -f ".venv/.installed" ]; then
  echo "First-time setup: installing what the app needs (1-2 minutes)..."
  "$PY" -m venv .venv || { echo "Could not create the environment."; read -r -p "Press Enter to close..."; exit 1; }
  .venv/bin/python -m pip install --upgrade pip --quiet
  if .venv/bin/python -m pip install -r requirements.txt --quiet; then
    touch .venv/.installed
  else
    echo; echo "Setup failed. Check your internet connection and try again."
    read -r -p "Press Enter to close..."; exit 1
  fi
fi

echo "Starting... your browser will open at http://localhost:8501"
echo "Leave this window open while you use the app. Close it (or press Ctrl+C) to stop."
(sleep 4; open "http://localhost:8501") &
.venv/bin/python -m streamlit run app.py --server.headless true --server.port 8501
