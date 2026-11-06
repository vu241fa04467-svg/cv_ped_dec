#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Installing dependencies (first run only)..."
pip install -r requirements.txt
echo
echo "Starting Pedestrian Detection server..."
echo "Open http://127.0.0.1:5000 in your browser."
python app.py
