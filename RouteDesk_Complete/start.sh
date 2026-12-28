#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
if [ ! -f models/classifier.joblib ]; then echo "Missing trained model"; exit 1; fi
echo 'Open http://127.0.0.1:8000'
exec python -m uvicorn app:app --host 127.0.0.1 --port 8000
