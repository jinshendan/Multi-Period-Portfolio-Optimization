#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "python3.11 not found. Please install Python 3.11.9 first."
  exit 1
fi

PY_VER="$(python3.11 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
if [[ "$PY_VER" != "3.11.9" ]]; then
  echo "Expected Python 3.11.9, got ${PY_VER}."
  exit 1
fi

python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Ready: source .venv/bin/activate"

