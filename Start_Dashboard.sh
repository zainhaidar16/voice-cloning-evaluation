#!/usr/bin/env bash
# [AI] ChatGPT-created local launcher.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv-dashboard/bin/python ]; then
  python3 -m venv .venv-dashboard
  .venv-dashboard/bin/python -m pip install -e '.[dashboard]'
fi
exec .venv-dashboard/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1
