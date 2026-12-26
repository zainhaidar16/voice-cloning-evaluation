#!/usr/bin/env bash
# [AI] ChatGPT-created local launcher.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv-dashboard/bin/python ]; then
  python3 -m venv .venv-dashboard
fi
if ! .venv-dashboard/bin/python -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ['streamlit','qwen_tts','torch','transformers','pyarrow','huggingface_hub']) else 1)"; then
  .venv-dashboard/bin/python -m pip install -e '.[dashboard,qwen,evaluation]' pyarrow huggingface_hub
fi
export P1_LOCAL_TESTING=1
exec .venv-dashboard/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1
