# Voice Cloning Lab

University of Vienna, Practical Course 1. A clean research testing interface: select authorized English or German recordings, models, reference lengths from 5 to 30 seconds; run a real test, listen to the output, inspect measured similarity, word/character error and runtime. No earlier experiments, demonstration scores, raw audio, or model weights are committed.

## Start the testing application

Use the deployed Streamlit page for dataset/model downloads and tests. Each web session is separate. The free host may be too small for full-sized models; actual runtime failures are reported, not invented scores.

Windows: install Python 3.12, then double-click Start_Dashboard.bat. macOS/Linux: run Start_Dashboard.sh. The first launch installs local dependencies. If upgrading an existing dashboard-only environment, run the dependency install again:

```powershell
.\.venv-dashboard\Scripts\python.exe -m pip install -e ".[dashboard,qwen,evaluation]" pyarrow huggingface_hub
```

Open http://127.0.0.1:8501. Select the data source: German (Thorsten-Voice) or English (Voice Cloning is Style Transfer). Press **Load selected dataset**. German uses the pinned previously measured original public corpus; English uses two previously reviewed adult speakers and the original recordings only. The English Hugging Face dataset is gated: use your existing approved account's read token only if your local Hugging Face session is not signed in; the app does not write it to disk. Select a model (Qwen 0.6B or 1.7B can be installed from the UI), click **Load selected model(s)** if necessary, choose lengths and click **Run test**. Results and playback appear inline. CPU inference needs the appropriate memory and time. Other adapters are available when their compatible local checkpoints and dependencies are configured.

Hosted tests download the original approved research files directly from Hugging Face into the isolated session. No audio, manifests, keys or previous measurements are committed. The app renders only the current session's test results. CPU worker tests stop at the host's available memory limit or timeout; a failed test cannot produce a score. The local launcher is optional.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests verify logic and consent gates; they do not represent measured cloning performance. See AI_USAGE.md for disclosure and docs/reproduction.md for protocol.

[AI] This research implementation requires student review and explanation before submission. [/AI]
