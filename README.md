# Voice Cloning Lab

University of Vienna, Practical Course 1. A clean research testing interface: select authorized English or German recordings, models, reference lengths from 5 to 30 seconds; run a real test, listen to the output, inspect measured similarity, word/character error and runtime. No earlier experiments, demonstration scores, raw audio, or model weights are committed.

## Start the testing application

Windows: install Python 3.12, then double-click Start_Dashboard.bat. macOS/Linux: run Start_Dashboard.sh. The first launch installs local dependencies. If upgrading an existing dashboard-only environment, run the dependency install again:

```powershell
.\.venv-dashboard\Scripts\python.exe -m pip install -e ".[dashboard,qwen,evaluation]" pyarrow huggingface_hub
```

Open http://127.0.0.1:8501. In the app, review the German donor permission links, check the permission box, then click **Set up dataset and model**. It finds the exact pinned source via SHA-256, downloads and verifies the Qwen 0.6B checkpoint, and prepares independent reference/evaluation recordings. The first test needs storage and memory for the model plus Whisper and WavLM; CPU is slower and compatibility is not guaranteed. Select German, Qwen 0.6B, and 10 seconds, then **Run test**. The output appears inline in the same page. Other models and English datasets require their verified local configurations (see docs/reproduction.md).

The hosted app is intentionally not permitted to process the private research recordings or inference workloads: use the same testing interface on a trusted local server. No audio, manifests, keys or prior measurements are committed. The app renders only the current session's test results; private run records remain on the local computer so research experiments can be reproduced. Set P1_LOCAL_TESTING=1 only on that trusted local server.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests verify logic and consent gates; they do not represent measured cloning performance. See AI_USAGE.md for disclosure and docs/reproduction.md for protocol.

[AI] This research implementation requires student review and explanation before submission. [/AI]
