# Voice Cloning Lab

University of Vienna, Practical Course 1. A clean research testing interface: select authorized English or German recordings, models, reference lengths from 5 to 30 seconds; run a real test, listen to the output, inspect measured similarity, word/character error and runtime. No earlier experiments, demonstration scores, raw audio, or model weights are committed.

## Start the testing application

Use the deployed Streamlit page for dataset/model downloads and tests. Each web session is separate. The free host may be too small for full-sized models; actual runtime failures are reported, not invented scores.

Windows: install Python 3.12, then double-click Start_Dashboard.bat. macOS/Linux: run Start_Dashboard.sh. The first launch installs local dependencies. If upgrading an existing dashboard-only environment, run the dependency install again:

```powershell
.\.venv-dashboard\Scripts\python.exe -m pip install -e ".[dashboard,qwen,evaluation]" pyarrow huggingface_hub
```

Open http://127.0.0.1:8501. Select German (Thorsten-Voice) or English (AlephTTS), press **Load selected dataset**, select models and length, and run a test. Each dataset contains 32 actual original donor recordings (24 reference, 8 independent evaluation) from a pinned, publicly downloadable Hugging Face source. No account login needed. The source samples are bundled in the repo to avoid network loading or full dataset memory spikes. All original files were converted to mono 24 kHz PCM16 without synthesis; source and converted hashes are recorded. The English speaker's age is not published; the source explicitly states that the speaker recorded and donated the voice for speech-model training/research under CC0. Label any synthesized output as AI-generated.

Hosted tests load the bundled, previously verified CC0 original speech samples into the isolated session. No audio, manifests, keys or previous measurements are committed. The app renders only the current session's test results. CPU worker tests stop at the host's available memory limit or timeout; a failed test cannot produce a score. The local launcher is optional.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests verify logic and consent gates; they do not represent measured cloning performance. See AI_USAGE.md for disclosure and docs/reproduction.md for protocol.

[AI] This research implementation requires student review and explanation before submission. [/AI]
