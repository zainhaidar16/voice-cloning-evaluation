[AI]
# Voice cloning: recording requirements and evaluation
**Practical Course 1, University of Vienna · Milestones 3–4 implementation and measured pilot**

This repository is an experimental pipeline, not a finished scientific evaluation. It prepares authorized reference audio, estimates linguistic coverage, exposes selected model adapters, evaluates output and logs separate timing boundaries. The public Voxtral checkpoint does not provide the reference encoder needed for cloning; its adapter explicitly stops.

## Start here: verified CPU workflow
On Python 3.10–3.12, with NumPy, SciPy and psutil installed:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
p1voice hardware
p1voice smoke /tmp/p1-smoke
```
Or without changing the existing environment:
```bash
PYTHONPATH=src python -m p1voice.cli smoke /tmp/p1-smoke
PYTHONPATH=src python -m unittest discover -s tests -v
```
The smoke command generates **non-speech** tones with known timing. It checks resampling, silence trimming, nested reference selection, integrity, authorization failure before any provider call, and CSV/JSON logging. It does not evaluate speaker likeness, intelligibility or naturalness. The test log distinguishes mocked provider calls from executed CPU code.

See `docs/reproduction.md` for the real experiment gates, `docs/architecture.md` for component explanation, `docs/learning_guide.md` for supervisor preparation and `AI_USAGE.md` for disclosure. `results/metrics/` contains the real pilot measurements alongside clearly labelled engineering-smoke measurements.

## Streamlit research dashboard
On Windows, install Python 3.12 and double-click Start_Dashboard.bat, or run these commands from PowerShell:
```powershell
py -3.12 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -e ".[dashboard]"
.\.venv-dashboard\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```
On macOS/Linux, install the dashboard extra and launch:
```bash
pip install -e '.[dashboard]'
streamlit run streamlit_app.py
```
Open http://127.0.0.1:8501. Choose English/German, models, reference lengths from 5/10/15/20/30 seconds, and actual file or active speech. Saved results, audio playback, charts and exports use only verified runner records. See docs/dashboard.md. The Results tab includes all 206 measured records. Original and cloned audio, checkpoint weights and private authorization manifests are intentionally excluded; live synthesis and playback require a locally configured authorized dataset and model runtime. The speaker selector stays disabled until such a manifest is present. The separate engineering check uses non-speech fixtures only.

## Reproduce or extend the measured pilot
Create a private manifest directory following `docs/reproduction.md`; use consented, licensed data only. Do not copy personal audio or consent records into the repository.
```bash
p1voice validate /private/p1/manifest.json
p1voice prepare /private/p1/manifest.json /private/p1/refs --durations 10 30
p1voice run /private/p1/manifest.json /private/p1/refs/references.json configs/pilot.json configs/test_sentences.json /private/p1/results
p1voice plot /private/p1/results/pilot.json /private/p1/figures
```
The default configuration stops without pinned checkpoints, permissions or GPU. For a real run create a private config with verified immutable model revisions, suitable device and license review. No hosted runs are enabled by default, and the CLI flag is not an authorization substitute. User must explicitly approve upload, paid usage, and voice count and character budgets before enabling them. 
## Measured status (26 December 2026)
- Audio conversion, integrity, nested 10s/30s selection, sample provenance and structured outputs exercised with non-speech fixtures.
- POS and phonemizer/eSpeak optional backends executed on all 10 authored test sentences with spaCy 3.8.21 + language models 3.8.0 and phonemizer 3.4.0/eSpeak NG loader 0.2.4. Coverage counts are predictions from text, not ground-truth acoustic realizations. See results/logs/linguistic_backend_check.json.
- Qwen3-TTS Base 0.6B and 1.7B and XTTS-v2 completed full 75-record German and 75-record English duration pilots. Qwen 0.6B completed 25 more English recordings and 20 matched German content recordings. Chatterbox (5) and VoxCPM2 (6) were measured partially; remaining conditions were not completed due to runtime and memory limits. ElevenLabs remains deferred.
- Voxtral 4B TTS public preset voice support is not cloning. The adapter returns a capability blocker. Ollama support for this cloning model is not verified.
- All 206 measured generated recordings have objective scores, with 54 automated software tests passed. See the numeric archives under results/metrics and docs/expanded_pilot.md. Human listener naturalness remains unavailable; no fabricated ratings or causal language claims.
- No license granted for distribution of this private research code; third-party models and datasets retain their own licenses.
[/AI]
