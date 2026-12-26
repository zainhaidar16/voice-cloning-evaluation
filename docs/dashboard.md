[AI]
# Voice Cloning Lab — Streamlit application

## Start the application (Windows or macOS/Linux)

1. Extract the full repository. Windows users can double-click Start_Dashboard.bat (requires Python 3.12; installs the dashboard dependencies on first launch). Linux/macOS users can launch Start_Dashboard.sh. The equivalent manual terminal commands follow.
2. On Windows, use PowerShell:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dashboard]"
   .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
   ```
   On Linux/macOS:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -e '.[dashboard]'
   .venv/bin/python -m streamlit run streamlit_app.py
   ```
3. Open http://127.0.0.1:8501 on the same computer. It is local and private, not a published web service. Do not bind it to a public address or share the private dataset. Streamlit 1.69.0 is the tested version.

## What to do in the four sections

- **Experiment:** choose language, an authorized speaker group, one or more models, 5/10/15/20/30-second lengths, and the duration basis. Inspect the preflight matrix. A configured model is not a verified working runtime.
- **Results:** select a saved experiment and metric, compare measured model/duration values, see blocked/failed records, and listen to the original reference, independently recorded original speech and generated speech. Export the actual CSV/JSON; compare saved runs without combining different speakers or duration definitions.
- **Data & method:** inspect candidate corpus information, current manifest groups, authorization eligibility and definitions of the metrics.
- **System check:** run 12 non-speech tone fixtures, generate ten nested references (5,10,15,20,30 for each grouping), exercise 50 blocked adapter/ref combinations. This is engineering evidence only and cannot enter real experiment results.

## Add reviewed recordings, configure runtime

By default the app reads the git-ignored private/ directory. Alternatively create a private directory on the computer with the dataset and set P1_WORKSPACE to its path. Copy the reviewed manifest.json and the relative audio/evidence files into that directory. The private manifest pattern, hashes, transcript review, license and consent scope are described in reproduction.md. Do not use the test tones or alter consent booleans unless the real evidence genuinely authorizes that experiment.

Copy configs/pilot.json to private/runtime.json (or to your P1_WORKSPACE). Configure the same reviewed checkpoints, hardware, dependencies and versions used in the CLI. Keep the separate model environments described in reproduction.md; launch the dashboard within whichever model environment is installed (add the dashboard extra there). Select multiple models within a compatible environment; when dependencies conflict, run each in its own env, with the same P1_WORKSPACE and conditions, and compare the saved runs. No model checkpoints or dataset files are bundled. Do not put keys in JSON. The app does not set hosted authorization or budgets. Hosted mode stays disabled unless the owner independently sets P1_ALLOW_HOSTED=1, obtains permission and sets the explicit approved provider flags and budget in the private config and enables the run in the UI. The key must be in the environment. No public deployment.

Runs use unique private directories, each with its run metadata, configuration, selected sentences, references and raw results. A failed initialization, unsupported model/duration or missing metric remains visible. The current scientific runner uses a fixed seed and five prescribed sentences for one speaker/language per run; there is no batch conversion of unreviewed sources. The default UI uses file-duration conditions for provider caps; select estimated active speech for the original primary protocol. The 5/15/20-second conditions are exploratory and have measured results for the three main models. Qwen 0.6B/1.7B and XTTS allow an attempted 5–30s comparison but exact effective conditioning must be measured; ElevenLabs cannot accept 5s and enforces a ten-second minimum. XTTS has a 30-second file cap; if actual file length exceeds 30s due to pauses or tolerance, that condition is blocked, not clipped. Mistral public Voxtral remains explicitly blocked. Model-specific timing, GPU/RSS and optional evaluator errors are available in the results.

Metric labels contain their units, and raw WER/CER fractions are explicitly distinguished from the chart's percentages. WavLM cosine similarity is not a percentage of voice identity. UTMOS22 is English-only and not human rating. Human listening and same/different-speaker calibration remain required for a defensible systematic evaluation. Do not interpret descriptive averages with missing rows as controlled comparisons.

## Verification
- Run `python -m unittest discover -s tests -v` in the dashboard environment.
- 54 tests passed in the tested environment, including 46 original core checks. AppTest drives all four screens, changes model/duration filters, confirms missing data and hosted limits block actual execution, and runs an offline engineering check. Tests with constructed values are unit-test data in temporary directories only, never actual experimental results.
- The Streamlit HTTP health endpoint returned 200 locally. Browser screenshot verification was unavailable (the local Chromium binary was missing and browser download was blocked). Real synthesis requires consented speech and model runtime. The later local pilot includes 206 scored recordings; human listening ratings remain unavailable. No paid hosted API calls were made.

Sources: [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing), [Qwen model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base); further model and evaluator sources in reproduction.md.
[/AI]
