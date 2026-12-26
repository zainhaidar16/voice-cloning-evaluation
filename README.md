# Voice Cloning Lab

University of Vienna, Practical Course 1. A clean research testing interface: select authorized English or German recordings, models, reference lengths from 5 to 30 seconds; run a real test, listen to the output, inspect measured similarity, word/character error and runtime. No earlier experiments, demonstration scores, private audio, or model weights are committed. The source samples are original public recordings.

## Start the testing application

Use the deployed Streamlit page for dataset/model downloads and tests. Each web session is separate. The free host may be too small for full-sized models; actual runtime failures are reported, not invented scores.

Select German (Thorsten-Voice) or English (AlephTTS), press **Load selected dataset**, select models and length, and run a test. Each dataset contains 32 actual original donor recordings (24 reference, 8 independent evaluation) from a pinned, publicly downloadable Hugging Face source. No account login needed. The source samples are bundled in the repo to avoid network loading or full dataset memory spikes. All original files were converted to mono 24 kHz PCM16 without synthesis; source and converted hashes are recorded. The English speaker's age is not published; the source explicitly states that the speaker recorded and donated the voice for speech-model training/research under CC0. Label any synthesized output as AI-generated.

Hosted tests load the bundled, previously verified CC0 original speech samples into the isolated session. No private audio, credentials or previous measurements are committed. The app renders only the current session's test results. CPU worker tests stop at the host's available memory limit or timeout; a failed test cannot produce a score. The model runtime is installed on the server when requested.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests verify logic and consent gates; they do not represent measured cloning performance. See AI_USAGE.md for disclosure and docs/reproduction.md for protocol.

[AI] This research implementation requires student review and explanation before submission. [/AI]

## Record your own voice

In **Sample source**, choose **Record my voice**, then German or English. Record complete reference utterances in a quiet room with the same microphone and distance. Enter the exact spoken transcript and select **Use my recording**, which confirms you are an adult using your own voice for this session's research. Also record at least one separate evaluation sentence using the **Independent evaluation** option. Reference and evaluation clips must be independent; evaluation recordings are not fed into the cloning prompt.

Choose 5, 10, 15, 20 or 30 seconds. The app displays the measured prepared file length and estimated active speech, and checks whether whole reference utterances can meet each selected duration within ±0.3 seconds. Record additional complete clips or retry a clip if a target is unavailable. The 10/30-second conditions remain primary. The normal model setup and genuine run pipeline then generate audio and calculate the same evaluation metrics. The session keeps recordings separate from public datasets; **Clear my recordings for this language** removes session recordings and related runs. Microphone recording does not enable any external hosted API or remove model runtime restrictions.

[AI] Microphone functionality was implemented with ChatGPT based on the P1 recording/evaluation requirements. [/AI]
