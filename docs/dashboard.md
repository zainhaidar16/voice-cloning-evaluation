# Testing interface
- Open the deployed Streamlit application. Local launchers are optional.
- Select German (Thorsten-Voice) or English (AlephTTS), then Load selected dataset. Both are public CC0 self-donated sources bundled as small input samples; no checkbox, sign-in or token is needed.
- Select the model(s), load any missing Qwen checkpoint, select 5–30-second reference lengths and run the test.
- New audio, objective scores, timing and CSV export appear inline. No archived results or previous experiment history are shown.
- English 10/30-second references are nested; 5/15/20 use independently selected full utterances. No causal comparison between unmatched speakers.
- Research source integrity and documented-use checks are automatic. The hosted app loads only the bundled, checksum-verified public input samples; browser sessions are isolated. No arbitrary audio uploads or third-party synthesis APIs.
