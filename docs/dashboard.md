# Testing interface
- Open the deployed Streamlit application. Local launchers are optional.
- Select German (Thorsten-Voice) or English (Voice Cloning is Style Transfer), then Load selected dataset. These previously reviewed sources need no repeated permission checkbox. The English source is gated by Hugging Face; an approved account's read token may be needed on first download. Tokens are not written to project files.
- Select the model(s), load any missing Qwen checkpoint, select 5–30-second reference lengths and run the test.
- New audio, objective scores, timing and CSV export appear inline. No archived results or previous experiment history are shown.
- English 10/30-second references are nested; 5/15/20 use independently selected full utterances. No causal comparison between unmatched speakers.
- Research source integrity and documented-use checks are automatic. The hosted app loads only the reviewed datasets directly from their original sources; browser sessions are isolated, and English access uses a requesting user’s Hugging Face token. No arbitrary audio uploads or third-party synthesis APIs.
