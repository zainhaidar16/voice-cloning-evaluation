[AI]
# Reproduce the workflow

## Independent environments
Core tested with Python 3.12.16; see `results/logs/environment.txt` for versions. Install the core first. Use one fresh environment per model family; do not assume all dependency versions can be installed together.

- Qwen: follow https://github.com/QwenLM/Qwen3-TTS, install its published `qwen-tts` package and compatible PyTorch. Start with 0.6B on GPU; CPU explicit trial only, no performance claim. Set immutable HF revision in config. The provided model code uses the Base model and ICL prompt with transcript (not x-vector-only).
- XTTS: follow https://github.com/idiap/coqui-ai-TTS and https://huggingface.co/coqui/XTTS-v2. Install maintained `coqui-tts` in separate environment with compatible PyTorch. Download official checkpoint into private directory, record exact commit and checksums; review Coqui noncommercial terms. Model cap fixed at 30 seconds; active 30s may exceed total 30s due to pauses, so that condition will be blocked instead of silently clipped. Use separately predeclared common-duration/file-length analysis if necessary.
- Voxtral: https://huggingface.co/mistralai/Voxtral-4B-TTS-2603 documents vLLM Omni >=0.18 and BF16 GPU >=16GB, but https://github.com/vllm-project/vllm-omni/blob/main/recipes/mistralai/Voxtral-TTS.md explicitly documents absent reference encoder in public checkpoint. No local reference-based cloning available through that route; do not substitute a preset voice or assume Ollama support. Vendor release or separately verified permitted route required.
- ElevenLabs: IVC endpoint and TTS endpoint (https://elevenlabs.io/docs/api-reference/voices/ivc/create, https://elevenlabs.io/docs/api-reference/text-to-speech/convert). Install `requests` and set API secret in environment (never log it). Verify plan, retention and deletion options, and limits. Model is eleven_multilingual_v2. Provide explicit approval for hosted and spending, provider-specific documented consent, model config `permit_hosted: true`, `approved_voice_count` and `approved_char_limit`, and CLI `--allow-hosted`. These local limits are necessary but do not estimate the vendor's credit charge. No retries for HTTP errors. If verification is required, stop; no bypass. Optional `delete_created_voice_after_run` must be explicitly approved. Default cleanup is manual; document voice IDs in private provider account rather than repository. 
- Linguistics: install `pip install -e '.[linguistics]'`, eSpeak NG OS package or approved library path and data directory (alternative: `pip install -e '[linguistics-portable]'` uses the reviewed espeakng-loader wheel), then `python -m spacy download en_core_web_sm` and `python -m spacy download de_core_news_sm`. Verified portable combination: phonemizer 3.4.0, espeakng-loader 0.2.4, spaCy 3.8.21, en_core_web_sm/de_core_news_sm both 3.8.0. Pin versions and language/dialect. Use `--no-extras` if unavailable; unavailable POS/phonemes remain null.
- Evaluators: install `pip install -e '.[evaluation]'` with suitable PyTorch, pin exact revisions of https://huggingface.co/openai/whisper-large-v3 and https://huggingface.co/microsoft/wavlm-base-plus-sv. Optional UTMOS22 requires reviewed local Torch Hub checkout with the documented `utmos22_strong` entry point, pinned revision and reviewed pretrained weights; do not execute arbitrary remote code. UTMOS integration is unvalidated, so its score stays null on failure. See https://github.com/sarulab-speech/UTMOS22 and https://github.com/tarepan/SpeechMOS. UTMOS is a proxy, not a human listening score. German deliberately returns NA without loading UTMOS. Default evaluators local-files-only; enable downloads explicitly only where permitted. Do not call hosted metric APIs.

## Private manifest
One JSON file within private directory, with all audio and permission evidence underneath that directory (relative paths only):
```json
{
 "schema_version": 1,
 "utterances": [
  {
   "uid": "pseudonymous-utterance-id",
   "dataset": "reviewed_dataset_identifier",
   "speaker_id": "pseudonymous-same-speaker-id",
   "language": "de",
   "split": "reference",
   "audio": "raw/speakerA/clip.wav",
   "transcript": "Actual verified transcript here.",
   "sha256": "<actual sha256>",
   "kind": "human",
   "source_url": "<documented source URL>",
   "license": "<actual license or permission>",
   "consent": {
     "adult": false,
     "research": false,
     "voice_cloning": false,
     "withdrawn": false,
     "license_allows_cloning": false,
     "evidence_file": "consent/signed-document.pdf",
     "evidence_sha256": "<actual sha256>",
     "authorized_hosted_providers": []
   }
  }
 ]
}
```
Defaults intentionally prevent execution. A boolean or file hash does not establish genuine consent. Verify the signed authorization, scope, withdrawal status and dataset license before setting declarations true. Store originals read-only, no public sharing. Include separate same-speaker independent evaluation recordings with `split: evaluation`. Human preparation and model/evaluation use each require a reviewed consent document. Compute file SHA-256 with `sha256sum path`. Validation refuses duplicate UIDs, exact audio reuse, exact normalized transcript overlap by language across reference/evaluation, non-relative paths and missing hashes. Manual transcript and near-duplicate/semantic leakage review is still required.

## Preparation
Run prepare at 24 kHz mono; boundary silence threshold -45 dBFS (10 ms frame RMS), internal pauses retained. Above-threshold duration is an *estimate*, not a speech-VAD ground truth. Report file length, estimated active duration and selected sum separately. Whole-utterance subsets default to nested selection (10s is exact prefix of 30s when feasible) by target active duration ±0.3s; use --independent only for a separately declared condition, and --utterance-count for fixed count. No partial utterance crop. Different silence quality/dialects can bias threshold; inspect and document. Clip fraction threshold 0.1% flagged and rejected; low-energy flagged but needs manual QC. No auto-level normalization or denoising.

Use matched DE/EN sentences in configs/test_sentences.json, with actual transcript matching checks against selected references. Preserve held-out natural waveforms for baseline same-speaker and different-speaker similarity, and natural ASR controls. Baseline calibration is a planned independent experiment, not completed by the current runner.

## Record format and interpretation
Each output row contains reference/speaker/model/target/actual durations, sentence, seed, status, failure stage, model settings and API/client or runtime version. Model load time, reference preprocessing/model conditioning time, generation time and generated output duration are separate. Wall-clock generation synchronizes local CUDA. Peak process RSS/CPU sampled every 50ms; tiny intervals may miss peaks or yield uninformative CPU readings. CUDA peak allocated bytes captured during generation only (not external GPU server memory or reservation). Hosted generation includes client/network/service time, not server compute. No aggregate speed claims across incomparable hardware. RTF = seconds of generation / seconds of output.

Results JSON and CSV are checkpointed after each sentence or blocked batch. Metrics may be absent, with errors; never substitute zero, and distinguish generated outputs with failed optional metrics from synthesis failure. `plot` only plots genuine generated rows with present metric; no figure on blocked-only runs. The current runner does not implement full human listening/randomization workflow, different-speaker baselines, acoustic forced alignment or fixed-duration high/low phoneme coverage selection. Those are specified for further systematic evaluation.

## Versions and sources
Reference documentation accessed 26 December 2026:
- Qwen API https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py
- XTTS code https://github.com/idiap/coqui-ai-TTS/blob/dev/TTS/tts/models/xtts.py and checkpoint https://huggingface.co/coqui/XTTS-v2/raw/main/config.json
- vLLM Omni Voxtral recipe above.
- ElevenLabs API references above.
- spaCy https://spacy.io/usage/models, phonemizer https://github.com/bootphon/phonemizer
- Whisper https://huggingface.co/openai/whisper-large-v3, WavLM https://huggingface.co/microsoft/wavlm-base-plus-sv.
- UTMOS22 https://github.com/sarulab-speech/UTMOS22; SpeechMOS Torch Hub wrapper https://github.com/tarepan/SpeechMOS.
[/AI]
