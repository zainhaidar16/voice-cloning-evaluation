[AI]
# Progress checkpoint — 26 December 2026
## Completed and actually verified
- Core package, CLI, safe manifests, integrity checks, whole-utterance nested reference selection, preprocessing, linguistic feature extraction interface, metrics, adapter modules and gate orchestration.
- 46 offline unit tests passed (including mocked adapter APIs). Test output: results/logs/unit_tests.txt.
- Real CPU pipeline smoke with 12 synthetic non-speech sine-tone fixtures; four 24 kHz references of exactly 10 and 30 seconds; 20 blocked adapter requests (no consent/API/GPU or Voxtral capability); zero preprocessing failures. Exact measured timing/peak RSS in results/metrics/smoke_summary.json; CPU sampling unreliable for these very short runs. No cloned audio and no quality performance.
- JiWER 4.0 cross-check of three WER arithmetic examples agreed. Initial phonemizer 3.3 check found missing eSpeak. Resolved by installing phonemizer 3.4.0 with portable eSpeak NG loader 0.2.4 and spaCy 3.8.21 plus both small language models 3.8.0. Actual written test sentence checks succeeded: EN 44 words, 43 predicted IPA phones, 123 pairs; DE 42 words, 36 phones, 129 pairs. POS counts saved in results/logs/linguistic_backend_check.json. These are counts from authored text, not acoustic or cloning measurements.
- Matched test texts, configuration, architecture, reproduction and learning documents. No plots created from blocked-only rows.

## Outstanding
- Acquire documented voice-cloning research consent, license permission and independent heldout recordings for at least 2 speakers per language. Review actual transcripts and near-duplicates.
- Verify GPU/infrastructure; install and pin model families one at a time; authorize ElevenLabs cost/voice count and upload if selected.
- Actual Qwen, XTTS and hosted model runs, real WER/CER, heldout WavLM similarity calibration and human listening; German UTMOS deliberately NA.
- Phoneme inventory denominator and manual linguistic adjudication; fixed-length high/low coverage conditions and natural controls not implemented.
- Voxtral public checkpoint missing reference encoder; await genuinely supported permitted option.
- Private repository publication pending GitHub authentication. ZIP + local Git bundle available as durable checkpoint. No public repo, no credentials or private audio committed.

All work performed by ChatGPT under the user's instruction; student review remains required.
## Streamlit extension
Added local dashboard pages Experiment, Results, Data & method, System check, supporting model+duration selection, real run orchestration, metrics, audio playback and CSV/JSON downloads. Five durations now available, with model-specific capability gates. Actual speech experiments remain blocked pending permission and model setup.

## Local runtime and source-audit follow-up
On 26 December, all three open local checkpoints were downloaded and initialized. The app now displays source-data audit counts; 64 real source files passed hash and split validation, but remain gated pending contextual voice authorization. See docs/local_pilot_readiness.md and the separate system-check runtime log. No human voice cloning or quality measurements; ElevenLabs deferred.
[/AI]

[AI]
## Genuine German pilot started — 26 December 2026
The donor's direct voice-donation statement resolved the German local-use authorization gap. See docs/german_pilot.md. Qwen 0.6B generated 25/25 German outputs and completed first-pass WavLM/Whisper scores; other models running. English matched recording permission/coverage and German naturalness remain outstanding. Prior readiness statements above describe the earlier state; current numeric results supersede them. No hosted calls and no release of donor or cloned audio.
[/AI]

[AI]
## German pilot finished
75/75 generated, 75/75 similarity and WER/CER measurements, exact output hashes verified. Final summary: Qwen 0.6B mean cosine 0.9569, WER 0.95%; Qwen 1.7B mean cosine 0.9562, WER 0.48%; XTTS mean cosine 0.9493, WER 4.29%. All run histories registered in the local Streamlit app; revised portable Results charts use only verified numeric rows. English data access and native-listener naturalness remain outstanding; no cloud provider calls. No claim that phase 4 full bilingual study is complete. See docs/german_pilot.md.
[/AI]

[AI]
## Milestone 4 expansion started
Exact authorized German source reconstruction verified using 10-second hash and all five original durations. Chatterbox V3 and VoxCPM2 local adapters and pinned weights staged. Two high/low phoneme-diversity conditions prepared per active duration from matched German source; 160 candidate clips, same microphone. Blinded listener plan and empty ratings ready. English gated dataset authorization approved, sign-in still required. Models and score jobs ongoing. 54 automated tests passed; genuine results separate from planned tasks. See docs/expanded_pilot.md.
[/AI]

[AI]
## 10-second active-speech content result
Completed and scored 10/10 clips (high vs low phonemic diversity). High: cosine 0.959917, WER 0%; low: cosine 0.955690, WER 4.76%. One pair only, not a population conclusion. English speaker 050 reference and held-out splits verified and genuine generation initiated; 001 reserved replication. Chatterbox 5/5 scored at 5s only, paused due high runtime and overgeneration (128.57% WER). Longer content trial paused after >3 minutes first clip, bounded follow-up separately. Draft Word/PDF report saved in Library. [/AI]
[AI] English Qwen0.6B first pilot: 25/25 scored, mean cosine 0.882943, WER 2.73%, mean generation 9.50s. Stored 18 authorized original English clips of two anonymous speakers in private workspace, matched primary 10/30. VoxCPM2 initial import failed due Torch JIT removal; compatible runtime retry pending. Human listener ratings NA. [/AI]
[AI] Bounded 30-second active-speech content run completed all 10 scores. Both groups WER 0%, low group higher cosine/faster generation; two high group outputs had ~79–82% low-energy samples. No general direction of content effect. [/AI]
[AI] VoxCPM2 produced six real scored outputs: four at 5 seconds and one each at 10/15 seconds, average cosine 0.959846 and 0% measured WER. 20s OOM, 30 skipped. 131 scored outputs cumulative. English remaining original model replicates underway. [/AI]
[AI] English XTTS-v2 25/25 scored, 0.842220 mean cosine, 1.82% WER, 5.63s mean generation. Remaining Qwen 1.7B original model and second-speaker Qwen 0.6B replication underway. [/AI]
[AI] English primary donor 050 now all three original models 75/75 measured. Qwen1.7B cosine 0.880475, WER 1.36%, mean 11.52s. 181 total scored experiment outputs. Second speaker 001 Qwen 0.6B replication started. [/AI]
