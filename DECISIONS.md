[AI]
# Decisions
1. Prefer latest supervisor agreement (ElevenLabs IVC, Qwen3-TTS Base, Voxtral TTS, XTTS-v2) over Milestone 1 provisional list. Keep Voxtral blocked by upstream missing reference encoder; do not substitute preset.
2. No cloned person audio unless documented explicit adult voice-cloning research consent, license permission and separate provider consent for upload. No paid calls in this work.
3. Use synthetic non-speech signals exclusively for implementation tests, without inference or quality measurements; label fake text explicitly.
4. Choose nested whole utterances based on estimated above-threshold duration, ±0.3 seconds; report file and active duration separately. Don't crop utterances or hide model truncation. No percentage phoneme coverage until denominator defined. 
5. Use default 10/30-second conditions; no longer conditions until effective reference handling supported and documented. XTTS cap explicitly 30 file seconds; active vs file duration can limit comparison.
6. Use independent same-speaker heldout recordings for WavLM score, future same/different control and human naturalness calibration. Keep metric absent on error rather than fictional number.
7. CPU-only core built without GPU/torch; model families must have isolated environments. Pin revisions and settings. API adapter tests are mocked. 
8. Save only code and nonidentifying implementation measurement logs. No personal data, consent records, model weights, secrets or licensing assumption.
[/AI]
