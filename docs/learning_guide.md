[AI]
# Learning guide for the student

**Why use the same speaker for 10s and 30s?** If the 30s files came from different people, differences could be voice properties rather than amount of reference speech. The smaller reference is the prefix of the larger one. That gives a paired comparison. The remainder may add different content, so linguistic coverage is also recorded and should be isolated in a later controlled experiment.

**What is RMS?** Root mean square describes signal energy: sqrt(sum(x_i^2)/N). Converting to dBFS uses 20 log10(RMS). The algorithm classifies 10ms above -45 dBFS as active; it is not a robust speech detector. Trim only silence at edges to avoid changing the transcript and natural cadence. Keep original recordings immutable.

**Why convert to mono and resample?** A common 24kHz waveform makes input conditions comparable. Polyphase resampling filters the signal to reduce aliasing. Metric models expect 16kHz, so use separate resampled copies.

**How does subset selection work?** Turn durations into a 10-ms grid, use a dynamic-programming table of achievable sums up to target plus tolerance. Track chosen utterance IDs and optionally exact count. Choose nearest target and then verify exact duration. Add only whole utterances; if no subset fits, record failure instead of chopping words. Nested mode extends existing shorter subset. Note the energy threshold is a proxy, not phonetic segmentation.

**Why is a transcript necessary?** Qwen Base ICL uses reference speech and text conditioning; transcription errors can affect quality. XTTS computes conditioning and speaker embedding from audio. ElevenLabs creates a hosted voice ID. These are different mechanisms, so model comparisons compare systems, not identical architecture.

**What is WER?** Levenshtein edits between reference and recognized words: (substitutions + deletions + insertions) / number of reference words. Example: 'the cat sat' versus 'the dog sat' has WER 1/3. It may exceed 100% due to many insertions. German compounds, punctuation and recognition bias complicate comparisons.

**What is cosine similarity?** Given nonzero speaker embeddings a and b, dot(a,b)/(norm(a)*norm(b)); -1 to 1. It is not a probability that the speakers match. Use independent same-speaker controls and check different-speaker controls; comparing generated audio with model's actual conditioning segment alone would risk circular measurement.

**What is predicted MOS?** A model predicts human mean-opinion-score, but its training corpus and language bias can affect output. A real study uses blinded human listening and reports uncertainty; never equate automatic UTMOS with human naturalness.

**What is RTF?** Model generation wall time / output speech duration. 0.5 means output takes half its playback duration, 2 means twice. We log model loading and reference processing separately. A commercial service's network/service delay is not the same as local GPU time.

**Why no Voxtral result?** Public 4B TTS weights run preset voices, but official vLLM Omni recipe says they lack the encoder needed to convert our custom reference into conditioning. A preset voice does not answer our question. Do not present an Ollama preset as voice cloning.

**Why do the current numbers not show speech quality?** We actually tested deterministic tones and verified blocked requests. No authorized human recordings, GPU or paid API credit approval verified. Unit tests using mocks only validate interface contract, never neural behavior.

**How to defend this implementation?** Explain design choices, rerun smoke and tests, inspect failures, then verify permission, pin model revisions, install compatible runtimes one at time, run small supervised authorized pilots first. The scientific question remains open.
[/AI]
