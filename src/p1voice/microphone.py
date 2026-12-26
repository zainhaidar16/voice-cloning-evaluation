# ==== AI-generated (ChatGPT, prompt: "Add microphone recording as a sample source following the P1 recording and held-out evaluation protocol") ====
"""Session-local, self-recorded references and independent evaluation recordings."""
from __future__ import annotations
import json
import hashlib
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .audio import load_audio, resample, trim, quality
from .manifest import load_manifest, norm_text, sha256_file, authorize
from .references import select_whole

DATASET = "microphone-self"
SPEAKER = "my-voice"
MAX_BYTES = 16 * 1024 * 1024
ATTESTATION = ("I am an adult recording my own voice and agree to its use for "
               "this session's voice-cloning research and evaluation on the app server. "
               "No third-party voice-cloning API upload is authorized.")
ROOT=Path(__file__).resolve().parents[2]

def _rows(ws):
    path=ws/"manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))["utterances"] if path.is_file() else []

def _commit_manifest(ws, rows):
    p=ws/"manifest.json"
    if not rows:
        p.unlink(missing_ok=True)
        return
    tmp=ws/"manifest.microphone.pending.json"
    try:
        tmp.write_text(json.dumps({"schema_version":1,"utterances":rows},ensure_ascii=False,indent=2),encoding="utf-8")
        load_manifest(tmp)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)

def add_recording(ws: Path, language: str, split: str, wav: bytes, transcript: str,
                  conditions: str, *, self_attested: bool) -> dict:
    if self_attested is not True:
        raise ValueError("Confirm that this is your own adult voice.")
    if language not in {"de","en"} or split not in {"reference","evaluation"}:
        raise ValueError("Choose a supported language and recording purpose.")
    transcript=transcript.strip()
    if not norm_text(transcript) or len(transcript)>4000:
        raise ValueError("Enter the words you actually spoke.")
    if not isinstance(wav,bytes) or not 44<=len(wav)<=MAX_BYTES or wav[:4]!=b"RIFF" or wav[8:12]!=b"WAVE":
        raise ValueError("Record a valid WAV clip, no larger than 16 MB.")
    rows=_rows(ws)
    digest=hashlib.sha256(wav).hexdigest()
    if any(r["sha256"]==digest for r in rows):
        raise ValueError("This exact recording has already been saved.")
    test_texts={norm_text(s["text"]) for s in json.loads((ROOT/"configs/test_sentences.json").read_text())["sentences"] if s["language"]==language}
    if split=="reference" and norm_text(transcript) in test_texts:
        raise ValueError("Use different text for the reference than the evaluation sentences.")
    if any(r["dataset"]==DATASET and r["language"]==language and r["split"]!=split and norm_text(r["transcript"])==norm_text(transcript) for r in rows):
        raise ValueError("Reference and independent evaluation text must differ.")
    uid="mic-"+uuid.uuid4().hex
    directory=ws/"microphone"/language/uid
    directory.mkdir(parents=True,mode=0o700)
    path=directory/"original.wav"
    evidence=directory/"self-consent.json"
    try:
        path.write_bytes(wav)
        raw=load_audio(path)
        if not 1<=raw.duration<=120 or not 8000<=raw.sr<=96000:
            raise ValueError("Record between 1 and 120 seconds at a normal speech sample rate.")
        rawqc=quality(raw)
        clean=trim(resample(raw,24000),-45)
        qc=quality(clean)
        if "clipping" in rawqc["qc_flags"]:
            raise ValueError("Recording is clipping. Move away from the microphone and retry.")
        if qc["above_threshold_s"]<.5 or qc["silence_fraction"]>.7:
            raise ValueError("Too little audible speech. Record again in a quiet room.")
        evidence.write_text(json.dumps({"attestation":ATTESTATION,"confirmed_at_utc":datetime.now(timezone.utc).isoformat(),
                            "recording_conditions":conditions.strip()[:500] or "Not specified",
                            "device":"Browser-selected microphone","raw_qc":rawqc,"processed_qc":qc,
                            "language":language,"split":split},ensure_ascii=False,indent=2),encoding="utf-8")
        row={"uid":uid,"dataset":DATASET,"speaker_id":SPEAKER,"language":language,"split":split,
             "audio":path.relative_to(ws).as_posix(),"transcript":transcript,"sha256":digest,
             "source_url":"browser-microphone:self-recorded","license":"Self-authorized private P1 research only",
             "kind":"human","consent":{"adult":True,"research":True,"voice_cloning":True,"withdrawn":False,
             "license_allows_cloning":True,"evidence_file":evidence.relative_to(ws).as_posix(),
             "evidence_sha256":sha256_file(evidence),"authorized_hosted_providers":[]}}
        _commit_manifest(ws,rows+[row])
        return {"uid":uid,"split":split,"raw_s":raw.duration,"file_s":clean.duration,
                "active_s":qc["above_threshold_s"],"sample_rate":raw.sr}
    except Exception:
        shutil.rmtree(directory,ignore_errors=True)
        raise

def microphone_clips(ws, language):
    manifest=ws/"manifest.json"
    if not manifest.is_file():return []
    entries=[]
    for r in load_manifest(manifest):
        if r.dataset!=DATASET or r.language!=language:continue
        authorize(r,provider="local_preparation",hosted=False,permit_hosted=False,base=ws)
        meta=json.loads((ws/r.consent["evidence_file"]).read_text(encoding="utf-8"))
        entries.append({"uid":r.uid,"split":r.split,"transcript":r.transcript,"file_s":meta["processed_qc"]["duration_s"],
                        "active_s":meta["processed_qc"]["above_threshold_s"],"path":r.audio})
    return entries

def duration_readiness(clips, targets, basis, seed=42):
    """Use the production selector and its 0.3-second whole-utterance tolerance."""
    key="active_s" if basis=="active" else "file_s"
    items={c["uid"]:c[key] for c in clips if c["split"]=="reference"}
    previous=[]; output={}
    for target in sorted(set(targets)):
        prefix=sum(items[u] for u in previous)
        try:
            chosen=previous+select_whole([(u,d) for u,d in items.items() if u not in previous],
                                        target-prefix,.3,seed)
            total=sum(items[u] for u in chosen)
            if abs(total-target)>.3+1e-9:raise ValueError("Duration outside tolerance")
            previous=chosen;output[target]=total
        except ValueError:
            output[target]=None
    return output

def clear_recordings(ws, language):
    """Remove only microphone audio and associated experiment results for this language."""
    if language not in {"de","en"}:raise ValueError("Unknown language")
    rows=_rows(ws)
    keep=[r for r in rows if not (r["dataset"]==DATASET and r["language"]==language)]
    _commit_manifest(ws,keep)
    shutil.rmtree(ws/"microphone"/language,ignore_errors=True)
    for run in (ws/"runs").glob("*/run.json"):
        try:meta=json.loads(run.read_text(encoding="utf-8"))
        except (OSError,ValueError):continue
        if meta.get("dataset")==DATASET and meta.get("language")==language:
            shutil.rmtree(run.parent)
# ==== End AI-generated ====
