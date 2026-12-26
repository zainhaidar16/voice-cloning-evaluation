# ==== AI-generated (ChatGPT; user prompt: "Then build the streamlit application. Give user option to select models, time to test the model like 5 10 15 20 and 30s. Display the results. The accuracy or other techniques we are using to compare the cloned voive with its original voice.") ====
"""Private research dashboard controller. Uses the existing real CLI workflow."""
from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .manifest import GateError, authorize, load_manifest, require_path, sha256_file
from .models import adapter_for
from .references import prepare
from .runner import run, save_results, validate_reference

ROOT = Path(__file__).resolve().parents[2]
DURATIONS = (5, 10, 15, 20, 30)
MODEL_LABELS = {
    "elevenlabs": "ElevenLabs Instant Voice Cloning",
    "qwen-0.6b": "Qwen3-TTS Base 0.6B",
    "qwen-0.6b-q4": "Qwen3-TTS 0.6B · 4-bit (speaker embedding)",
    "qwen-1.7b": "Qwen3-TTS Base 1.7B",
    "xtts": "XTTS-v2",
    "voxtral": "Mistral Voxtral 4B TTS",
    "chatterbox-v3": "Chatterbox Multilingual V3",
    "voxcpm2": "VoxCPM2",
}
METRICS = {
    "speaker_similarity": ("Speaker similarity", "Cosine similarity, −1 to 1; higher is closer. Not percentage identity."),
    "wer": ("Word error rate", "Whisper transcription vs. target text. Lower is better; insertions can make it exceed 100%."),
    "cer": ("Character error rate", "Character edits / reference characters. Lower is better."),
    "predicted_naturalness": ("Predicted naturalness", "UTMOS22 proxy, English only; German unavailable. Not human MOS."),
    "generation_s": ("Generation time (s)", "Local synchronized wall clock or hosted request wall time, not the same hardware benchmark."),
    "rtf": ("Real-time factor", "Generation time divided by output length. Below 1 is faster than real time."),
}

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def workspace() -> Path:
    return Path(os.environ.get("P1_WORKSPACE", str(ROOT / "private"))).expanduser().resolve()

def inventory(path: Path) -> tuple[list, list[dict]]:
    rows = load_manifest(path)
    groups = defaultdict(list)
    for row in rows:
        groups[(row.dataset, row.speaker_id, row.language)].append(row)
    result = []
    for (dataset, speaker, lang), entries in sorted(groups.items()):
        errors = []
        for r in entries:
            try:
                authorize(r, provider="local_preparation", hosted=False, permit_hosted=False, base=path.parent)
            except GateError as e:
                errors.append(str(e))
        ref = sum(x.split == "reference" for x in entries)
        held = sum(x.split == "evaluation" for x in entries)
        result.append(dict(dataset=dataset, speaker_id=speaker, language=lang,
                           reference_clips=ref, heldout_clips=held, authorized=not errors and bool(ref and held),
                           reason="; ".join(sorted(set(errors))) or ("Reference or held-out clips missing" if not ref or not held else "")))
    return rows, result

def config_for(ws: Path) -> dict:
    cfg = read_json(ws / "runtime.json") if (ws / "runtime.json").is_file() else read_json(ROOT / "configs" / "pilot.json")
    if not isinstance(cfg.get("models"), dict) or not isinstance(cfg.get("evaluation"), dict):
        raise ValueError("runtime.json must contain models and evaluation mappings")
    return cfg

def hosted_enabled() -> bool:
    # Server owner must separately enable hosted processing after documenting consent and spend.
    return os.environ.get("P1_ALLOW_HOSTED") == "1"

def plan(models, durations, cfg, allow_hosted=False) -> list[dict]:
    out = []
    for model in models:
        if model not in MODEL_LABELS:
            raise ValueError("Unknown model")
        model_cfg = cfg["models"].get(model, {})
        adapter = adapter_for(model, model_cfg)
        for t in sorted(set(durations)):
            if t not in DURATIONS:
                raise ValueError("Undeclared duration")
            reason = ""
            if model == "voxtral":
                reason = "Public checkpoint has no reference encoder"
            elif t not in adapter.allowed_s:
                reason = "Below provider minimum (10 s)" if model == "elevenlabs" else "Unsupported reference duration"
            elif adapter.hosted and not (allow_hosted and hosted_enabled() and model_cfg.get("permit_hosted") is True):
                reason = "Hosted uploads and billing disabled"
            elif model.startswith("qwen") and not model_cfg.get("revision"):
                reason = "Pin a checkpoint revision in private runtime.json"
            elif model in ("chatterbox-v3","voxcpm2") and not all((model_cfg.get("checkpoint_dir"),model_cfg.get("revision"),model_cfg.get("checkpoint_sha256"))):
                reason = "Configure pinned local checkpoint and runtime"
            elif model == "xtts" and not all((model_cfg.get("checkpoint_dir"), model_cfg.get("revision"), model_cfg.get("noncommercial_license_reviewed") is True)):
                reason = "Local pinned checkpoint and reviewed license required"
            out.append(dict(model=model, target_s=t, condition="primary" if t in (10,30) else "exploratory",
                            status="Blocked" if reason else "Planned (runtime not yet verified)", reason=reason))
    return out

def execute(ws: Path, group: tuple[str, str, str], models: list[str], durations: list[int],
            basis: str, allow_hosted=False, progress: Callable[[str], None] = lambda _: None) -> Path:
    """One deterministic private run; original manifest remains untouched."""
    if basis not in ("file", "active") or not models or not durations:
        raise ValueError("Choose models, durations and a duration basis")
    path = ws / "manifest.json"
    rows, groups = inventory(path)
    selected = [r for r in rows if (r.dataset, r.speaker_id, r.language) == group]
    matching = [g for g in groups if (g["dataset"],g["speaker_id"],g["language"]) == group]
    if not matching or not matching[0]["authorized"]:
        raise GateError("Selected speaker needs verified authorization and independent held-out audio")
    cfg = config_for(ws)
    matrix = plan(models, durations, cfg, allow_hosted)
    selected_cfg = dict(cfg, models={m:cfg["models"].get(m,{}) for m in models})
    # Explicit hosted permission is passed to the existing runner, never set by the frontend.
    allow_hosted = bool(allow_hosted and hosted_enabled())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = ws / "runs" / run_id
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    metadata = dict(run_id=run_id, created_utc=datetime.now(timezone.utc).isoformat(),
                    dataset=group[0], speaker_id=group[1], language=group[2], models=models,
                    durations=sorted(set(durations)), duration_basis=basis, seed=cfg.get("seed",42),
                    primary_conditions=[10,30], experimental_conditions=[5,15,20],
                    manifest_sha256=sha256_file(path), status="preparing", plan=matrix)
    write_json(directory / "run.json", metadata)
    config_path = directory / "config.json"
    write_json(config_path, selected_cfg)
    sentences_path = ROOT / "configs" / "test_sentences.json"
    metadata["test_sentences_sha256"] = sha256_file(sentences_path)
    write_json(directory / "sentences.json", read_json(sentences_path))
    try:
        progress("Preparing nested, whole-utterance references")
        # For reviewed English recordings use the preselected full-utterance
        # reference sets; primary 10/30 are nested, other lengths independent.
        original_dir=ws/"datasets"/"en"/group[1]/f"english_refs_{group[1]}"
        if group[0]=="kzhou-voice-cloning-style-transfer" and basis=="file" and (original_dir/"references.json").is_file():
            source=read_json(original_dir/"references.json")
            refs={"schema_version":1,"references":[],"failures":[]}
            dest=directory/"references";dest.mkdir()
            for item in source["references"]:
                if item["target_s"] not in durations:continue
                q=require_path(original_dir,item["path"])
                if sha256_file(q)!=item["sha256"]:raise GateError("Stored English reference checksum mismatch")
                shutil.copyfile(q,dest/q.name);refs["references"].append(dict(item,path=q.name))
            refs["failures"]=[{"target_s":t,"detail":"No prepared reference for this duration"} for t in durations if not any(r["target_s"]==t for r in refs["references"])]
            write_json(dest/"references.json",refs)
        elif group[0]=="aleph-tts-public":
            # Pair 10/30 seconds; prepare other duration conditions independently
            # from whole utterances to avoid changing the spoken text by cropping.
            dest=directory/"references"
            primary=[d for d in durations if d in (10,30)]
            exploratory=[d for d in durations if d not in (10,30)]
            pieces=[]
            if primary:pieces.append(prepare(selected,dest,primary,seed=cfg.get("seed",42),manifest_base=path.parent,duration_basis=basis,extras=False,nested=True))
            if exploratory:pieces.append(prepare(selected,dest,exploratory,seed=cfg.get("seed",42),manifest_base=path.parent,duration_basis=basis,extras=False,nested=False))
            refs={"schema_version":1,"references":sorted([r for p in pieces for r in p["references"]],key=lambda r:r["target_s"]),"failures":[f for p in pieces for f in p["failures"]]}
            write_json(dest/"references.json",refs)
        else:
            refs = prepare(selected, directory / "references", list(durations), seed=cfg.get("seed",42),
                           manifest_base=path.parent, duration_basis=basis, extras=True)
        metadata["reference_count"] = len(refs["references"])
        metadata["preparation_failures"] = len(refs["failures"])
        write_json(directory / "run.json", metadata)
        if not refs["references"]:
            metadata["status"]="reference_preparation_blocked"
            write_json(directory / "run.json", metadata)
            return directory
        progress("Running selected models and evaluation metrics")
        metadata["status"]="running"
        write_json(directory / "run.json", metadata)
        # One run in this runtime. Separate model environments can execute separate runs.
        rows = run(path, directory / "references" / "references.json", config_path,
                   directory / "sentences.json", directory / "results", allow_hosted=allow_hosted)
        metadata["status"]="finished"
        metadata["generated_count"]=sum(r["status"]=="generated" for r in rows)
        metadata["blocked_count"]=sum(r["status"]=="blocked" for r in rows)
        metadata["failed_count"]=sum(r["status"] in ("failed","cleanup_failed") for r in rows)
    except Exception as e:
        metadata.update(status="failed",error_type=type(e).__name__,error=str(e).splitlines()[0][:240])
    write_json(directory / "run.json", metadata)
    return directory

def history(ws: Path) -> list[Path]:
    runs = ws / "runs"
    return sorted((p for p in runs.iterdir() if p.is_dir() and not p.is_symlink() and (p/"run.json").is_file()),reverse=True) if runs.is_dir() else []

def results(directory: Path) -> list[dict]:
    p=directory / "results" / "pilot.json"
    return read_json(p) if p.is_file() else []

def authorized_audio(ws: Path, directory: Path, row: dict) -> tuple[Path, Path, list]:
    """Only play hash-verified generated and original audio with current consent."""
    metadata=read_json(directory/"run.json")
    manifest=require_path(ws,metadata.get("manifest_relative","manifest.json"))
    if sha256_file(manifest)!=metadata["manifest_sha256"]:
        raise GateError("Manifest has changed; revalidate consent before playing previous recordings")
    rows=load_manifest(manifest)
    by_uid={r.uid:r for r in rows}
    refs=read_json(directory/"references"/"references.json")["references"]
    ref=next(r for r in refs if r["id"]==row["reference_id"])
    path, chosen=validate_reference(ref,by_uid,directory/"references")
    for item in chosen:
        authorize(item,provider="local_evaluation",hosted=False,permit_hosted=False,base=manifest.parent)
    g=require_path(directory/"results",row["output_audio_path"])
    if sha256_file(g)!=row["output_sha256"]:
        raise GateError("Generated recording checksum mismatch")
    held=[]
    for item in rows:
        if (item.dataset,item.speaker_id,item.language,item.split)==(ref["dataset"],ref["speaker_id"],ref["language"],"evaluation"):
            authorize(item,provider="local_evaluation",hosted=False,permit_hosted=False,base=manifest.parent)
            held.append(item)
    return path,g,held

def metric_values(rows: list[dict], metric: str) -> list[dict]:
    """Filter genuine generated rows; preserve unavailable values as missing."""
    if metric not in METRICS: raise ValueError("Unknown metric")
    values=[]
    for r in rows:
        val=r.get(metric)
        if r.get("status")=="generated" and isinstance(val,(float,int)) and not isinstance(val,bool) and math.isfinite(val):
            values.append(dict(model=r["model"], language=r["language"], speaker_id=r["speaker_id"],
                               duration_basis=r.get("duration_basis"), target_s=r["target_s"],
                               test_id=r.get("test_id"), value=val * (100 if metric in ("wer","cer") else 1)))
    return values
# ==== End AI-generated ====
