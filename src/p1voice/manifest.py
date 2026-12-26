# ==== AI-generated (ChatGPT, prompt: "Implement data integrity, explicit consent and leakage checks for P1") ====
"""Manifest and authorization validation. A declaration is not consent proof."""
from __future__ import annotations
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

class GateError(ValueError):
    """Stop when permission, integrity, or a required condition is missing."""

def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text, flags=re.UNICODE))

def require_path(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise GateError("File missing or outside manifest directory")
    return path

@dataclass(frozen=True)
class Utterance:
    uid: str
    dataset: str
    speaker_id: str
    language: str
    split: str
    audio: Path
    transcript: str
    sha256: str
    source_url: str
    license: str
    kind: str
    consent: dict[str, Any]

def load_manifest(path: Path, verify_files: bool = True) -> list[Utterance]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not data.get("utterances"):
        raise GateError("Expected schema_version=1 and nonempty utterances")
    rows, seen_ids, seen_hashes = [], set(), set()
    for row in data["utterances"]:
        required = ("uid","dataset","speaker_id","language","split","audio","transcript","sha256",
                    "source_url","license","kind","consent")
        if not isinstance(row, dict) or any(k not in row for k in required):
            raise GateError("Manifest row missing required metadata")
        if any(not isinstance(row[k],str) or not row[k].strip() for k in required if k != "consent"):
            raise GateError("Missing or blank manifest field")
        if not isinstance(row["consent"],dict):
            raise GateError("Consent object required")
        if row["uid"] in seen_ids or row["sha256"] in seen_hashes:
            raise GateError("Duplicate utterance UID or exact audio")
        if row["language"] not in {"de","en"} or row["split"] not in {"reference","evaluation"}:
            raise GateError("Only de/en and reference/evaluation accepted")
        if row["kind"] not in {"human","synthetic_fixture"}:
            raise GateError("Unknown input kind")
        if not re.fullmatch(r"[a-f0-9]{64}",row["sha256"]):
            raise GateError("Invalid SHA-256")
        if not norm_text(row["transcript"]):
            raise GateError("Transcript lacks words")
        audio = require_path(path.parent, row["audio"]) if verify_files else path.parent / row["audio"]
        if verify_files and sha256_file(audio) != row["sha256"]:
            raise GateError("Audio integrity check failed")
        rows.append(Utterance(**{k: row[k] for k in required if k != "audio"}, audio=audio))
        seen_ids.add(row["uid"]); seen_hashes.add(row["sha256"])
    refs = {(r.dataset,r.speaker_id,r.language,norm_text(r.transcript)) for r in rows if r.split=="reference"}
    evals = {(r.dataset,r.speaker_id,r.language,norm_text(r.transcript)) for r in rows if r.split=="evaluation"}
    if refs & evals:
        raise GateError("Exact normalized transcript leakage between reference and evaluation")
    return rows

def authorize(row: Utterance, *, provider: str, hosted: bool, permit_hosted: bool, base: Path) -> None:
    if row.kind != "human":
        raise GateError("Synthetic fixtures are not valid cloning inputs")
    c = row.consent
    # The reviewed Aleph source is a first-person CC0 self-donation explicitly
    # published for TTS and research. Its speaker's age is not published; never
    # invent it. No arbitrary user-uploaded recording can use this exception.
    public_donor=(row.dataset=="aleph-tts-public" and row.source_url.startswith("https://huggingface.co/datasets/alejandro-hp/AlephTTS-data/tree/b81bae9c4d7fbfd0d5988e6a844af60bd50c7bc3") and c.get("public_self_donation") is True)
    if (c.get("voice_cloning") is not True or c.get("research") is not True or
        (c.get("adult") is not True and not public_donor) or c.get("withdrawn") is not False):
        raise GateError("Documented active research and voice-cloning consent required")
    evidence = c.get("evidence_file")
    digest = c.get("evidence_sha256")
    if not isinstance(evidence,str) or not isinstance(digest,str):
        raise GateError("Private consent evidence and matching SHA-256 required")
    if sha256_file(require_path(base,evidence)) != digest:
        raise GateError("Consent evidence integrity check failed")
    if c.get("license_allows_cloning") is not True:
        raise GateError("License/permission suitability has not been explicitly reviewed")
    if hosted:
        if not permit_hosted:
            raise GateError("Hosted upload and charges disabled by default")
        if provider not in c.get("authorized_hosted_providers",[]):
            raise GateError("Specific commercial provider upload not covered by consent")
# ==== End AI-generated ====
