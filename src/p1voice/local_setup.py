# [AI] One-click local setup for a reviewed German source and pinned Qwen checkpoint. [/AI]
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path
from .manifest import sha256_file

ROOT=Path(__file__).resolve().parents[2]
DATASET="Thorsten-Voice/TV-44kHz-Full"
DATA_REV="2b61b98fa8f99abd1ce1587b4bf413d6ebc217d5"
DATA_SHA="67d3178f642429688596fd4f3d197b9f202f709b0eb4f398d487ad6e24b9bbd7"
MODEL="Qwen/Qwen3-TTS-12Hz-0.6B-Base"

def reviewed_shard(entries):
    """Select exactly the known LFS SHA; never substitute unrelated corpus audio."""
    matches=[]
    for f in entries:
        lfs=getattr(f,"lfs",None)
        sha=lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
        if sha==DATA_SHA and str(getattr(f,"path","")).endswith(".parquet"):
            matches.append(f.path)
    if len(matches)!=1:
        raise RuntimeError("The exact previously reviewed source shard was not found. Do not select another file automatically.")
    return matches[0]

def setup(ws:Path,approved:bool,progress=print):
    if not approved or os.environ.get("P1_LOCAL_TESTING")!="1":
        raise RuntimeError("Only a local run with reviewed donor permission can install the voice dataset.")
    ws=ws.resolve();ws.mkdir(parents=True,exist_ok=True)
    if (ws/"manifest.json").exists() or (ws/"runtime.json").exists():
        raise RuntimeError("A local dataset or runtime already exists; choose a fresh private workspace instead of overwriting it.")
    import torch
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    progress("Finding the pinned, reviewed German source")
    repo_tree=HfApi().list_repo_tree(DATASET,repo_type="dataset",revision=DATA_REV,recursive=True)
    source=Path(hf_hub_download(DATASET,repo_type="dataset",revision=DATA_REV,filename=reviewed_shard(repo_tree)))
    if sha256_file(source)!=DATA_SHA:raise RuntimeError("Dataset integrity verification failed.")
    evidence=ws/"permission_review.md"
    evidence.write_text(
      "[AI] Reviewed scope: Thorsten-Voice Neutral 2021.02, adult donor's voluntary recorded speech donation for speech synthesis and research, CC0. "
      "Local noncommercial academic testing only; no external uploads, impersonation, or provider processing. User confirmed they reviewed the following sources for this local run. "
      "This note records source and scope; it is not a new signed permission form.\n"
      "https://zenodo.org/records/5525342\n"
      "https://community.mozilladatacollective.com/on-contributing-my-thorsten-voice-voice-datasets/\n"
      "https://www.thorsten-voice.de/en/about/\n",encoding="utf-8")
    progress("Downloading pinned Qwen 0.6B model files (several GB)")
    cfg=json.loads((ROOT/"configs/local-pilot/qwen06.json").read_text())
    model=cfg["models"]["qwen-0.6b"]; hashes=model["checkpoint_sha256"]
    local=Path(snapshot_download(MODEL,revision=model["revision"],allow_patterns=list(hashes)))
    for p,h in hashes.items():
        if sha256_file(local/p)!=h:raise RuntimeError("Model checkpoint integrity verification failed.")
    model["checkpoint_dir"]=str(local)
    model["device"]="cuda:0" if torch.cuda.is_available() else "cpu"
    bf16=getattr(torch.cpu,"_is_avx512_bf16_supported",lambda:False)()
    model["cpu_dtype"]="bfloat16" if bf16 else "float32"
    # Download only the objective scoring models, locally when needed.
    cfg["evaluation"].update(device="cpu",allow_download=True,metrics=["wer","similarity"],
        whisper_revision="06f233fe06e710322aca913c1bc4249a0d71fce1",
        wavlm_revision="feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
    progress("Preparing and validating reference and held-out speech")
    subprocess.run([sys.executable,str(ROOT/"scripts/restore_thorsten_pilot.py"),str(source),str(ws),"--permission-review",str(evidence)],cwd=ROOT,check=True)
    (ws/"runtime.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    progress("Dataset and pinned model ready; select German, Qwen 0.6B and 10 seconds for a first test")
