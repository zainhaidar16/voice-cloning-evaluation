# [AI] Reproducible setup of the two previously reviewed research sources. [/AI]
from __future__ import annotations
import csv,hashlib,io,json,os,shutil,subprocess,sys,urllib.request
from pathlib import Path
from .manifest import sha256_file

ROOT=Path(__file__).resolve().parents[2]
DATASET="Thorsten-Voice/TV-44kHz-Full"
DATA_REV="2b61b98fa8f99abd1ce1587b4bf413d6ebc217d5"
DATA_FILE="TV-2021.02-Neutral/train-00000-of-00015.parquet"
DATA_SHA="67d3178f642429688596fd4f3d197b9f202f709b0eb4f398d487ad6e24b9bbd7"
EN_DATASET="kzhou/voice_cloning_style_transfer"
EN_REV="f539967cc94ed5f098be36a06c4fb5ec582936ab"
EN_SPEAKERS=("speaker_050","speaker_001")
PLAN_URL="https://raw.githubusercontent.com/kzhou-cloud/voice-cloning-public/0c7fd6a748db0bfc5db32541a28bdb2b6432755d/data/generation_plan.csv"
PLAN_SHA="1ba972d673ea96961a401097993a8cbd689f1d072c9ed37850d35db2b5c519f2"
DATA_LABELS={"de":"Thorsten-Voice (German)","en":"Voice Cloning is Style Transfer (English)"}

def reviewed_shard(entries):
    matches=[]
    for f in entries:
        lfs=getattr(f,"lfs",None)
        sha=lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
        if sha==DATA_SHA and str(getattr(f,"path","")).endswith(".parquet"):matches.append(f.path)
    if len(matches)!=1:raise RuntimeError("The reviewed source shard was not found.")
    return matches[0]

def english_paths(speaker):
    if speaker not in EN_SPEAKERS:raise ValueError("Unknown reviewed English speaker")
    return [f"original/preprocessed_sentences/sentence_{i}_valid/{speaker}_sentence_{i}.wav" for i in range(1,10)]

def transcript_map(raw:bytes,speaker):
    if hashlib.sha256(raw).hexdigest()!=PLAN_SHA:raise RuntimeError("Public transcript source checksum mismatch")
    wanted={Path(p).name for p in english_paths(speaker)};mapping={}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if row["speaker_id"]!=speaker:continue
        for path_col,text_col in (("input_clip","input_text"),("output_clip","target_text")):
            name=Path(row[path_col]).name;text=row[text_col].strip()
            if name in wanted and text:
                if name in mapping and mapping[name]!=text:raise RuntimeError("Ambiguous English transcript")
                mapping[name]=text
    if set(mapping)!=wanted:raise RuntimeError("Missing verified English transcripts")
    return mapping

def merge_manifest(ws,source_manifest):
    """Preserve previously installed languages and use paths relative to one workspace."""
    from .manifest import load_manifest,authorize
    p=ws/"manifest.json";old=json.loads(p.read_text(encoding="utf-8"))["utterances"] if p.is_file() else []
    prefix=source_manifest.parent.relative_to(ws)
    incoming=json.loads(source_manifest.read_text(encoding="utf-8"))["utterances"]
    keys={(r["dataset"],r["speaker_id"],r["language"]) for r in incoming}
    old=[r for r in old if (r["dataset"],r["speaker_id"],r["language"]) not in keys]
    for r in incoming:
        r["audio"]=(prefix/Path(r["audio"])).as_posix()
        r["consent"]["evidence_file"]=(prefix/Path(r["consent"]["evidence_file"])).as_posix()
    candidate=ws/"manifest.pending.json"
    candidate.write_text(json.dumps({"schema_version":1,"utterances":old+incoming},ensure_ascii=False,indent=2),encoding="utf-8")
    loaded=load_manifest(candidate)
    for row in loaded:authorize(row,provider="local_preparation",hosted=False,permit_hosted=False,base=ws)
    candidate.replace(p)

def download_file(repo,revision,path,target,*,dataset=False,token=None,expected_sha=None,progress=print):
    """Use HTTPS directly; requests strips credentials on cross-host redirects."""
    import requests
    from urllib.parse import quote
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and expected_sha and sha256_file(target)==expected_sha:return target
    root="https://huggingface.co/"+("datasets/" if dataset else "")+repo+"/resolve/"+revision+"/"
    url=root+quote(path,safe="/")
    headers={"Authorization":"Bearer "+token} if token else {}
    tmp=target.with_suffix(target.suffix+".part")
    try:
        with requests.get(url,headers=headers,stream=True,timeout=(15,180),allow_redirects=True) as response:
            if response.status_code in (401,403):raise RuntimeError("Hugging Face gated access denied; enter a read token from an approved account.")
            response.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in response.iter_content(chunk_size=1024*1024):out.write(chunk)
        if expected_sha and sha256_file(tmp)!=expected_sha:raise RuntimeError("Download checksum mismatch.")
        tmp.replace(target)
    finally:
        if tmp.exists():tmp.unlink()
    return target

def setup_dataset(ws,language,progress=print,token=None):
    ws=Path(ws).resolve();ws.mkdir(parents=True,exist_ok=True)
    if language=="de":
        dest=ws/"datasets"/"de";dest.mkdir(parents=True,exist_ok=True)
        progress("Downloading German research dataset")
        source=download_file(DATASET,DATA_REV,DATA_FILE,dest/"source.parquet",dataset=True,expected_sha=DATA_SHA)
        if sha256_file(source)!=DATA_SHA:raise RuntimeError("German dataset checksum mismatch")
        evidence=dest/"permission_review.md"
        evidence.write_text("[AI] Previously reviewed German local research source: voluntary adult speech donation for TTS and research, CC0. CC0 public release voluntarily permits unrestricted reuse; this application uses it for noncommercial academic research, with no external inference APIs.\nhttps://zenodo.org/records/5525342\nhttps://community.mozilladatacollective.com/on-contributing-my-thorsten-voice-voice-datasets/\nhttps://www.thorsten-voice.de/en/about/\n",encoding="utf-8")
        subprocess.run([sys.executable,str(ROOT/"scripts/restore_thorsten_pilot.py"),str(source),str(dest),"--permission-review",str(evidence)],cwd=ROOT,check=True)
        merge_manifest(ws,dest/"manifest.json")
    elif language=="en":
        progress("Loading English corpus metadata and verified transcripts")
        with urllib.request.urlopen(PLAN_URL,timeout=45) as response:raw=response.read()
        for speaker in EN_SPEAKERS:
            dest=ws/"datasets"/"en"/speaker;source=dest/"originals";source.mkdir(parents=True,exist_ok=True)
            trans=transcript_map(raw,speaker)
            progress(f"Downloading nine original English recordings ({speaker})")
            for path in english_paths(speaker):
                target=download_file(EN_DATASET,EN_REV,path,source/Path(path).name,dataset=True,token=token or None)
                if target.read_bytes()[:4]!=b"RIFF":raise RuntimeError("Downloaded file is not original WAV audio.")
            (source/"transcripts.json").write_text(json.dumps({"speaker":speaker,"transcripts":trans},ensure_ascii=False),encoding="utf-8")
            evidence=dest/"permission_review.md"
            evidence.write_text("[AI] Previously reviewed adult, non-native English research corpus. Informed consent for non-commercial voice-cloning research, gated access, original recordings only. No external inference providers, reidentification or public redistribution. Access restricted by Hugging Face account token; recordings remain isolated to the requesting research session.\nhttps://huggingface.co/datasets/kzhou/voice_cloning_style_transfer\nhttps://arxiv.org/abs/2605.16578\n",encoding="utf-8")
            subprocess.run([sys.executable,str(ROOT/"scripts/prepare_english_pilot.py"),str(dest),str(source),"--permission-review",str(evidence),"--allow-independent"],cwd=ROOT,check=True)
            merge_manifest(ws,dest/f"english_manifest_{speaker}.json")
    else:raise ValueError("Choose German or English")
    progress(f"{DATA_LABELS[language]} installed and validated")

def setup_models(ws,models,progress=print):
    ws=Path(ws).resolve();ws.mkdir(parents=True,exist_ok=True);target=ws/"runtime.json"
    config=json.loads(target.read_text()) if target.is_file() else json.loads((ROOT/"configs/pilot.json").read_text())
    # Detect device capabilities in a short-lived child; do not retain Torch in the Streamlit server.
    if os.environ.get("P1_LOCAL_TESTING")=="1":
        probe=subprocess.check_output([sys.executable,"-c","import json,torch; print(json.dumps({'cuda':torch.cuda.is_available(),'bf16':getattr(torch.cpu,'_is_avx512_bf16_supported',lambda:False)()}))"],text=True)
        device=json.loads(probe.strip().splitlines()[-1])
    else:
        cpuinfo=Path("/proc/cpuinfo")
        device={"cuda":False,"bf16":cpuinfo.is_file() and "avx512_bf16" in cpuinfo.read_text(errors="ignore")}
    for name in models:
        if name not in ("qwen-0.6b","qwen-1.7b"):continue
        key="qwen06" if name.endswith("0.6b") else "qwen17"
        cfg=json.loads((ROOT/f"configs/local-pilot/{key}.json").read_text())
        model=cfg["models"][name]
        model_id="Qwen/Qwen3-TTS-12Hz-"+("0.6B" if name.endswith("0.6b") else "1.7B")+"-Base"
        hashes=model["checkpoint_sha256"]
        progress(f"Downloading verified {model_id} checkpoint")
        local=ws/"model_cache"/key
        for p,h in hashes.items():
            download_file(model_id,model["revision"],p,local/p,expected_sha=h)
        model["checkpoint_dir"]=str(local)
        model["device"]="cuda:0" if device["cuda"] else "cpu"
        model["explicit_cpu_trial"]=True
        model["cpu_dtype"]="bfloat16" if device["bf16"] else "float32"
        config["models"][name]=model
    config["evaluation"].update(device="cpu",allow_download=True,metrics=["wer","similarity"],
        whisper_revision="06f233fe06e710322aca913c1bc4249a0d71fce1",
        wavlm_revision="feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
    target.write_text(json.dumps(config,indent=2),encoding="utf-8")

def setup(ws,language="de",models=("qwen-0.6b",),progress=print,token=None):
    setup_dataset(ws,language,progress,token)
    setup_models(ws,models,progress)
