# [AI] Reproducible setup of the two previously reviewed research sources. [/AI]
from __future__ import annotations
import csv,hashlib,io,json,os,shutil,subprocess,sys,urllib.request,zipfile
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
DATA_LABELS={"de":"Thorsten-Voice (German)","en":"AlephTTS (English, CC0)"}
BUNDLE_SHA={"de":"5c5385811d8c6695ebbb6d85092d9583af6f77aaef6ae04b430f6c06348facc1","en":"f2b1a511b0413e2751b57a005af32b34de0b54efe7eb3d2f7936480aa85475c5"}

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
    if language in ("de","en"):
        bundle=ROOT/"assets"/f"{language}_source.zip"
        if bundle.is_file():
            if sha256_file(bundle)!=BUNDLE_SHA[language]:raise RuntimeError("Bundled source integrity checksum mismatch.")
            progress("Loading 32 original recordings from the Hugging Face source sample")
            dest=ws/"datasets"/language;dest.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(bundle) as z:
                for file in z.infolist():
                    target=(dest/file.filename).resolve()
                    if not target.is_relative_to(dest.resolve()) or file.is_dir():raise RuntimeError("Unexpected data archive member")
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(file) as src,target.open("wb") as out:shutil.copyfileobj(src,out)
            merge_manifest(ws,dest/"manifest.json")
            progress(f"{DATA_LABELS[language]} installed and validated")
            return
        raise RuntimeError("The curated public source sample is not installed with this deployment.")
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

# Pinned converted weights and a verified portable CPU executable. The two
# public donor datasets remain the only available reference sources.
def setup_quantized(ws,progress=print):
    import platform
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('The compact web runtime requires Linux x86_64')
    ws=Path(ws).resolve();root=ws/'model_cache'/'qwen06q4';root.mkdir(parents=True,exist_ok=True)
    archive=ROOT/'assets'/'qwen_cpp_linux_x86_64.zip'
    if sha256_file(archive)!='2b104c2ca2b77d230797cc871ef13faa16979c3d7830f44855e4ba1d271d2a40':raise RuntimeError('Compact runtime archive integrity mismatch')
    exe=root/'qwen-tts'
    with zipfile.ZipFile(archive) as z:exe.write_bytes(z.read('qwen-tts'))
    exe.chmod(0o700)
    exe_sha='a74d33da433f0ac3b70dda5e2e539224d1ab29c5021c1d7057ebb9b320ecec4b'
    if sha256_file(exe)!=exe_sha:raise RuntimeError('Compact runtime executable integrity mismatch')
    rev='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
    hashes={'qwen-talker-0.6b-base-Q4_K_M.gguf':'4b468ec7b1f62b90ef4ca316c0aa57deadfd54b2cf9651703ea753cedaf04226','qwen-tokenizer-12hz-Q4_K_M.gguf':'cf3788b4d50aaa665fb6e57c170396aae03a3555fea52d2b5d0cda902d658039'}
    for name,digest in hashes.items():
        progress('Downloading compact Qwen model' if 'talker' in name else 'Downloading speech decoder')
        download_file('Serveurperso/Qwen3-TTS-GGUF',rev,name,root/name,expected_sha=digest)
    target=ws/'runtime.json';cfg=json.loads(target.read_text()) if target.is_file() else json.loads((ROOT/'configs/pilot.json').read_text())
    cfg['models']['qwen-0.6b-q4']={'checkpoint_dir':str(root),'revision':rev,'checkpoint_sha256':hashes,'engine_exe':str(exe),'engine_sha256':exe_sha,'device':'cpu'}
    cfg['evaluation'].update(device='cpu',allow_download=True,metrics=['wer','similarity'],defer_metrics=True,whisper_model_id='openai/whisper-base',whisper_revision='e37978b90ca9030d5170a5c07aadb050351a65bb',wavlm_revision='feb593a6c23c1cc3d9510425c29b0a14d2b07b1e')
    target.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    progress('Compact model downloaded and verified')
