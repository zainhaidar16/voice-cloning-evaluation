# ==== AI-generated (ChatGPT, prompt: "Run non-speech synthetic fixtures for actual CPU preprocessing and consent gate verification") ====
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from .audio import Audio,save_wav
from .manifest import sha256_file,load_manifest
from .references import prepare
from .runner import save_results,hardware,MemorySampler,run

def smoke(out:Path, durations=(10,30))->dict:
    """Non-human tones test audio infrastructure only. No cloned audio and no quality metrics."""
    out.mkdir(parents=True,exist_ok=True)
    data=out/"synthetic_fixture"
    data.mkdir(exist_ok=True)
    rows=[]
    # Distinct tones avoid exact duplicate hashes. Five seconds active, 250 ms quiet at each end.
    for lang in ["en","de"]:
        for i in range(6):
            sr=16000 if i%2==0 else 22050
            t=np.arange(sr*5)/sr
            f=200+31*i+(13 if lang=="de" else 0)
            tone=(.16*np.sin(2*np.pi*f*t)).astype(np.float32)
            x=np.pad(tone,(round(sr*.25),round(sr*.25)))
            p=data/f"{lang}_{i}.wav";save_wav(Audio(x,sr),p)
            # Labels are dummy text not claimed transcription of tones.
            label=f"fixture label {i}" if lang=="en" else f"Testetikett {i}"
            rows.append(dict(uid=f"{lang}_{i}",dataset="nonidentifying_test_tones",speaker_id=f"{lang}_fixture",
                    language=lang,split="reference",audio=p.name,transcript=label,sha256=sha256_file(p),
                    source_url="local synthetic signal generator",license="nonhuman test fixture",
                    kind="synthetic_fixture",consent={}))
    mp=data/"manifest.json";mp.write_text(json.dumps({"schema_version":1,"utterances":rows},indent=2))
    t=time.perf_counter()
    with MemorySampler() as m:
        result=prepare(load_manifest(mp),out/"references",list(durations),seed=42,sr=24000,tolerance=.3,extras=False)
    elapsed=time.perf_counter()-t
    measurements={"kind":"implementation_smoke_non_speech_only","fixture_count":len(rows),
         "reference_count":len(result["references"]),"failures":result["failures"],
         "elapsed_preprocessing_s":elapsed,**m.result(),"hardware":hardware(),
         "reference_measurements":[{k:r[k] for k in ("id","target_s","actual_s","sample_rate","utterance_ids","sha256")} for r in result["references"]],
         "quality_metrics":None,"model_inference_performed":False}
    # Verify real runner gates every adapter without calling providers, including unsafe fixture.
    cfg=out/"smoke_gate_config.json";cfg.write_text(json.dumps({"models":{k:{} for k in ["qwen-0.6b","qwen-1.7b","xtts","elevenlabs","voxtral"]}}))
    ss=out/"smoke_sentences.json";ss.write_text(json.dumps({"sentences":[{"id":"en1","language":"en","text":"Unseen test words."},{"id":"de1","language":"de","text":"Neue Testwörter."}]}))
    gate=run(mp,out/"references"/"references.json",cfg,ss,out/"gate")
    assert len(result["references"])==2*len(set(durations)) and not result["failures"],"Smoke references failed"
    assert len(gate)==10*len(set(durations)) and all(r["status"]=="blocked" for r in gate),"Unauthorized runner allowed"
    measurements["gate_records"]=len(gate)
    measurements["gate_status"]="all blocked before any model inference or external request"
    (out/"smoke_summary.json").write_text(json.dumps(measurements,indent=2))
    save_results(measurements["reference_measurements"],out,"reference_measurements")
    return measurements
# ==== End AI-generated ====
