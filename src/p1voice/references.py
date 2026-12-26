# ==== AI-generated (ChatGPT, prompt: "Generate deterministic whole-utterance reference subsets without clipping words") ====
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
import random
import numpy as np
from .manifest import Utterance, sha256_file, authorize
from .audio import Audio, load_audio, resample, trim, quality, save_wav
from .linguistics import analyze

def select_whole(items:list[tuple[str,float]],target:float,tolerance:float,seed:int,
                 utterance_count:int|None=None)->list[str]:
    """Deterministic 10-ms discretized subset sum, inclusive tolerance; no speech cropping."""
    if target<=0 or tolerance<0 or (utterance_count is not None and utterance_count<1):
        raise ValueError("Invalid target/count/tolerance")
    rng=random.Random(seed)
    shuffled=sorted(items); rng.shuffle(shuffled)
    limit=round((target+tolerance)*100)
    # state (duration tick, count if constrained) -> selected UID tuple
    states={(0,0):()}
    for uid,dur in shuffled:
        ticks=max(1,round(dur*100))
        new={}
        for (total,count),chosen in states.items():
            n=len(chosen)+1
            if total+ticks<=limit and (utterance_count is None or n<=utterance_count):
                key=(total+ticks,n if utterance_count is not None else 0)
                if key not in states and key not in new: new[key]=chosen+(uid,)
        states.update(new)
    eligible=[(abs(t/100-target),-t,seq) for (t,_),seq in states.items()
              if seq and abs(t/100-target)<=tolerance+1e-9 and
              (utterance_count is None or len(seq)==utterance_count)]
    if not eligible: raise ValueError("No complete utterance subset within duration tolerance")
    selected=min(eligible)[2]
    # Check exact, nonquantized duration.
    total=sum(dict(items)[x] for x in selected)
    if abs(total-target)>tolerance+1e-9: raise ValueError("Exact sample duration outside tolerance")
    return list(selected)

def prepare(rows:list[Utterance],out:Path,targets:list[float],*,seed=42,sr=24000,
            threshold_db=-45,tolerance=.3,extras=True,utterance_count:int|None=None,manifest_base:Path|None=None,
            nested=True,duration_basis='active')->dict:
    if duration_basis not in {'active','file'}: raise ValueError('Unknown duration basis')
    if nested and utterance_count is not None and len(set(targets))>1:
        raise ValueError('Fixed utterance count with multiple durations requires independent selection')
    groups=defaultdict(list)
    for r in rows:
        if r.split=="reference": groups[(r.dataset,r.speaker_id,r.language,r.kind)].append(r)
    out.mkdir(parents=True,exist_ok=True)
    records,failures,utterance_qc=[],[],[]
    for idx,((dataset,speaker,lang,kind),group) in enumerate(sorted(groups.items())):
        prepared={}
        for r in group:
            try:
                if r.kind=='human':
                    if manifest_base is None: raise ValueError('Manifest base required for human consent evidence')
                    authorize(r,provider='local_preparation',hosted=False,permit_hosted=False,base=manifest_base)
                raw=load_audio(r.audio); clean=trim(resample(raw,sr),threshold_db)
                qc=quality(clean,threshold_db); rawqc=quality(raw,threshold_db)
                if "clipping" in rawqc["qc_flags"]: raise ValueError("Clipping exceeds cutoff")
                prepared[r.uid]=(r,clean)
                utterance_qc.append({"uid":r.uid,"dataset":dataset,"speaker_id":speaker,"language":lang,
                                     "raw_sha256":r.sha256,"raw":rawqc,"processed":qc})
            except Exception as exc:
                failures.append({"uid":r.uid,"stage":"preprocess","error_type":type(exc).__name__,"detail":str(exc)})
        durations={uid:(quality(a,threshold_db)["above_threshold_s"] if duration_basis=="active" else a.duration)
                   for uid,(_,a) in prepared.items()}
        previous=[]
        for target in sorted(set(targets)):
            try:
                prefix=previous if nested else []
                prefix_s=sum(durations[u] for u in prefix)
                uids=prefix+select_whole([(uid,d) for uid,d in durations.items() if uid not in prefix],
                                        target-prefix_s,tolerance,seed,utterance_count)
                selected_duration=sum(durations[u] for u in uids)
                if abs(selected_duration-target)>tolerance+1e-9: raise ValueError('Selected duration outside tolerance')

                selected=[prepared[uid] for uid in uids]
                a=Audio(np.concatenate([a.samples for _,a in selected]),sr)
                path=out/f"group{idx}_{lang}_{target:g}s.wav"; save_wav(a,path)
                texts=[r.transcript for r,_ in selected]
                records.append({"id":path.stem,"dataset":dataset,"speaker_id":speaker,"language":lang,
                                "kind":kind,"target_s":target,"actual_s":a.duration,"active_s":quality(a,threshold_db)["above_threshold_s"],
                                "selected_duration_s":selected_duration,"duration_basis":duration_basis,"nested":nested,
                                "nested_prefix_ids":prefix,"path":path.name,
                                "sha256":sha256_file(path),"utterance_ids":uids,"transcript":" ".join(texts),
                                "sample_rate":sr,"reference_qc":quality(a,threshold_db),
                                "linguistic":analyze(texts,lang,extras=extras),"seed":seed,
                                "duration_tolerance_s":tolerance,"threshold_dbfs":threshold_db})
                if nested: previous=uids
            except Exception as exc:
                failures.append({"dataset":dataset,"speaker_id":speaker,"language":lang,
                                 "target_s":target,"stage":"reference","error_type":type(exc).__name__,"detail":str(exc)})
    result={"schema_version":1,"references":records,"failures":failures,"utterances":utterance_qc}
    (out/"references.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result
# ==== End AI-generated ====
