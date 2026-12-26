# ==== AI-generated (ChatGPT, prompt: "Implement safe reproducible pilot orchestration, real timing and JSON/CSV outputs") ====
from __future__ import annotations
import csv
import hashlib
import json
import platform
import threading
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import psutil
from .audio import Audio,load_audio,resample,trim,save_wav,quality
from .manifest import load_manifest,authorize,norm_text,sha256_file,GateError,require_path
from .metrics import NeuralEvaluator,real_time_factor
from .models import adapter_for,ModelUnavailable

class MemorySampler:
    """Process RSS/CPU sampling (not system/remote server memory); polling may miss short peaks."""
    def __init__(self): self.process=psutil.Process();self.peak=0;self.peak_cpu=0;self.stop=threading.Event()
    def __enter__(self):
        self.process.cpu_percent(None)
        def sample():
            while not self.stop.is_set():
                self.peak=max(self.peak,self.process.memory_info().rss)
                self.peak_cpu=max(self.peak_cpu,self.process.cpu_percent(None))
                self.stop.wait(.05)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join()
        self.peak=max(self.peak,self.process.memory_info().rss)
    def result(self): return {"peak_process_rss_mb":round(self.peak/2**20,2),"peak_process_cpu_percent":self.peak_cpu}

def hardware()->dict:
    return {"os":platform.platform(),"python":platform.python_version(),"cpu_logical":psutil.cpu_count(),
            "ram_total_bytes":psutil.virtual_memory().total,"processor":platform.processor() or None}

def save_results(rows:list[dict],out:Path,stem="pilot")->None:
    out.mkdir(parents=True,exist_ok=True)
    (out/f"{stem}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    fields=sorted({k for r in rows for k in r}) or ["status"]
    with (out/f"{stem}.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)

def _check_config(cfg):
    names=cfg.get("models")
    if not isinstance(names,dict) or not names: raise ValueError("Nonempty model mapping required")
    if not isinstance(cfg.get("seed",42),int): raise ValueError("Seed must be integer")
    for name,value in names.items():
        if not isinstance(value,dict):raise ValueError("Each model config must be object")
        adapter_for(name,value)
    if not isinstance(cfg.get("evaluation",{}),dict):raise ValueError("Invalid evaluator config")

def validate_reference(ref,rows,refdir:Path)->tuple[Path,list]:
    chosen=[rows[uid] for uid in ref["utterance_ids"]]
    if not chosen or len(set(ref["utterance_ids"]))!=len(chosen):raise GateError("Duplicate or absent reference UIDs")
    for r in chosen:
        if ((r.dataset,r.speaker_id,r.language,r.kind,r.split)!=
            (ref["dataset"],ref["speaker_id"],ref["language"],ref["kind"],"reference")):
            raise GateError("Mixed group or evaluation audio in reference")
    if " ".join(r.transcript for r in chosen)!=ref["transcript"]:raise GateError("Reference transcript mismatch")
    path=require_path(refdir,ref["path"])
    if sha256_file(path)!=ref["sha256"]:raise GateError("Reference hash mismatch")
    a=load_audio(path)
    if abs(a.duration-ref['actual_s'])>1/a.sr or abs(ref.get('selected_duration_s',a.duration)-ref['target_s'])>ref['duration_tolerance_s']+1/a.sr:
        raise GateError("Reference duration mismatch")
    # Verify sample provenance; no edited/foreign voices can be substituted in a reference file.
    processed=[trim(resample(load_audio(r.audio),ref['sample_rate']),ref['threshold_dbfs']) for r in chosen]
    selected=sum(quality(x,ref['threshold_dbfs'])['above_threshold_s'] if ref.get('duration_basis')=='active' else x.duration for x in processed)
    if abs(selected-ref.get('selected_duration_s',selected))>1/a.sr or abs(selected-ref['target_s'])>ref['duration_tolerance_s']+1/a.sr:
        raise GateError('Selection duration provenance mismatch')
    samples=np.concatenate([x.samples for x in processed])
    expected=np.rint(np.clip(samples,-1,1)*32767).astype(np.int16).astype(np.float32)/32768
    if not np.array_equal(a.samples,expected):raise GateError("Reference waveform provenance mismatch")
    return path,chosen

def run(manifest_path:Path,references_path:Path,config_path:Path,sentences_path:Path,out:Path,
        *,allow_hosted=False)->list[dict]:
    cfg=json.loads(config_path.read_text(encoding="utf-8"));_check_config(cfg)
    rows=load_manifest(manifest_path); by_uid={r.uid:r for r in rows}
    refs=json.loads(references_path.read_text())["references"]
    sentences=json.loads(sentences_path.read_text())["sentences"]
    if not refs or not sentences: raise ValueError("No reference/sentence records")
    if len({s["id"] for s in sentences})!=len(sentences):raise ValueError("Duplicate test IDs")
    if any(s["language"] not in {"en","de"} or not norm_text(s["text"]) for s in sentences):raise ValueError("Invalid test sentence")
    ref_text={(r.language,norm_text(r.transcript)) for r in rows if r.split=="reference"}
    if any((s["language"],norm_text(s["text"])) in ref_text for s in sentences):
        raise GateError("Test sentence appears in reference split")
    results=[]; seed=cfg.get("seed",42);run_stamp=datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True,exist_ok=True)
    eval_cfg=cfg.get("evaluation",{})
    deferred=bool(eval_cfg.get("defer_metrics"))
    ev=NeuralEvaluator(eval_cfg)
    pending=[]
    for name,model_cfg in cfg["models"].items():
        adapter=adapter_for(name,dict(model_cfg,permit_hosted=allow_hosted and model_cfg.get("permit_hosted",False)))
        prechecked=[]
        for ref in refs:
            base={"utc":run_stamp,"model":name,"model_id":adapter.model_id,"dataset":ref["dataset"],
                  "speaker_id":ref["speaker_id"],"language":ref["language"],"reference_id":ref["id"],
                  "target_s":ref["target_s"],"actual_s":ref["actual_s"],"active_s":ref.get("active_s"),"duration_basis":ref.get("duration_basis"),"utterance_count":len(ref["utterance_ids"]),
                  "reference_sha256":ref["sha256"],"reference_transcript_available":bool(ref["transcript"]),
                  "seed":seed,"hardware":hardware(),"status":"blocked"}
            try:
                if not adapter.allowed_s: adapter.load() # explicit upstream capability blocker
                if ref["target_s"] not in adapter.allowed_s: raise ModelUnavailable("Duration outside predeclared supported pilot")
                path,chosen=validate_reference(ref,by_uid,references_path.parent)
                if name=="xtts" and ref["actual_s"]>30+1/ref["sample_rate"]:
                    raise ModelUnavailable("File exceeds XTTS 30 second conditioning cap; do not silently truncate active-speech subset")
                if name=="elevenlabs" and ref["actual_s"]<10:
                    raise ModelUnavailable("Reference file below ElevenLabs 10 second minimum")
                for r in chosen:authorize(r,provider=name,hosted=adapter.hosted,permit_hosted=allow_hosted and model_cfg.get("permit_hosted",False),base=manifest_path.parent)
                heldout=[r for r in rows if r.dataset==ref["dataset"] and r.speaker_id==ref["speaker_id"] and
                         r.language==ref["language"] and r.split=="evaluation"]
                for r in heldout:authorize(r,provider="local_evaluation",hosted=False,permit_hosted=False,base=manifest_path.parent)
                prechecked.append((ref,path,base,heldout))
            except Exception as exc:
                results.append(dict(base,error_type=type(exc).__name__,error=str(exc)[:200],stage="authorization_or_capability"))
        if adapter.hosted and prechecked:
            planned_chars=sum(len(s["text"]) for ref,_,_,_ in prechecked for s in sentences if s["language"]==ref["language"])
            max_chars=model_cfg.get("approved_char_limit")
            max_voices=model_cfg.get("approved_voice_count")
            if (not isinstance(max_chars,int) or max_chars<planned_chars or
                not isinstance(max_voices,int) or max_voices<len(prechecked)):
                results.extend(dict(base,error_type="GateError",error="Explicit approved character and voice-count limits insufficient",stage="hosted_budget")
                               for _,_,base,_ in prechecked)
                prechecked=[]
        if not prechecked:
            save_results(results,out);continue
        try:
            t=time.perf_counter()
            with MemorySampler() as mem:
                adapter.load();adapter.synchronize()
            load_s=time.perf_counter()-t
            loadmem=mem.result()
        except Exception as exc:
            results.extend(dict(base,error_type=type(exc).__name__,error=str(exc)[:200],stage="model_load")
                           for _,_,base,_ in prechecked)
            save_results(results,out);continue
        for ref,path,base,heldout in prechecked:
            base.update(model_version=adapter.version,generation_settings=adapter.settings,
                        model_load_s=load_s if not adapter.hosted else None,
                        model_load_client_setup_s=load_s if adapter.hosted else None,
                        model_load_resources=loadmem,latency_type="hosted request wall time" if adapter.hosted else "local synchronized wall time")
            prompt=None
            try:
                t=time.perf_counter()
                with MemorySampler() as mem:
                    prompt=adapter.prepare_reference(path,ref["transcript"]);adapter.synchronize()
                reference_s=time.perf_counter()-t
                base.update(reference_processing_s=reference_s,reference_resources=mem.result())
                for sent in [s for s in sentences if s["language"]==ref["language"]]:
                    row=dict(base,test_id=sent["id"],generated_sentence=sent["text"])
                    try:
                        import sys
                        torch=sys.modules.get("torch")
                        cuda=bool(torch and torch.cuda.is_available() and not adapter.hosted and str(adapter.settings.get("device","")).startswith("cuda"))
                        if cuda:torch.cuda.reset_peak_memory_stats()
                        adapter.synchronize();t=time.perf_counter()
                        with MemorySampler() as mem:
                            a=adapter.generate(prompt,sent["text"],sent["language"],seed)
                            adapter.synchronize()
                        elapsed=time.perf_counter()-t
                        p=out/"audio"/(hashlib.sha256((name+ref["id"]+sent["id"]).encode()).hexdigest()[:16]+".wav")
                        save_wav(a,p)
                        row.update(status="generated",generation_s=elapsed,output_audio_s=a.duration,rtf=real_time_factor(elapsed,a.duration),
                                   output_audio_path=str(p.relative_to(out)),output_sha256=sha256_file(p),
                                   peak_vram_allocated_bytes=int(torch.cuda.max_memory_allocated()) if cuda else None,
                                   peak_vram_reserved_bytes=int(torch.cuda.max_memory_reserved()) if cuda else None,
                                   generation_resources={**mem.result(),**getattr(adapter,"last_resources",{})})
                        if deferred:
                            pending.append((row,p,[r.audio for r in heldout]))
                            row.update(wer=None,cer=None,speaker_similarity=None,predicted_naturalness=None,metric_errors={})
                        else:
                            row.update(ev.score(a,ref["language"],sent["text"],[r.audio for r in heldout]))
                    except Exception as exc:
                        row.update(status="failed",stage="generate_or_score",error_type=type(exc).__name__,error=str(exc)[:200])
                    results.append(row);save_results(results,out)
            except Exception as exc:
                results.append(dict(base,status="failed",stage="reference_processing",error_type=type(exc).__name__,error=str(exc)[:200]))
            finally:
                if prompt is not None:
                    try:adapter.close(prompt)
                    except Exception as exc: results.append(dict(base,status="cleanup_failed",stage="cleanup",error_type=type(exc).__name__))
            save_results(results,out)
        # Clear model/evaluator caches only after completing all requests for that model.
        del adapter
    if deferred and pending:
        import gc
        import torch
        torch.set_num_threads(2)
        for metric in eval_cfg.get("metrics",[]):
            metric_engine=NeuralEvaluator(dict(eval_cfg,metrics=[metric]))
            for row,p,heldout in pending:
                score=metric_engine.score(load_audio(p),row["language"],row["generated_sentence"],heldout)
                row["metric_errors"].update(score.pop("metric_errors",{}))
                row.update({k:v for k,v in score.items() if v is not None})
                row["evaluation_checkpoints"]={"whisper":eval_cfg.get("whisper_model_id","openai/whisper-large-v3"),"similarity":"microsoft/wavlm-base-plus-sv"}
                save_results(results,out)
            del metric_engine
            gc.collect()
    save_results(results,out)
    return results
# ==== End AI-generated ====
