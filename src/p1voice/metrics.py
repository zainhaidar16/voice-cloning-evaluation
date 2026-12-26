# ==== AI-generated (ChatGPT, prompt: "Implement separate WER, speaker cosine, RTF, and optional grounded neural evaluators") ====
from __future__ import annotations
from pathlib import Path
import numpy as np
from .audio import Audio,load_audio,resample
from .manifest import norm_text

def wer_details(reference:str,hypothesis:str)->dict:
    a=norm_text(reference).split(); b=norm_text(hypothesis).split()
    if not a: raise ValueError("WER undefined for empty reference")
    # Tuple: edit cost, substitutions, deletions, insertions; deterministic tie-break.
    dp=[(i,0,0,i) for i in range(len(b)+1)]
    for i,word in enumerate(a,1):
        nextrow=[(i,0,i,0)]
        for j,hyp in enumerate(b,1):
            if word==hyp: nextrow.append(dp[j-1]);continue
            s,d,k=dp[j-1],dp[j],nextrow[j-1]
            nextrow.append(min((s[0]+1,s[1]+1,s[2],s[3]),(d[0]+1,d[1],d[2]+1,d[3]),
                               (k[0]+1,k[1],k[2],k[3]+1)))
        dp=nextrow
    edits,s,d,i=dp[-1]
    return {"wer":edits/len(a),"substitutions":s,"deletions":d,"insertions":i,"reference_words":len(a),"hypothesis":hypothesis}
def cer(reference:str,hypothesis:str)->float:
    """Character edit distance on same normalized text, spaces excluded."""
    a=list(norm_text(reference).replace(" ",""));b=list(norm_text(hypothesis).replace(" ",""))
    if not a:raise ValueError("CER undefined for empty reference")
    dp=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):
            nextrow.append(min(dp[j]+1,nextrow[j-1]+1,dp[j-1]+int(x!=y)))
        dp=nextrow
    return dp[-1]/len(a)
def cosine(a,b)->float:
    x=np.asarray(a,dtype=np.float64).ravel();y=np.asarray(b,dtype=np.float64).ravel()
    if x.shape!=y.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError("Invalid vectors")
    n=np.linalg.norm(x)*np.linalg.norm(y)
    if n==0: raise ValueError("Cosine undefined for zero vector")
    return float(np.clip(np.dot(x,y)/n,-1,1))
def real_time_factor(seconds:float,duration:float)->float:
    if seconds<0 or duration<=0 or not np.isfinite([seconds,duration]).all(): raise ValueError("Invalid RTF inputs")
    return seconds/duration

class NeuralEvaluator:
    """Lazy independently load optional neural metrics. Local-only by default; pin all revisions."""
    def __init__(self,config):
        self.config=config; self.models={};self.errors={}
    def _load(self,name):
        if name in self.models:return self.models[name]
        import torch
        device=self.config.get("device","cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("Evaluation GPU unavailable")
        local=not self.config.get("allow_download",False)
        if name=="wer":
            from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor,pipeline
            model_id=self.config.get("whisper_model_id","openai/whisper-large-v3"); rev=self.config.get("whisper_revision")
            if model_id not in {"openai/whisper-base","openai/whisper-large-v3"}:raise RuntimeError("Unsupported Whisper checkpoint")
            if not rev: raise RuntimeError("Pin Whisper revision")
            model=AutoModelForSpeechSeq2Seq.from_pretrained(model_id,revision=rev,local_files_only=local).to(device)
            processor=AutoProcessor.from_pretrained(model_id,revision=rev,local_files_only=local)
            obj=pipeline("automatic-speech-recognition",model=model,tokenizer=processor.tokenizer,
                         feature_extractor=processor.feature_extractor,device=device)
        elif name=="similarity":
            from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector
            model_id="microsoft/wavlm-base-plus-sv";rev=self.config.get("wavlm_revision")
            if not rev:raise RuntimeError("Pin WavLM revision")
            proc=Wav2Vec2FeatureExtractor.from_pretrained(model_id,revision=rev,local_files_only=local)
            model=WavLMForXVector.from_pretrained(model_id,revision=rev,local_files_only=local).to(device).eval()
            def obj(audio:Audio):
                x=resample(audio,16000)
                with torch.inference_mode():
                    return model(**proc(x.samples,sampling_rate=16000,return_tensors="pt").to(device)).embeddings.cpu().numpy()[0]
        elif name=="naturalness":
            # Use explicit reviewed local checkout, never automatic download/exec remote hub code.
            checkout=self.config.get("utmos_local_repo")
            if not checkout or not self.config.get("utmos_reviewed_revision"):
                raise RuntimeError("Provide reviewed local UTMOS checkout and pinned revision")
            model=torch.hub.load(str(Path(checkout).resolve()),"utmos22_strong",source="local",trust_repo=True)
            model=model.to(device).eval()
            def obj(audio:Audio):
                a=resample(audio,16000)
                with torch.inference_mode():
                    score=model(torch.from_numpy(a.samples).unsqueeze(0).to(device),16000)
                return float(score.detach().cpu().reshape(-1)[0])
        else: raise ValueError("Unknown metric")
        self.models[name]=obj;return obj
    def score(self,a:Audio,language:str,text:str,heldout:list[Path])->dict:
        result={"wer":None,"cer":None,"speaker_similarity":None,"predicted_naturalness":None,"metric_errors":{}}
        selected=self.config.get("metrics",[])
        for name in selected:
            try:
                if name=="naturalness" and language!="en":
                    result["metric_errors"][name]="NA for German: English-domain UTMOS22 not validated for this comparison"
                    continue
                obj=self._load(name)
                if name=="wer":
                    x=resample(a,16000)
                    hyp=obj({"array":x.samples,"sampling_rate":16000},
                         generate_kwargs={"language":{"de":"german","en":"english"}[language],"task":"transcribe"})["text"]
                    result.update(wer_details(text,hyp));result["cer"]=cer(text,hyp)
                elif name=="similarity":
                    if not heldout:raise ValueError("Independent same-speaker evaluation recordings required")
                    generated=obj(a)
                    refs=[cosine(generated,obj(load_audio(p))) for p in heldout]
                    result["speaker_similarity"]=float(np.mean(refs));result["heldout_pair_count"]=len(refs)
                elif name=="naturalness":
                    result["predicted_naturalness"]=obj(a)
            except Exception as exc:
                result["metric_errors"][name]=type(exc).__name__+": "+str(exc).split("\n")[0][:160]
        return result
# ==== End AI-generated ====
