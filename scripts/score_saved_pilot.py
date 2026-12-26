# ==== AI-generated (ChatGPT, prompt: "Start the voice cloning experiments and evaluation") ====
"""Score saved, hash-verified authorized generated clips. CPU evaluators run in separate stages to avoid changing synthesis timing."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
from p1voice.audio import load_audio,resample
from p1voice.manifest import load_manifest,authorize,sha256_file,require_path,GateError
from p1voice.metrics import wer_details,cer,cosine
from p1voice.runner import save_results

def atomic_json(path,data):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));p.replace(path)

def check_rows(manifest,run_dir):
    source=load_manifest(manifest);rows=json.loads((run_dir/'pilot.json').read_text()); held={}
    for r in source:
        if r.split=='evaluation':
            authorize(r,provider='local_evaluation',hosted=False,permit_hosted=False,base=manifest.parent)
            held.setdefault((r.dataset,r.speaker_id,r.language),[]).append(r)
    for row in rows:
        if row.get('status')!='generated':continue
        key=(row['dataset'],row['speaker_id'],row['language']); group=held.get(key,[])
        if not group:raise GateError('Independent same-speaker heldout required')
        p=require_path(run_dir,row['output_audio_path'])
        if sha256_file(p)!=row['output_sha256']:raise GateError('Generated audio hash mismatch')
    return rows,held

def main():
    parser=argparse.ArgumentParser();parser.add_argument('manifest',type=Path);parser.add_argument('run_dirs',nargs='+',type=Path);parser.add_argument('--metric',choices=['wer','similarity'],required=True);parser.add_argument('--checkpoint',required=True,type=Path);parser.add_argument('--revision',required=True);parser.add_argument('--threads',type=int,default=6);args=parser.parse_args()
    torch.set_num_threads(args.threads); model_path=str(args.checkpoint.resolve());t=time.perf_counter()
    if args.metric=='wer':
        from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
        processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
        dtype=torch.bfloat16 if getattr(torch.cpu,'_is_avx512_bf16_supported',lambda:False)() else torch.float32
        model=AutoModelForSpeechSeq2Seq.from_pretrained(model_path,dtype=dtype,local_files_only=True).to('cpu').eval()
        def score(audio,language):
            aa=resample(audio,16000);x=processor(aa.samples,sampling_rate=16000,return_tensors='pt',return_attention_mask=True);x={k:(v.to(dtype) if k=='input_features' else v) for k,v in x.items()};
            with torch.inference_mode(): pred=model.generate(**x,language={'de':'german','en':'english'}[language],task='transcribe',return_timestamps=False,do_sample=False,max_new_tokens=128)
            return processor.batch_decode(pred,skip_special_tokens=True)[0]
    else:
        from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector
        processor=Wav2Vec2FeatureExtractor.from_pretrained(model_path,local_files_only=True)
        model=WavLMForXVector.from_pretrained(model_path,local_files_only=True).to('cpu').eval()
        def score(audio,language):
            aa=resample(audio,16000);x=processor(aa.samples,sampling_rate=16000,return_tensors='pt');
            with torch.inference_mode():v=model(**x).embeddings.cpu().numpy()[0]
            return v
    print('Evaluator loaded',args.metric,round(time.perf_counter()-t,2),'s',flush=True)
    cache={}
    for directory in args.run_dirs:
        rows,held=check_rows(args.manifest,directory);ctrl=[]; baseline={}
        for k,group in held.items():
            if k not in cache:
                vals=[]
                for clip in group:
                    p=clip.audio; a=load_audio(p); v=score(a,k[2]); vals.append(v)
                    if args.metric=='wer':ctrl.append(dict(dataset=k[0],speaker_id=k[1],language=k[2],clip_id=clip.uid,**wer_details(clip.transcript,v),cer=cer(clip.transcript,v)))
                if args.metric=='similarity':
                    pair=[cosine(vals[i],vals[j]) for i in range(len(vals)) for j in range(i+1,len(vals))];baseline={'dataset':k[0],'speaker_id':k[1],'language':k[2],'same_speaker_natural_mean':float(np.mean(pair)) if pair else None,'same_speaker_pairs':len(pair)}
                cache[k]=(vals,list(ctrl),dict(baseline))
            else: vals,ctrl,baseline=cache[k]
        if args.metric=='wer':atomic_json(directory/'natural_asr_controls.json',ctrl)
        else:atomic_json(directory/'natural_similarity_controls.json',baseline)
        for row in rows:
            if row.get('status')!='generated':continue
            if row.get('wer' if args.metric=='wer' else 'speaker_similarity') is not None:continue
            try:
                key=(row['dataset'],row['speaker_id'],row['language']);path=require_path(directory,row['output_audio_path']);t=time.perf_counter();v=score(load_audio(path),row['language'])
                if args.metric=='wer':row.update(wer_details(row['generated_sentence'],v),cer=cer(row['generated_sentence'],v),whisper_revision=args.revision,whisper_model='openai/whisper-large-v3',wer_scoring_s=time.perf_counter()-t)
                else:
                    row.update(speaker_similarity=float(np.mean([cosine(v,x) for x in cache[key][0]])),heldout_pair_count=len(cache[key][0]),wavlm_revision=args.revision,wavlm_model='microsoft/wavlm-base-plus-sv',similarity_scoring_s=time.perf_counter()-t,similarity_caveat='English-trained speaker model; within-language cosine only, not percentage identity')
                row.setdefault('metric_errors',{})['naturalness']='NA for German: human ratings required; UTMOS22 English-only' if row['language']=='de' else 'Human or validated naturalness evaluator required'
                row['metric_errors'].pop(args.metric,None)
            except Exception as e:row.setdefault('metric_errors',{})[args.metric]=f'{type(e).__name__}: {str(e).splitlines()[0][:140]}'
            save_results(rows,directory);print(directory.name,row['target_s'],row['test_id'],args.metric,row.get('wer' if args.metric=='wer' else 'speaker_similarity'),flush=True)
if __name__=='__main__':main()
# ==== End AI-generated ====
