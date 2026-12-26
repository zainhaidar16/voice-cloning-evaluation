# [AI] ChatGPT, 26 Dec 2026: matched phonemic-diversity feasibility design, independent of model scores. [/AI]
from pathlib import Path
import argparse,random,json,collections,itertools,math
import numpy as np
import pyarrow.parquet as pq
from phonemizer import phonemize
from phonemizer.separator import Separator
from phonemizer.backend.espeak.wrapper import EspeakWrapper
import espeakng_loader
from p1voice.manifest import load_manifest,authorize,sha256_file,norm_text
from p1voice.audio import load_audio,resample,trim,quality,Audio,save_wav
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('source',type=Path);p.add_argument('--seed',type=int,default=42);a=p.parse_args();ws=a.workspace.resolve();root=a.source.resolve();rng=random.Random(a.seed);original=json.loads((ws/'manifest.json').read_text());known={r['uid'] for r in original['utterances']};held={norm_text(r['transcript']) for r in original['utterances'] if r['split']=='evaluation'};test={norm_text(r['text']) for r in json.loads(Path('configs/test_sentences.json').read_text())['sentences']};base=original['utterances'][0];assert sha256_file(root)=='67d3178f642429688596fd4f3d197b9f202f709b0eb4f398d487ad6e24b9bbd7';f=pq.ParquetFile(root);meta=f.read(columns=['id','text','microphone','durationSeconds']).to_pylist();eligible=[i for i,r in enumerate(meta) if r['microphone']=='good_rodePodcaster' and 1.5<=float(r['durationSeconds'])<=6.5 and 'thorsten-'+r['id'] not in known and norm_text(r['text']) not in held|test and r['text'].strip().endswith('.')];chosen=set(rng.sample(eligible,min(len(eligible),160)));rows=[];start=0;audio_dir=ws/'thorsten-content';audio_dir.mkdir(exist_ok=True)
for b in f.iter_batches(batch_size=64,columns=['id','audio','text']):
 for i in sorted(chosen.intersection(range(start,start+len(b)))):
  x=b.slice(i-start,1).to_pylist()[0];uid='thorsten-'+x['id'];blob=x['audio']['bytes'];out=audio_dir/(uid+('.wav' if blob[:4]==b'RIFF' else '.flac'));out.write_bytes(blob);rows.append(dict(base,uid=uid,split='reference',audio=str(out.relative_to(ws)),transcript=x['text'],sha256=sha256_file(out)))
 start+=len(b)
manifest=ws/'content_manifest.json';manifest.write_text(json.dumps({'schema_version':1,'utterances':rows+[r for r in original['utterances'] if r['split']=='evaluation']},indent=2,ensure_ascii=False));eligible_rows=[r for r in load_manifest(manifest) if r.split=='reference'];EspeakWrapper.set_library(espeakng_loader.get_library_path());EspeakWrapper.set_data_path(espeakng_loader.get_data_path());phones=phonemize([r.transcript for r in eligible_rows],language='de',backend='espeak',separator=Separator(phone=' ',word=' | ',syllable=''),strip=True,preserve_punctuation=False,njobs=1);items=[]
for r,ph in zip(eligible_rows,phones):
 authorize(r,provider='local_preparation',hosted=False,permit_hosted=False,base=ws);raw=load_audio(r.audio);clean=trim(resample(raw,24000),-45);q=quality(clean,-45);rawq=quality(raw,-45)
 if 'clipping' in rawq['qc_flags'] or q['above_threshold_s']<.5:continue
 tokens=[v for v in ph.split() if v!='|'];items.append(dict(row=r,audio=clean,file=clean.duration,active=q['above_threshold_s'],words=len(norm_text(r.transcript).split()),phones=tokens))
print('candidate count',len(items),flush=True);out=ws/'content-references';out.mkdir(exist_ok=True);records=[];diagnostics=[]
# Same microphone, neutral statements, same utterance counts, near-identical active and file durations; match token counts while maximizing distinct-phone difference, no output-driven selection.
for target,count in [(10,4),(30,10)]:
 candidates=[];seen=set()
 for _ in range(120000):
  idx=tuple(sorted(rng.sample(range(len(items)),count)))
  if idx in seen:continue
  seen.add(idx);x=[items[i] for i in idx];act=sum(v['active'] for v in x)
  if abs(act-target)>.28:continue
  fl=sum(v['file'] for v in x);word=sum(v['words'] for v in x);ph=sum((v['phones'] for v in x),[]);unique=len(set(ph));candidates.append(dict(idx=idx,active=act,file=fl,words=word,phones=len(ph),unique=unique,ttr=unique/len(ph)))
 best=None
 for hi in sorted(candidates,key=lambda x:(-x['unique'],-x['ttr']))[:300]:
  for lo in sorted(candidates,key=lambda x:(x['unique'],x['ttr']))[:500]:
   if hi['unique']-lo['unique']<3 or set(hi['idx'])&set(lo['idx']):continue
   if abs(hi['active']-lo['active'])>.3 or abs(hi['file']-lo['file'])>.55 or abs(hi['words']-lo['words'])>max(2,.12*hi['words']) or abs(hi['phones']-lo['phones'])>max(4,.12*hi['phones']):continue
   score=(hi['unique']-lo['unique'],hi['ttr']-lo['ttr'],-abs(hi['file']-lo['file']),-abs(hi['active']-lo['active']))
   if best is None or score>best[0]:best=(score,hi,lo)
 if best is None:print('no matched pair',target,len(candidates),flush=True);continue
 for label,x in [('high',best[1]),('low',best[2])]:
  xs=[items[i] for i in x['idx']];au=Audio(np.concatenate([v['audio'].samples for v in xs]),24000);path=out/f'de_{target}s_{label}.wav';save_wav(au,path);q=quality(au,-45);records.append(dict(id=path.stem,dataset=base['dataset'],speaker_id=base['speaker_id'],language='de',kind='human',target_s=target,actual_s=au.duration,active_s=q['above_threshold_s'],selected_duration_s=x['active'],duration_basis='active',nested=False,nested_prefix_ids=[],path=path.name,sha256=sha256_file(path),utterance_ids=[v['row'].uid for v in xs],transcript=' '.join(v['row'].transcript for v in xs),sample_rate=24000,reference_qc=q,linguistic=dict(distinct_phones=x['unique'],phoneme_tokens=x['phones'],phone_ttr=x['ttr'],words=x['words']),seed=a.seed,duration_tolerance_s=.3,threshold_dbfs=-45,content_condition=label));diagnostics.append(dict(target_s=target,condition=label,active_s=x['active'],actual_s=au.duration,words=x['words'],phones=x['phones'],distinct_phones=x['unique'],phone_ttr=x['ttr'],utterances=count,eligible_combinations=len(candidates)))
(out/'references.json').write_text(json.dumps({'schema_version':1,'references':records,'failures':[]},indent=2,ensure_ascii=False));(out/'content_design.json').write_text(json.dumps({'dataset':base['dataset'],'language':'de','speaker':base['speaker_id'],'candidate_count':len(items),'microphone':'good_rodePodcaster','trial_conditions':diagnostics,'method':'eSpeak phonemization of source text; whole utterances selected independently of outputs; matched active/file lengths/count/word/phone totals; no shared high/low utterance within duration; one speaker, no causal or statistical generalization'},indent=2));print(json.dumps(diagnostics,indent=2),flush=True)
