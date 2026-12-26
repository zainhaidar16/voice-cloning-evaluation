# [AI] ChatGPT, 26 Dec 2026: prepare consented English reference/evaluation partitions, without choosing by model outcomes. [/AI]
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import argparse,itertools,json
from p1voice.audio import load_audio,resample,trim,quality
from p1voice.manifest import load_manifest,authorize,sha256_file,norm_text
from p1voice.references import prepare
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('source_dir',type=Path);p.add_argument('--permission-review',type=Path,required=True);p.add_argument('--allow-independent',action='store_true');a=p.parse_args();ws=a.workspace.resolve();root=a.source_dir.resolve();evidence=a.permission_review.resolve();assert root.is_relative_to(ws) and evidence.is_relative_to(ws) and evidence.is_file();trans=json.loads((root/'transcripts.json').read_text());speaker=trans['speaker'];clips=[]
for f,text in sorted(trans['transcripts'].items()):
 path=root/f;raw=load_audio(path);clean=trim(resample(raw,24000),-45);q=quality(clean,-45);assert 'clipping' not in quality(raw,-45)['qc_flags'];clips.append((path,text,clean.duration,q['above_threshold_s']))
assert len(clips)>=5;targets=[5,10,15,20,30];subs=[]
for k in range(1,len(clips)-1):
 for inds in itertools.combinations(range(len(clips)),k):
  dur=sum(clips[i][2] for i in inds);subs.append((frozenset(inds),dur))
by={t:[(inds,d) for inds,d in subs if abs(d-t)<=.3+1e-8] for t in targets}
# Find a complete strictly nested path, maximize held-outs then minimize total duration deviation.
paths=[([inds],abs(d-5)) for inds,d in by[5]]
for t in targets[1:]:paths=[(seq+[inds],err+abs(d-t)) for seq,err in paths for inds,d in by[t] if seq[-1]<inds]
nested=bool(paths);pairs=[]
if nested:
 seq,_=min(paths,key=lambda v:(len(v[0][-1]),v[1],sorted(v[0][-1])));refs=set(seq[-1]);held=set(range(len(clips)))-refs
else:
 if not a.allow_independent:raise SystemExit('No strict nested solution; independent option not authorized in this run')
 for n in (3,2):
  for h in itertools.combinations(range(len(clips)),n):
   refs=set(range(len(clips)))-set(h);chosen=[];err=0
   # Prefer paired primary 10/30 file conditions with the 10-second subset
   # retained as the exact audio prefix at 30 seconds; respect 30s cap.
   primary=[(abs(d10-10)+abs(d30-30),a10,a30) for a10,d10 in by[10] for a30,d30 in by[30] if a10<a30<=refs and d30<=30.00000001]
   if not primary:continue
   pe,s10,s30=min(primary,key=lambda v:(v[0],tuple(sorted(v[1])),tuple(sorted(v[2]))))
   for t in targets:
    if t in (10,30):chosen.append(s10 if t==10 else s30);continue
    eligible=[(abs(d-t),tuple(sorted(inds)),inds) for inds,d in by[t] if inds<=refs]
    if not eligible:break
    e,_,inds=min(eligible);err+=e;chosen.append(inds)
   if len(chosen)==5:pairs.append((err+pe,tuple(h),chosen))
  if pairs:break
 if not pairs:raise SystemExit('No independent solution with at least two heldout clips')
 _,h,seq=min(pairs,key=lambda v:(v[0],v[1]));held=set(h);refs=set(range(len(clips)))-held
print('speaker',speaker,'nested',nested,'held-out',sorted(i+1 for i in held),'reference plan',[sorted(i+1 for i in ns) for ns in seq],flush=True)
rows=[]
for i,(path,text,d,active) in enumerate(clips):
 if i not in refs|held:continue
 rows.append(dict(uid=path.stem,dataset='kzhou-voice-cloning-style-transfer',speaker_id=speaker,language='en',split='evaluation' if i in held else 'reference',audio=str(path.relative_to(ws)),transcript=text,sha256=sha256_file(path),source_url='https://huggingface.co/datasets/kzhou/voice_cloning_style_transfer',license='CC BY-NC 4.0; informed adult consent for non-commercial research voice cloning; no redistribution or identification',kind='human',consent=dict(voice_cloning=True,research=True,adult=True,withdrawn=False,license_allows_cloning=True,evidence_file=str(evidence.relative_to(ws)),evidence_sha256=sha256_file(evidence),authorized_hosted_providers=[])))
manifest=ws/f'english_manifest_{speaker}.json';manifest.write_text(json.dumps({'schema_version':1,'utterances':rows},indent=2));loaded=load_manifest(manifest);[authorize(r,provider='local_preparation',hosted=False,permit_hosted=False,base=ws) for r in loaded];out=ws/f'english_refs_{speaker}';out.mkdir(exist_ok=True)
# Existing prepare() deterministic fallback; verify and explicitly generate each preselected subset independently from authorized inputs. For nested path, assemble exact predicted nested choices using same provenance pipeline.
from p1voice.audio import Audio,save_wav
import numpy as np
base=[]
for t,inds in zip(targets,seq):
 chosen=[next(r for r in loaded if r.uid==clips[i][0].stem) for i in sorted(inds)];aud=[trim(resample(load_audio(r.audio),24000),-45) for r in chosen];a=Audio(np.concatenate([x.samples for x in aud]),24000);path=out/f'{speaker}_{t}s.wav';save_wav(a,path);q=quality(a,-45);prefix=base[-1]['utterance_ids'] if nested and base else (next(r['utterance_ids'] for r in base if r['target_s']==10) if t==30 else [])
 # Preserve actual audio order as prefix when selecting nested; order each new subset in reference order.
 if prefix:
  byid={r.uid:r for r in chosen};chosen=[byid[u] for u in prefix]+[r for r in chosen if r.uid not in prefix];aud=[trim(resample(load_audio(r.audio),24000),-45) for r in chosen];a=Audio(np.concatenate([x.samples for x in aud]),24000);save_wav(a,path);q=quality(a,-45)
 base.append(dict(id=path.stem,dataset='kzhou-voice-cloning-style-transfer',speaker_id=speaker,language='en',kind='human',target_s=t,actual_s=a.duration,active_s=q['above_threshold_s'],selected_duration_s=a.duration,duration_basis='file',nested=nested or t in (10,30),nested_prefix_ids=prefix,path=path.name,sha256=sha256_file(path),utterance_ids=[r.uid for r in chosen],transcript=' '.join(r.transcript for r in chosen),sample_rate=24000,reference_qc=q,linguistic={},seed=42,duration_tolerance_s=.3,threshold_dbfs=-45))
(out/'references.json').write_text(json.dumps({'schema_version':1,'references':base,'failures':[],'design':'all-five nested' if nested else 'primary 10/30 nested; 5/15/20 independent exploratory'},indent=2));print([(r['target_s'],r['actual_s'],r['active_s']) for r in base],flush=True)
