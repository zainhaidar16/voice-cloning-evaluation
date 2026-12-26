# [AI] Recreate the prior German pilot's deterministic 32-utterance source sample from its pinned public corpus. [/AI]
import argparse,hashlib,json,random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import pyarrow.parquet as pq
from p1voice.manifest import load_manifest,authorize,sha256_file
from p1voice.references import prepare
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('workspace',type=Path);p.add_argument('--permission-review',type=Path,required=True);a=p.parse_args();ws=a.workspace.resolve();root=a.source.resolve();evidence=a.permission_review.resolve();assert evidence.is_relative_to(ws) and evidence.is_file()
expected='67d3178f642429688596fd4f3d197b9f202f709b0eb4f398d487ad6e24b9bbd7';assert sha256_file(root)==expected
f=pq.ParquetFile(root);ids=random.Random(42).sample(range(f.metadata.num_rows),32);ref=set(ids[:24]);held=set(ids[24:]);wanted=ref|held; audio_dir=ws/'thorsten';audio_dir.mkdir(exist_ok=True,parents=True);rows=[];start=0
for batch in f.iter_batches(batch_size=64,columns=['id','audio','text']):
 for i in sorted(wanted.intersection(range(start,start+len(batch)))):
  x=batch.slice(i-start,1).to_pylist()[0];uid='thorsten-'+x['id'];b=x['audio']['bytes']; assert b[:4]==b'RIFF' or b[:4]==b'fLaC';ext='.wav' if b[:4]==b'RIFF' else '.flac';out=audio_dir/(uid+ext);out.write_bytes(b);rows.append(dict(uid=uid,dataset='thorsten-neutral-2021',speaker_id='donor-de-01',language='de',split='reference' if i in ref else 'evaluation',audio=str(out.relative_to(ws)),transcript=x['text'],sha256=sha256_file(out),source_url='https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full/tree/2b61b98fa8f99abd1ce1587b4bf413d6ebc217d5',license='CC0; affirmative local academic speech-synthesis permission reviewed',kind='human',consent=dict(voice_cloning=True,research=True,adult=True,withdrawn=False,license_allows_cloning=True,evidence_file=str(evidence.relative_to(ws)),evidence_sha256=sha256_file(evidence),authorized_hosted_providers=[])))
 start+=len(batch)
assert len(rows)==32;manifest=ws/'manifest.json';manifest.write_text(json.dumps({'schema_version':1,'utterances':rows},ensure_ascii=False,indent=2));loaded=load_manifest(manifest);[authorize(r,provider='local_preparation',hosted=False,permit_hosted=False,base=ws) for r in loaded];out=ws/'pilot-de'/'refs-file';r=prepare(loaded,out,[5,10,15,20,30],seed=42,extras=False,manifest_base=ws,duration_basis='file');print([(q['target_s'],q['actual_s'],q['active_s'],q['sha256']) for q in r['references']]);print('failures',r['failures']);print('sampled',len(rows))
