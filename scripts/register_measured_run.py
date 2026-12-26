# [AI] Register only verified local, permission-gated measured outputs for private Streamlit review. [/AI]
from pathlib import Path
import argparse,json,shutil,re
from p1voice.manifest import load_manifest,authorize,sha256_file,require_path,GateError
from p1voice.runner import validate_reference
from p1voice.dashboard import write_json
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('manifest',type=Path);p.add_argument('refs',type=Path);p.add_argument('run',type=Path);p.add_argument('run_id');p.add_argument('--expected',type=int,required=True);p.add_argument('--description',default='Local academic measured run');a=p.parse_args();ws=a.workspace.resolve();manifest=a.manifest.resolve();assert manifest.is_relative_to(ws);refs_file=a.refs.resolve();raw=a.run.resolve();assert raw.is_relative_to(ws) and refs_file.is_relative_to(ws);assert re.fullmatch(r'[a-zA-Z0-9_-]+',a.run_id);rows=load_manifest(manifest);by={r.uid:r for r in rows};refs=json.loads(refs_file.read_text());by_ref={x['id']:x for x in refs['references']};results=json.loads((raw/'pilot.json').read_text());generated=[r for r in results if r.get('status')=='generated'];assert generated;groups={(r['dataset'],r['speaker_id'],r['language']) for r in generated};assert len(groups)==1;dataset,speaker,lang=groups.pop();used={r['reference_id'] for r in generated};valid=[]
for k in sorted(used):
 ref=by_ref[k];path,source=validate_reference(ref,by,refs_file.parent)
 for r in source:authorize(r,provider='local_evaluation',hosted=False,permit_hosted=False,base=manifest.parent)
 valid.append((ref,path))
for r in generated:
 f=require_path(raw,r['output_audio_path']);assert sha256_file(f)==r['output_sha256'];assert r['reference_sha256']==by_ref[r['reference_id']]['sha256']
d=ws/'runs'/a.run_id;(d/'references').mkdir(parents=True,exist_ok=True);shutil.copytree(raw,d/'results',dirs_exist_ok=True);write_json(d/'references'/'references.json',dict(schema_version=1,references=[r for r,_ in valid],failures=refs.get('failures',[])))
for r,pth in valid:shutil.copy2(pth,d/'references'/r['path'])
write_json(d/'run.json',dict(run_id=a.run_id,created_utc=generated[0]['utc'],dataset=dataset,speaker_id=speaker,language=lang,models=sorted({r['model'] for r in generated}),durations=sorted({r['target_s'] for r in generated}),duration_basis=generated[0]['duration_basis'],seed=generated[0]['seed'],status='finished' if len(generated)==a.expected else 'partial',expected=a.expected,generated_count=len(generated),manifest_relative=str(manifest.relative_to(ws)),manifest_sha256=sha256_file(manifest),condition_note=a.description));print('Registered',d.name,len(generated))
