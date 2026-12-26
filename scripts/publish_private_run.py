# ==== AI-generated (ChatGPT, prompt: "Start the voice cloning experiments and evaluation") ====
"""Register a verified private P1 pilot run in the existing Streamlit history; never publish externally."""
from pathlib import Path
import argparse, json, shutil
from p1voice.manifest import load_manifest,authorize,sha256_file,require_path
from p1voice.dashboard import write_json
from p1voice.runner import validate_reference

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('pilot',type=Path);p.add_argument('model',choices=['qwen06','qwen17','xtts']);args=p.parse_args();ws=args.workspace;pilot=args.pilot;source=load_manifest(ws/'manifest.json');by_uid={r.uid:r for r in source};refs=json.loads((pilot/'refs-file'/'references.json').read_text())['references'];raw=pilot/args.model;rows=json.loads((raw/'pilot.json').read_text());generated=[r for r in rows if r['status']=='generated'];assert generated
 for ref in refs:
    _,items=validate_reference(ref,by_uid,pilot/'refs-file')
    for r in items:authorize(r,provider=args.model,hosted=False,permit_hosted=False,base=ws)
 for r in generated:
    f=require_path(raw,r['output_audio_path']);assert sha256_file(f)==r['output_sha256']
 name={'qwen06':'qwen-0.6b','qwen17':'qwen-1.7b','xtts':'xtts'}[args.model]
 d=ws/'runs'/('20261226-local-de-file-'+args.model);d.mkdir(exist_ok=True,parents=True);shutil.copytree(pilot/'refs-file',d/'references',dirs_exist_ok=True);shutil.copytree(raw,d/'results',dirs_exist_ok=True);shutil.copy2(pilot/(args.model+'-config.json'),d/'config.json');shutil.copy2('configs/test_sentences.json',d/'sentences.json');groups={(r['dataset'],r['speaker_id'],r['language']) for r in generated};assert len(groups)==1;dataset,speaker,lang=groups.pop();write_json(d/'run.json',dict(run_id=d.name,created_utc=generated[0]['utc'],dataset=dataset,speaker_id=speaker,language=lang,models=[name],durations=sorted({r['target_s'] for r in rows}),duration_basis='file',seed=42,reference_count=len(refs),preparation_failures=0,status='finished' if len(rows)>=25 else 'partial',generated_count=len(generated),blocked_count=sum(r['status']=='blocked' for r in rows),failed_count=sum(r['status'] in ['failed','cleanup_failed'] for r in rows),manifest_sha256=sha256_file(ws/'manifest.json'),primary_conditions=[10,30],exploratory_conditions=[5,15,20],condition_note='common total-file-length pilot, separate from active speech',test_sentences_sha256=sha256_file(d/'sentences.json')));print('Registered',d.name,len(generated))
if __name__=='__main__':main()
# ==== End AI-generated ====
