# [AI] ChatGPT, 26 Dec 2026: measured waveform QC; not a naturalness rating. [/AI]
from pathlib import Path
import argparse,json
from p1voice.audio import load_audio,quality
from p1voice.manifest import require_path,sha256_file
p=argparse.ArgumentParser();p.add_argument('run_dirs',nargs='+',type=Path);a=p.parse_args()
for d in a.run_dirs:
 f=d/'pilot.json';rows=json.loads(f.read_text());n=0
 for r in rows:
  if r.get('status')!='generated':continue
  q=require_path(d,r['output_audio_path']);assert sha256_file(q)==r['output_sha256'];r['output_qc']=quality(load_audio(q),-45);n+=1
 f.write_text(json.dumps(rows,ensure_ascii=False,indent=2));print(d,n,'quality measured')
