# [AI] ChatGPT, 2026-12-26. Reproduce the local conditioning experiment using an independently permission-checked manifest. [/AI]
import argparse
from pathlib import Path
import torch
from p1voice.runner import run
p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('references',type=Path);p.add_argument('config',type=Path);p.add_argument('results',type=Path);p.add_argument('--threads',type=int,default=6);a=p.parse_args()
torch.set_num_threads(a.threads)
rows=run(a.manifest,a.references,a.config,Path('configs/test_sentences.json'),a.results,allow_hosted=False)
print('DONE',len(rows),sum(r['status']=='generated' for r in rows),flush=True)
