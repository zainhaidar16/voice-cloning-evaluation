# [AI] Isolate model memory from the Streamlit session; no third-party synthesis requests. [/AI]
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from p1voice.dashboard import execute
p=argparse.ArgumentParser()
p.add_argument("--workspace",type=Path,required=True)
p.add_argument("--dataset",required=True);p.add_argument("--speaker",required=True);p.add_argument("--language",required=True)
p.add_argument("--models",nargs="+",required=True);p.add_argument("--durations",nargs="+",type=int,required=True)
p.add_argument("--basis",choices=["file","active"],required=True)
a=p.parse_args()
if not all(m=="qwen-0.6b-q4" for m in a.models):
    import torch
    torch.set_num_threads(2)
out=execute(a.workspace,(a.dataset,a.speaker,a.language),a.models,a.durations,a.basis,False,progress=lambda m:print(m,flush=True))
print("RUN_DIRECTORY="+str(out),flush=True)
