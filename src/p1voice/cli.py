# ==== AI-generated (ChatGPT, prompt: "Provide reproducible CLI for validate prepare run smoke and results") ====
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .manifest import load_manifest
from .references import prepare
from .runner import run,hardware
from .smoke import smoke

def main(argv=None):
    p=argparse.ArgumentParser(description="P1 reproducible voice-cloning workflow")
    sub=p.add_subparsers(dest="cmd",required=True)
    v=sub.add_parser("validate");v.add_argument("manifest",type=Path)
    pr=sub.add_parser("prepare");pr.add_argument("manifest",type=Path);pr.add_argument("output",type=Path)
    pr.add_argument("--durations",type=float,nargs="+",default=[10,30]);pr.add_argument("--sr",type=int,default=24000)
    pr.add_argument("--tolerance",type=float,default=.3);pr.add_argument("--threshold-dbfs",type=float,default=-45)
    pr.add_argument("--duration-basis",choices=["active","file"],default="active");pr.add_argument("--independent",action="store_true");pr.add_argument("--seed",type=int,default=42);pr.add_argument("--utterance-count",type=int);pr.add_argument("--no-extras",action="store_true")
    ru=sub.add_parser("run");ru.add_argument("manifest",type=Path);ru.add_argument("references",type=Path)
    ru.add_argument("config",type=Path);ru.add_argument("sentences",type=Path);ru.add_argument("output",type=Path)
    ru.add_argument("--allow-hosted",action="store_true",help="Require explicit permission and provider-specific consent before enabling")
    sm=sub.add_parser("smoke");sm.add_argument("output",type=Path)
    pl=sub.add_parser("plot");pl.add_argument("results",type=Path);pl.add_argument("output",type=Path)
    sub.add_parser("hardware")
    a=p.parse_args(argv)
    if a.cmd=="validate": result={"utterances":len(load_manifest(a.manifest)),"integrity":"verified","cloning_permission":"not implied"}
    elif a.cmd=="prepare":
        r=prepare(load_manifest(a.manifest),a.output,a.durations,seed=a.seed,sr=a.sr,
                  tolerance=a.tolerance,threshold_db=a.threshold_dbfs,extras=not a.no_extras,utterance_count=a.utterance_count,manifest_base=a.manifest.parent,nested=not a.independent,duration_basis=a.duration_basis)
        result={"references":len(r["references"]),"failures":r["failures"]}
    elif a.cmd=="run":
        r=run(a.manifest,a.references,a.config,a.sentences,a.output,allow_hosted=a.allow_hosted)
        result={"records":len(r),"generated":sum(x["status"]=="generated" for x in r),"blocked":sum(x["status"]=="blocked" for x in r),
                "failed":sum(x["status"] in {"failed","cleanup_failed"} for x in r)}
    elif a.cmd=="smoke": result=smoke(a.output)
    elif a.cmd=="plot":
        from .visualization import plot_results
        result={"figures":[str(p) for p in plot_results(a.results,a.output)]}
    else: result=hardware()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if a.cmd=="run" and not result["generated"]:return 2
    if a.cmd=="prepare" and result["references"]==0:return 2
    return 0
if __name__=="__main__": raise SystemExit(main())
# ==== End AI-generated ====
