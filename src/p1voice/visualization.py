# ==== AI-generated (ChatGPT, prompt: "Plot measured experimental metrics only; deny fake/blocked runs") ====
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

def plot_results(source:Path,out:Path)->list[Path]:
    """Plot only actual generated rows with available metric, never substitute zero for missing."""
    rows=json.loads(source.read_text())
    rows=[r for r in rows if r.get("status")=="generated" and r.get("output_audio_s",0)>0]
    if not rows:return []
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    made=[]
    for metric,label in [("speaker_similarity","Cosine similarity"),("wer","Word error rate"),
                         ("predicted_naturalness","Predicted naturalness (not human MOS)"),
                         ("generation_s","Generation wall time (s)"),("rtf","Real-time factor")]:
        groups=defaultdict(list)
        for r in rows:
            v=r.get(metric)
            if isinstance(v,(int,float)) and np.isfinite(v):
                groups[(r["model"],r["language"],r["target_s"])].append(v)
        if not groups:continue
        fig,ax=plt.subplots(figsize=(8,5))
        for model,lang in sorted({(m,l) for m,l,_ in groups}):
            x=sorted(t for m,l,t in groups if (m,l)==(model,lang))
            y=[np.mean(groups[(model,lang,t)]) for t in x]
            ax.plot(x,y,"o-",label=f"{model} / {lang}")
            for t,mean in zip(x,y):
                ax.annotate(f"n={len(groups[(model,lang,t)])}",(t,mean),xytext=(0,5),textcoords="offset points",ha="center",fontsize=8)
        ax.set(xlabel="Target reference duration (s; see run metadata)",ylabel=label,title=f"Observed pilot: {label}")
        ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
        p=out/f"{metric}.png";fig.savefig(p,dpi=180);plt.close(fig);made.append(p)
    return made
# ==== End AI-generated ====
