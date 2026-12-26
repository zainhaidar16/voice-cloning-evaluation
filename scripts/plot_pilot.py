# [AI] ChatGPT, 26 December 2026. Render observed pilot metrics; no synthetic data. [/AI]
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('output',type=Path);a=p.parse_args();d=json.loads(a.results.read_text());runs=d['runs'];labels={'qwen06':'Qwen3-TTS 0.6B','qwen17':'Qwen3-TTS 1.7B','xtts':'XTTS-v2'};colors={'qwen06':'#11685B','qwen17':'#B7752C','xtts':'#65738B'};order=['qwen06','qwen17','xtts'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#21302A','axes.labelcolor':'#21302A','xtick.color':'#46554E','ytick.color':'#46554E'})
fig=plt.figure(figsize=(10.5,13),facecolor='#F5F7F5');fig.text(.075,.962,'UNIVERSITY OF VIENNA  /  P1',fontsize=12,weight='bold',color='#11685B');fig.text(.075,.924,'German voice cloning pilot',fontsize=27,weight='bold');fig.text(.075,.891,'3 local models  •  5 durations  •  75 measured recordings',fontsize=13,color='#51635C');fig.text(.075,.865,'One authorized German donor · total file duration · CPU inference',fontsize=10,color='#51635C')
ax=fig.add_axes([.075,.685,.87,.15]);ax.axis('off');rows=[]
for m in order:
 x=runs.get(m,{}).get('overall',{});v=lambda k,f:'N/A' if x.get(k) is None else format(x[k],f);rows.append([labels[m],v('mean_cosine','.3f'), 'N/A' if x.get('corpus_wer') is None else f"{100*x['corpus_wer']:.2f}%",v('mean_generation_s','.1f')+' s'])
t=ax.table(cellText=rows,colLabels=['Model','Voice similarity','Word error rate','Mean generation'],cellLoc='center',colLoc='center',colWidths=[.34,.22,.22,.22],bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(11)
for (i,j),c in t.get_celld().items():c.set_edgecolor('#F5F7F5');c.set_facecolor('#DFEAE5' if i==0 else '#FFFFFF');c.set_text_props(weight='bold' if i==0 else 'normal',color='#21302A');
for ix,(k,title,scale,ypos) in enumerate([('mean_cosine','Voice similarity · higher is better',1,.46),('corpus_wer','Word error rate (%) · lower is better',100,.235)]):
 ax=fig.add_axes([.115,ypos,.80,.17],facecolor='#FFFFFF');ax.set_title(title,loc='left',pad=10,weight='bold',fontsize=13);ax.set_xticks([5,10,15,20,30]);ax.set_xlabel('Reference recording length (seconds)' if ix else '');ax.grid(axis='y',color='#DFE6E0',linewidth=.8);ax.set_axisbelow(True)
 for m in order:
  x=runs.get(m,{}).get('duration_summary',[]);v=[q for q in x if q[k] is not None];ax.plot([q['target_s'] for q in v],[q[k]*scale for q in v],'-o',label=labels[m],color=colors[m],linewidth=2,markersize=6)
 if k=='mean_cosine':
  base=runs['qwen06']['natural_similarity_control']['same_speaker_natural_mean'];ax.axhline(base,color='#9CA9A3',linestyle='--',linewidth=1.2,label='Natural same-speaker mean');ax.set_ylim(.935,.968)
 else:ax.set_ylim(bottom=0)
 if ix==0:fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.515,.681),ncol=4,frameon=False,fontsize=9)
fig.text(.075,.145,'How to read the results',fontsize=14,weight='bold');fig.text(.075,.105,'Similarity is WavLM cosine, not a percentage of voice accuracy. WER is Whisper\nword edits divided by reference words; it is not human listening accuracy.\nOne speaker and five sentences per duration: descriptive pilot, not a general ranking.\nEnglish comparison and native-listener naturalness ratings are still outstanding.',fontsize=10.4,linespacing=1.55,va='top',color='#405348');fig.text(.075,.026,'26 DECEMBER 2026   •   Thorsten-Voice Neutral 2021.02   •   [AI] chart generated from measured results [/AI]',fontsize=8,color='#607067');fig.savefig(a.output,dpi=150,bbox_inches=None,facecolor=fig.get_facecolor())
