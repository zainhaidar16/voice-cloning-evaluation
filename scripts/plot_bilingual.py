# [AI] Render genuine bilingual duration-pilot results and explicit scope. [/AI]
import argparse,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('german',type=Path);p.add_argument('expansion',type=Path);p.add_argument('out',type=Path);a=p.parse_args();de=json.loads(a.german.read_text())['runs'];ex=json.loads(a.expansion.read_text())['runs'];keys=['qwen06','qwen17','xtts'];labels={'qwen06':'Qwen 0.6B','qwen17':'Qwen 1.7B','xtts':'XTTS-v2'};col={'qwen06':'#11685B','qwen17':'#B7762C','xtts':'#64748B'};en={k:ex[f'english-{k}-speaker_050'] for k in keys};plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#1F342D','xtick.color':'#4C5B54','ytick.color':'#4C5B54'});fig=plt.figure(figsize=(10.5,13),facecolor='#F5F7F5');fig.text(.065,.961,'UNIVERSITY OF VIENNA / P1',fontsize=12,weight='bold',color='#11685B');fig.text(.065,.928,'Voice cloning: bilingual pilot',fontsize=24,weight='bold');fig.text(.065,.899,'150 full baseline clips · 3 models · 5 reference lengths',fontsize=12,color='#51635C');fig.text(.065,.877,'Separate German and English speakers; these are not matched language-effect estimates.',fontsize=10,color='#51635C')
ax=fig.add_axes([.065,.704,.87,.149]);ax.axis('off'); rows=[]
for m in keys:
 d=de[m]['overall'];e=en[m]['overall'];rows.append([labels[m],f"{d['mean_cosine']:.4f}",f"{100*d['corpus_wer']:.2f}%",f"{e['mean_cosine']:.4f}",f"{100*e['corpus_wer']:.2f}%"])
t=ax.table(cellText=rows,colLabels=['Model','DE cosine','DE WER','EN cosine','EN WER'],cellLoc='center',colLoc='center',colWidths=[.26,.185,.185,.185,.185],bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(11)
for (i,j),c in t.get_celld().items():c.set_edgecolor('#F5F7F5');c.set_facecolor('#DFEAE5' if i==0 else '#FFFFFF');c.set_text_props(weight='bold' if i==0 else 'normal',color='#21302A')
fig.text(.065,.690,'German (one donor)',fontsize=12,weight='bold');fig.text(.53,.690,'English (speaker 050)',fontsize=12,weight='bold')
for i,(lang,runs) in enumerate([('de',de),('en',en)]):
 for j,(metric,title) in enumerate([('mean_cosine','Voice similarity'),('corpus_wer','Word error rate (%)')]):
  ax=fig.add_axes([.095+i*.46,.45-j*.197,.39,.165],facecolor='#FFFFFF');ax.set_title(title,loc='left',pad=8,fontsize=11,weight='bold');ax.set_xticks([5,10,15,20,30]);ax.grid(axis='y',color='#E1E7E1');ax.set_axisbelow(True)
  for m in keys:
   run=runs[m];d=run['duration_summary'] if lang=='de' else run['per_condition'];x=sorted([row for row in d if row[metric] is not None],key=lambda q:q['target_s']);ax.plot([q['target_s'] for q in x],[q[metric]*(100 if j else 1) for q in x],'-o',label=labels[m],color=col[m],linewidth=2,markersize=4)
  ax.set_ylim((.935,.968) if lang=='de' and j==0 else (.79,.93) if j==0 else (0,10.5));
  if j:ax.set_xlabel('Reference file length (s)')
  else:ax.tick_params(axis='x',labelbottom=False)
  if i==0 and j==0:fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,.665),ncol=3,frameon=False,fontsize=9)
fig.text(.065,.195,'Recording content and additional models',fontsize=12,weight='bold');fig.text(.065,.171,'10s active: higher diversity 0% WER; lower diversity 4.76% WER.\n30s active: both 0% WER; two high-diversity outputs had excessive silence.\nChatterbox: 5 scored (one overgeneration); VoxCPM2: 6 scored (memory limited).',fontsize=10,linespacing=1.5,va='top')
fig.text(.065,.093,'Cosine is not accuracy. WER is an ASR measure. Different donors, reference designs,\nand held-out controls prevent a causal language comparison. Native-listener MOS pending.',fontsize=9.5,linespacing=1.4,va='top',color='#43564D');fig.text(.065,.027,'26 December 2026  |  [AI] chart generated from measured research results [/AI]',fontsize=8,color='#607067');fig.savefig(a.out,dpi=150,facecolor=fig.get_facecolor())
