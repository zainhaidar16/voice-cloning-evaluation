# [AI] ChatGPT, 26 Dec 2026: balanced blind-trial planning only; no fabricated human ratings. [/AI]
from __future__ import annotations
import argparse, csv, hashlib, json, random
from pathlib import Path
from collections import Counter,defaultdict

def balanced_assignments(items,language,participants=15,seed=42):
    groups=defaultdict(list)
    for row in items:
        if row.get('language')!=language or row.get('status')!='generated':continue
        key=(row['model'],row['target_s'],row.get('content_condition','duration'));groups[key].append(row)
    cells=[]
    for k,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda x:x['test_id'])
        if len(rows)!=5 or len({r['test_id'] for r in rows})!=5:raise ValueError('Each experimental cell requires five distinct generated target texts')
        cells.append((k,rows))
    if not cells or participants%5:raise ValueError('Nonempty complete cells and listener count divisible by five required')
    private=[];public=[];rng=random.Random(seed)
    for l in range(participants):
        selected=[rows[(l+c)%5] for c,(key,rows) in enumerate(cells)]
        for _ in range(5000):
            rng.shuffle(selected)
            if all(a['test_id']!=b['test_id'] for a,b in zip(selected,selected[1:])):break
        else: raise ValueError('Could not generate non-adjacent target allocation')
        for n,r in enumerate(selected,1):
            trial=f'{language.upper()}-{l+1:02d}-{n:02d}';public.append(dict(listener_slot=f'{language.upper()}-{l+1:02d}',order_index=n,blind_trial_id=trial));private.append(dict(blind_trial_id=trial,model=r['model'],target_s=r['target_s'],test_id=r['test_id'],content_condition=r.get('content_condition','duration'),speaker_id=r['speaker_id'],planned_only=True))
    cnt=Counter((x['model'],x['target_s'],x['content_condition'],x['test_id']) for x in private);assert all(n==participants//5 for n in cnt.values())
    return public,private

def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--language',choices=['de','en'],default='de');args=p.parse_args();d=json.loads(args.results.read_text());items=[r for m in d['runs'].values() for r in m['rows']];public,private=balanced_assignments(items,args.language);args.out.mkdir(parents=True,exist_ok=True);write_csv(args.out/'blind_assignment_plan.csv',public,list(public[0]));write_csv(args.out/'private_blind_key_PLAN_ONLY.csv',private,list(private[0]));fields='blind_trial_id participant_pseudonym language proficiency age_18_plus consent_version consent_timestamp naturalness_1to5 intelligibility_1to5 similarity_1to5 replay_count response_time_s transcript_optional QC_flag'.split();write_csv(args.out/'ratings_blank.csv',[],fields);print('Planned ratings',len(public),'Actual ratings',0,'No audio included or shared')
if __name__=='__main__':main()
