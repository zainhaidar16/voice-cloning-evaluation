# [AI] ChatGPT, 26 Dec 2026: export only observed numeric records for expanded pilot; no participant speech or transcripts. [/AI]
from pathlib import Path
import argparse,json,statistics,collections
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('output',type=Path);args=p.parse_args();ws=args.workspace
fields='model model_id language dataset speaker_id reference_id target_s actual_s active_s duration_basis test_id status output_audio_s generation_s rtf model_load_s reference_processing_s speaker_similarity heldout_pair_count wer cer substitutions deletions insertions reference_words predicted_naturalness output_qc metric_errors error stage'.split()
def summarize(rows):
 generated=[r for r in rows if r.get('status')=='generated'];w=[r for r in generated if r.get('wer') is not None];s=[r['speaker_similarity'] for r in generated if r.get('speaker_similarity') is not None];times=[r['generation_s'] for r in generated if r.get('generation_s') is not None];return dict(generated=len(generated),similarity_n=len(s),wer_n=len(w),mean_cosine=statistics.mean(s) if s else None,corpus_wer=sum(r['substitutions']+r['deletions']+r['insertions'] for r in w)/sum(r['reference_words'] for r in w) if w else None,mean_sentence_cer=statistics.mean(r['cer'] for r in w) if w else None,mean_generation_s=statistics.mean(times) if times else None,word_errors=sum(r['substitutions']+r['deletions']+r['insertions'] for r in w),reference_words=sum(r['reference_words'] for r in w))
result={'type':'Milestone 4 expansion measured checkpoint, 26 December 2026','original_german_baseline':'See german_pilot.json separately (75 complete earlier outputs)','human_ratings_received':0,'naturalness':'NA; human listener data not yet collected','notes':['No simulated results. Partial runs not equivalent to complete comparisons.','Chatterbox V3 paused after five 5-second reference outputs because one overlong clip generated many inserted words and CPU latency was high. Other durations not tested in this run.','German content pilot uses active speech, separate from total-file-length pilot. At 30s active the initial run was interrupted after over 3 minutes without an output; bounded follow-up uses max 256 new tokens and is a separate protocol.','English exploratory donor(s) are non-native English speakers, independent heldouts, no causal language claim.','WavLM English-trained; cosine not accuracy; ASR WER not human intelligibility.'],'runs':{}}
content=ws/'content-references/content_design.json';
if content.exists():result['content_design']=json.loads(content.read_text())
entries=[('chatter',ws/'pilot-de/chatter',25),('content_qwen06',ws/'content-pilot-qwen06',20),('content_qwen06_30_bounded',ws/'content-pilot-qwen06-30-bounded',10),('vox_initial',ws/'pilot-de/vox',25),('vox_bf16',ws/'pilot-de/vox-bf16',25)]+[(r.name,r,25) for pat in ('english-qwen06-*','english-qwen17-*','english-xtts-*') for r in ws.glob(pat)]
for k,d,n in entries:
 f=d/'pilot.json';
 if not f.exists():continue
 rows=json.loads(f.read_text());out={'expected':n,'rows':[{col:r[col] for col in fields if col in r} for r in rows],'overall':summarize(rows),'per_condition':[],'model_settings':next((r.get('generation_settings') for r in rows if r.get('generation_settings')),None)};groups=collections.defaultdict(list)
 for r in rows:groups[(r.get('reference_id'),r['target_s'])].append(r)
 for (rid,t),g in groups.items():out['per_condition'].append(dict(reference_id=rid,target_s=t,**summarize(g)))
 for name in ['natural_similarity_controls.json','natural_asr_controls.json']:
  q=d/name
  if q.exists():
   x=json.loads(q.read_text());out[name.removesuffix('.json')]=(x if isinstance(x,dict) else {'n':len(x),'corpus_wer':sum(r['substitutions']+r['deletions']+r['insertions'] for r in x)/sum(r['reference_words'] for r in x)})
 result['runs'][k]=out
for f in ws.glob('english_refs_*/references.json'):
 obj=json.loads(f.read_text());result.setdefault('english_reference_design',[]).append({'speaker':f.parent.name,'design':obj.get('design'),'nested':all(r.get('nested',False) for r in obj['references']),'durations':[dict(target_s=r['target_s'],actual_s=r['actual_s'],active_s=r['active_s'],utterance_count=len(r['utterance_ids'])) for r in obj['references']]})
args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
