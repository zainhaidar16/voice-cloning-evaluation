# [AI] ChatGPT, 2026-12-26: reproduce numeric results from the authorized local experiment. [/AI]
from pathlib import Path
import argparse,json,statistics
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
fields='model model_id language dataset speaker_id target_s actual_s active_s duration_basis test_id status output_audio_s generation_s rtf model_load_s reference_processing_s speaker_similarity heldout_pair_count wer cer substitutions deletions insertions reference_words predicted_naturalness metric_errors error'.split()
result={'type':'authorized local German pilot','basis':'total audio file duration (not active speech duration)','data_source':'Thorsten-Voice Neutral 2021.02, https://zenodo.org/records/5525342; informed donor statement https://community.mozilladatacollective.com/on-contributing-my-thorsten-voice-voice-datasets/', 'design':'one adult speaker, 5 novel test texts per reference duration; 8 distinct real held-out recordings; nested whole utterances; no hosted APIs', 'limitations':['German only; one speaker, cannot establish language-wide generalization.','Cosine similarity is not accuracy; WavLM is English-trained.','Whisper WER measures ASR disagreement, not human intelligibility.','German naturalness not measured; blinded listener rating required.','Reference file duration differs from active speech duration.','No different-speaker calibration.','Initial Qwen 0.6B Whisper pass omitted the explicit attention mask; check the run-level mask verification status.'], 'runs':{}}
for m in ('qwen06','xtts','qwen17'):
 d=a.root/m; f=d/'pilot.json'
 if not f.exists():continue
 rows=json.loads(f.read_text()); result['runs'][m]={'rows':[{k:r[k] for k in fields if k in r} for r in rows], 'duration_summary':[]}
 out=result['runs'][m];out['hardware']=rows[0].get('hardware');out['settings']=rows[0].get('generation_settings');out['generated']=sum(r['status']=='generated' for r in rows);out['expected']=25
 for n in (5,10,15,20,30):
  g=[r for r in rows if r['target_s']==n]; w=[r for r in g if r.get('wer') is not None]; s=[r['speaker_similarity'] for r in g if r.get('speaker_similarity') is not None]; t=[r['generation_s'] for r in g if r.get('generation_s') is not None]
  out['duration_summary'].append({'target_s':n,'generated':sum(r['status']=='generated' for r in g),'similarity_n':len(s),'wer_n':len(w),'mean_cosine':statistics.mean(s) if s else None,'corpus_wer':sum(r['substitutions']+r['deletions']+r['insertions'] for r in w)/sum(r['reference_words'] for r in w) if w else None,'mean_sentence_cer':statistics.mean(r['cer'] for r in w) if w else None,'mean_generation_s':statistics.mean(t) if t else None})
 f=d/'natural_similarity_controls.json'
 if f.exists():out['natural_similarity_control']=json.loads(f.read_text())
 f=d/'natural_asr_controls.json'
 if f.exists():
  w=json.loads(f.read_text());out['natural_asr_control']={'clip_count':len(w),'corpus_wer':sum(r['substitutions']+r['deletions']+r['insertions'] for r in w)/sum(r['reference_words'] for r in w),'mean_sentence_cer':statistics.mean(r['cer'] for r in w)}
 if (d/'attention_mask_verified').exists() or m in ('xtts','qwen17'):out['whisper_attention_mask']='explicit mask supplied for scored rows'
 else:out['whisper_attention_mask']='first-pass score; explicit mask rerun pending'
 w=[r for r in rows if r.get('wer') is not None];s=[r['speaker_similarity'] for r in rows if r.get('speaker_similarity') is not None];t=[r['generation_s'] for r in rows if r.get('generation_s') is not None]
 out['overall']={'mean_cosine':statistics.mean(s) if s else None,'similarity_n':len(s),'corpus_wer':sum(r['substitutions']+r['deletions']+r['insertions'] for r in w)/sum(r['reference_words'] for r in w) if w else None,'word_errors':sum(r['substitutions']+r['deletions']+r['insertions'] for r in w),'reference_words':sum(r['reference_words'] for r in w),'wer_n':len(w),'mean_generation_s':statistics.mean(t) if t else None,'mean_sentence_cer':statistics.mean(r['cer'] for r in w) if w else None}
a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
