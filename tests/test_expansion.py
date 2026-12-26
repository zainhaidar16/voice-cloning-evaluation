# [AI] Tests of new local adapter gates and real numeric pilot-based randomization; no dummy clinical or listener scores. [/AI]
import unittest,json,tempfile,sys
from pathlib import Path
from p1voice.models import adapter_for,ModelUnavailable
from p1voice.models.expanded import verified_local
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from listener_design import balanced_assignments
class ExpansionTests(unittest.TestCase):
 def test_no_unpinned_model_load(self):
  for name in ('chatterbox-v3','voxcpm2'):
   with self.assertRaises(ModelUnavailable):adapter_for(name,{}).load()
 def test_actual_balanced_plan(self):
  d=json.loads((ROOT/'results/metrics/german_pilot.json').read_text());rows=[r for d in d['runs'].values() for r in d['rows']];pub,priv=balanced_assignments(rows,'de');self.assertEqual(len(pub),225);self.assertEqual(len(priv),225);self.assertTrue(all(x['planned_only'] for x in priv));self.assertTrue(all('model' not in x for x in pub))
 def test_content_design(self):
  d=json.loads((ROOT/'results/metrics/german_content_design.json').read_text());self.assertEqual(len(d['trial_conditions']),4)
  for n in (10,30):
   hi,lo=[x for x in d['trial_conditions'] if x['target_s']==n];self.assertEqual(hi['utterances'],lo['utterances']);self.assertLessEqual(abs(hi['active_s']-lo['active_s']),.3);self.assertGreaterEqual(hi['distinct_phones']-lo['distinct_phones'],3)
if __name__=='__main__':unittest.main()
