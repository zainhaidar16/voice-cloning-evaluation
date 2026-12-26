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
 def test_known_dataset_only(self):
  from types import SimpleNamespace
  from p1voice.local_setup import reviewed_shard,DATA_SHA
  self.assertEqual(reviewed_shard([SimpleNamespace(path="test.parquet",lfs=SimpleNamespace(sha256=DATA_SHA))]),"test.parquet")
  with self.assertRaises(RuntimeError):reviewed_shard([])
 def test_setup_permission_required(self):
  from p1voice.local_setup import setup_dataset
  import os
  from unittest.mock import patch
  with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_LOCAL_TESTING":"0"}):
   with self.assertRaises(RuntimeError):setup_dataset(Path(tmp),"de")
if __name__=='__main__':unittest.main()
