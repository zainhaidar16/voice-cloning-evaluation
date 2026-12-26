# ==== AI-generated (ChatGPT; tests for requested Streamlit research dashboard) ====
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from p1voice.dashboard import (DURATIONS, config_for, plan, inventory, execute, history, metric_values)
from p1voice.manifest import GateError
from p1voice.smoke import smoke
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest=None

class ControllerTests(unittest.TestCase):
    def test_selectable_durations(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=config_for(Path(tmp));cfg["models"]["qwen-0.6b"]["revision"]="test-only"
            rows=plan(["qwen-0.6b","elevenlabs","voxtral"],DURATIONS,cfg)
            self.assertEqual(len(rows),15)
            self.assertEqual([x["target_s"] for x in rows if x["model"]=="qwen-0.6b"],list(DURATIONS))
            self.assertTrue(all(x["status"]=="Blocked" for x in rows if x["model"]!="qwen-0.6b"))
            self.assertEqual([x["target_s"] for x in rows if x["condition"]=="primary"][:2],[10,30])

    def test_synthetic_never_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws=Path(tmp);r=smoke(ws,DURATIONS)
            self.assertEqual(r["reference_count"],10)
            self.assertEqual(r["gate_records"],50)
            self.assertFalse(r["model_inference_performed"])
            self.assertIsNone(r["quality_metrics"])
            _,groups=inventory(ws/"synthetic_fixture"/"manifest.json")
            self.assertTrue(all(not g["authorized"] for g in groups))
            self.assertEqual(history(ws),[])
            with self.assertRaises(GateError):
                execute(ws/"synthetic_fixture",("nonidentifying_test_tones","en_fixture","en"),
                        ["qwen-0.6b"],[5,10],"file")

    def test_metrics_missing_not_zero(self):
        base=dict(model="qwen-0.6b",language="de",speaker_id="unit-test",target_s=10,test_id="1")
        # In-memory arithmetic fixture only; never saved or displayed as an experiment.
        rows=[dict(base,status="blocked",wer=0.1),dict(base,status="generated",wer=None),
              dict(base,status="generated",wer=0.25),dict(base,status="generated",wer=0.0)]
        self.assertEqual([r["value"] for r in metric_values(rows,"wer")],[25,0])
        self.assertEqual(metric_values(rows,"predicted_naturalness"),[])

@unittest.skipIf(AppTest is None,"Install dashboard extra to exercise UI")
class UITests(unittest.TestCase):
    def test_clean_dashboard_without_dataset(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_WORKSPACE":tmp,"P1_LOCAL_TESTING":"1"},clear=False):
            at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button(key="run_real").disabled)
            self.assertFalse(at.button(key="setup_data").disabled)
            self.assertEqual(len(at.sidebar.radio),0)
            at.selectbox[0].set_value("en").run()
            self.assertFalse(at.exception)
            self.assertFalse(at.button(key="setup_data").disabled)
            self.assertTrue(at.button(key="run_real").disabled)
            self.assertFalse(any("Current test output"==x.value for x in at.subheader))

    def test_web_mode_can_load_dataset_without_permission_checkbox(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_WORKSPACE":tmp,"P1_LOCAL_TESTING":"0"},clear=False):
            at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button(key="run_real").disabled)
            self.assertFalse(at.button(key="setup_data").disabled)
            at.selectbox[0].set_value("en").run()
            self.assertFalse(at.button(key="setup_data").disabled)

    def test_ignores_historical_runs(self):
        import json
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_WORKSPACE":tmp,"P1_LOCAL_TESTING":"1"},clear=False):
            d=Path(tmp)/"runs"/"OLD_TEST";d.mkdir(parents=True)
            (d/"run.json").write_text(json.dumps({"status":"finished"}))
            at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
            self.assertFalse(at.exception)
            self.assertFalse(any("Current test output"==x.value for x in at.subheader))
            self.assertNotIn("current_run",at.session_state)

if __name__=="__main__": unittest.main()
