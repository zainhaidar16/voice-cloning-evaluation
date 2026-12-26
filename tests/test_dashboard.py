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
    def test_all_pages_and_safe_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_WORKSPACE":tmp},clear=False):
            at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button(key="run_real").disabled)
            self.assertEqual(at.multiselect[0].value,list(DURATIONS))
            at.multiselect[0].set_value([5,20]).run()
            at.multiselect[1].set_value(["voxtral","elevenlabs"]).run()
            self.assertTrue(at.button(key="run_real").disabled)
            self.assertFalse(at.exception)
            at.sidebar.radio[0].set_value("Results").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("No real experiments" in item.value or "No private audio runs" in item.value for item in at.info))
            at.sidebar.radio[0].set_value("Data & method").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Public availability is not permission" in x.value for x in at.warning))
            at.sidebar.radio[0].set_value("System check").run()
            self.assertFalse(at.exception)
            at.button(key="run_smoke").click().run()
            self.assertFalse(at.exception)
            labels={m.label:m.value for m in at.metric}
            self.assertEqual(labels["Prepared references"],"10")
            self.assertEqual(labels["Blocked unauthorized calls"],"50")
            at.sidebar.radio[0].set_value("Results").run()
            self.assertTrue(any("No real experiments" in item.value or "No private audio runs" in item.value for item in at.info))


    def test_result_rendering_with_isolated_mock_records(self):
        # Temporary UI unit-test records; not observed model output; automatically deleted.
        import json
        from p1voice.runner import save_results
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"P1_WORKSPACE":tmp},clear=False):
            d=Path(tmp)/"runs"/"UNIT_TEST_ONLY"
            d.mkdir(parents=True)
            (d/"run.json").write_text(json.dumps(dict(dataset="UNIT_TEST_ONLY",speaker_id="unit-test",
                 language="en",duration_basis="file",seed=42,status="finished",manifest_sha256="unit-test")))
            rows=[dict(status="generated",model="qwen-0.6b",dataset="UNIT_TEST_ONLY",speaker_id="unit-test",
                       language="en",duration_basis="file",target_s=10,test_id="en1",generated_sentence="Test fixture only",
                       speaker_similarity=0.25,wer=0.5,cer=None,predicted_naturalness=None,
                       generation_s=1.5,rtf=0.5,metric_errors={"naturalness":"test only"},reference_id="missing")]
            save_results(rows,d/"results")
            at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
            at.sidebar.radio[0].set_value("Results").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Audio playback blocked" in x.value for x in at.warning))
            self.assertEqual(next(x.value for x in at.metric if x.label=="Speaker similarity"),"0.250")
            self.assertEqual(next(x.value for x in at.metric if x.label=="Predicted naturalness"),"Not available")
            self.assertEqual(next(x.value for x in at.metric if x.label=="Word error rate"),"50.00%")

if __name__=="__main__": unittest.main()
# ==== End AI-generated ====
