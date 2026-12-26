# ==== AI-generated (ChatGPT, prompt: "Test new recording UI and reference/held-out workflow without cloning a test fixture") ====
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from p1voice.microphone import add_recording, microphone_clips, duration_readiness, clear_recordings, DATASET
from p1voice.dashboard import inventory
from p1voice.manifest import load_manifest, authorize, GateError
from p1voice.references import prepare
from p1voice.runner import validate_reference

def wav(seconds, freq):
    """Non-speech test fixture only, never used for synthesis or evaluation."""
    out=io.BytesIO()
    t=np.arange(round(seconds*48000))/48000
    wavfile.write(out,48000,np.rint(5000*np.sin(2*np.pi*freq*t)).astype(np.int16))
    return out.getvalue()

class TestRecording(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.ws=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def save(self,seconds,freq,split,text,language="en"):
        return add_recording(self.ws,language,split,wav(seconds,freq),text,"test fixture",self_attested=True)
    def test_reference_and_evaluation_are_independent(self):
        self.save(10,110,"reference","A separate phrase for the reference sample.")
        self.save(20,130,"reference","Another separate phrase for the reference sample.")
        self.save(4,170,"evaluation","The library opens early on Monday morning.")
        rows,groups=inventory(self.ws/"manifest.json")
        self.assertTrue(groups[0]["authorized"])
        self.assertEqual(groups[0]["reference_clips"],2)
        self.assertEqual(groups[0]["heldout_clips"],1)
        clips=microphone_clips(self.ws,"en")
        self.assertEqual(duration_readiness(clips,[10,30],"file"),{10:10.,30:30.})
        result=prepare(rows,self.ws/"prepared",[10,30],manifest_base=self.ws,duration_basis="file",extras=False)
        self.assertEqual(len(result["references"]),2)
        by_uid={r.uid:r for r in rows}
        for ref in result["references"]:
            _,chosen=validate_reference(ref,by_uid,self.ws/"prepared")
            self.assertTrue(all(c.split=="reference" for c in chosen))
        self.assertEqual(result["references"][0]["utterance_ids"],result["references"][1]["nested_prefix_ids"])
        with self.assertRaises(GateError):
            authorize(rows[0],provider="elevenlabs",hosted=True,permit_hosted=True,base=self.ws)
    def test_rejects_duplicate_and_leakage(self):
        self.save(10,110,"reference","My original sentence.")
        with self.assertRaisesRegex(ValueError,"already"):
            self.save(10,110,"reference","A different transcript.")
        with self.assertRaisesRegex(ValueError,"must differ"):
            self.save(4,170,"evaluation","My original sentence.")
        with self.assertRaisesRegex(ValueError,"different text"):
            self.save(10,180,"reference","The library opens early on Monday morning.")
        self.assertEqual(len(load_manifest(self.ws/"manifest.json")),1)
    def test_unavailable_duration_and_clear_only_selected_language(self):
        self.save(11,110,"reference","A reference.")
        self.save(3,170,"evaluation","A different sentence.")
        self.save(10,200,"reference","Ein anderer Satz.","de")
        self.assertEqual(duration_readiness(microphone_clips(self.ws,"en"),[10],"file"),{10:None})
        clear_recordings(self.ws,"en")
        self.assertEqual(microphone_clips(self.ws,"en"),[])
        self.assertEqual(len(microphone_clips(self.ws,"de")),1)
        self.assertFalse((self.ws/"microphone"/"en").exists())
    def test_requires_self_attestation_and_valid_audio(self):
        with self.assertRaisesRegex(ValueError,"adult"):
            add_recording(self.ws,"en","reference",wav(10,110),"My words.","",self_attested=False)
        with self.assertRaisesRegex(ValueError,"valid WAV"):
            add_recording(self.ws,"en","reference",b"bad","My words.","",self_attested=True)

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest=None

@unittest.skipIf(AppTest is None,"Streamlit unavailable")
class TestMicrophoneUI(unittest.TestCase):
    def test_recording_source_and_real_ui_ingest(self):
        at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),default_timeout=45).run()
        self.assertFalse(at.exception)
        at.radio(key="sample_source").set_value("microphone").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.audio_input),1)
        self.assertTrue(at.button(key="run_real").disabled)
        at.selectbox[0].set_value("en").run()
        at.text_area(key="mic_text_en").set_value("An original reference phrase.").run()
        at.audio_input[0].set_value(("test.wav",wav(10,110),"audio/wav")).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.button(key="save_microphone").disabled)
        at.button(key="save_microphone").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.button(key="run_real").disabled)
        at.radio[1].set_value("evaluation").run()
        at.audio_input[0].set_value(("test-eval.wav",wav(4,170),"audio/wav")).run()
        at.button(key="save_microphone").click().run()
        self.assertFalse(at.exception)
        ws=Path(at.session_state["private_session_directory"].name)
        self.assertEqual(len(microphone_clips(ws,"en")),2)
        self.assertTrue(any("10 s reference ready" in e.value for e in at.success))
        at.button(key="clear_microphone").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(microphone_clips(ws,"en"),[])
        self.assertTrue(at.button(key="run_real").disabled)
        at.radio(key="sample_source").set_value("dataset").run()
        self.assertFalse(at.exception)
        self.assertFalse(at.button(key="setup_data").disabled)
        self.assertEqual(len(at.multiselect[0].options),6)
# ==== End AI-generated ====
