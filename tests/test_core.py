# ==== AI-generated (ChatGPT, prompt: "Offline automated tests: integrity, audio, references, linguistics, metric math, mocked adapters and pipeline gate") ====
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from scipy.io import wavfile
from p1voice.audio import Audio,active_frames,load_audio,resample,trim,quality,save_wav
from p1voice.manifest import load_manifest,sha256_file,norm_text,authorize,GateError
from p1voice.references import select_whole,prepare
from p1voice.metrics import wer_details,cer,cosine,real_time_factor,NeuralEvaluator
from p1voice.linguistics import analyze,sentence_type
from p1voice.models import adapter_for,ModelUnavailable
from p1voice.runner import validate_reference,run,_check_config
from p1voice.smoke import smoke

class Core(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def audio(self,seconds=1,sr=16000,f=200):
        return Audio((.1*np.sin(2*np.pi*f*np.arange(round(sr*seconds))/sr)).astype(np.float32),sr)
    def manifest(self,*,kind="synthetic_fixture"):
        rows=[]
        for i in range(3):
            p=self.base/f"{i}.wav";save_wav(self.audio(5,f=200+i*13),p)
            rows.append(dict(uid=str(i),dataset="unit-test",speaker_id="fixture",language="de",
                             split="reference" if i<2 else "evaluation",audio=p.name,
                             transcript=f"Testetikett {i}",sha256=sha256_file(p),source_url="test fixture",
                             license="nonhuman test tone",kind=kind,consent={}))
        path=self.base/"manifest.json";path.write_text(json.dumps({"schema_version":1,"utterances":rows}))
        return path,rows
    def write_manifest(self,path,rows):
        path.write_text(json.dumps({"schema_version":1,"utterances":rows}))
    def test_wav_roundtrip(self):
        p=self.base/"a.wav";a=self.audio()
        save_wav(a,p);read=load_audio(p)
        self.assertEqual(read.sr,16000);self.assertEqual(read.duration,1);self.assertLess(np.max(abs(read.samples-a.samples)),5e-5)
    def test_unsigned_mono(self):
        p=self.base/"uint.wav";wavfile.write(p,8000,np.array([[128,128],[0,255]],dtype=np.uint8))
        r=load_audio(p);self.assertEqual(r.samples.ndim,1);self.assertEqual(r.samples[0],0)
    def test_stereo_to_mono(self):
        p=self.base/"stereo.wav";wavfile.write(p,8000,np.array([[1000,3000],[-1000,-3000]],dtype=np.int16))
        np.testing.assert_allclose(load_audio(p).samples,np.array([2000,-2000])/32768)
    def test_resample_duration(self):
        a=resample(self.audio(1.5,22050),24000);self.assertEqual(a.sr,24000);self.assertEqual(len(a.samples),36000)
    def test_trim_boundaries(self):
        a=self.audio();x=np.pad(a.samples,(1600,3200));t=trim(Audio(x,a.sr))
        self.assertEqual(t.duration,1)
    def test_trim_preserve_interior(self):
        a=self.audio();x=np.concatenate([np.zeros(1600),a.samples,np.zeros(1600),a.samples,np.zeros(1600)])
        self.assertAlmostEqual(trim(Audio(x,a.sr)).duration,2.1)
    def test_reject_silence(self):
        with self.assertRaises(ValueError):trim(Audio(np.zeros(100),16000))
    def test_invalid_audio(self):
        with self.assertRaises(ValueError):save_wav(Audio(np.array([np.nan]),24000),self.base/"x.wav")
    def test_quality_clip(self):self.assertIn("clipping",quality(Audio(np.ones(24000),24000))["qc_flags"])
    def test_quality_short_final_frame(self):
        a=Audio(np.ones(241,dtype=np.float32)*.1,24000)
        self.assertAlmostEqual(quality(a)["above_threshold_s"],a.duration)
    def test_manifest_good(self):
        p,_=self.manifest();self.assertEqual(len(load_manifest(p)),3)
    def test_manifest_bad_hash(self):
        p,rows=self.manifest();rows[0]["sha256"]="a"*64;self.write_manifest(p,rows)
        with self.assertRaises(GateError):load_manifest(p)
    def test_manifest_duplicate(self):
        p,rows=self.manifest();rows.append(rows[0]);self.write_manifest(p,rows)
        with self.assertRaises(GateError):load_manifest(p)
    def test_manifest_leakage(self):
        p,rows=self.manifest();rows[2]["transcript"]="TESTETIKETT 0!";self.write_manifest(p,rows)
        with self.assertRaises(GateError):load_manifest(p)
    def test_manifest_escape(self):
        p,rows=self.manifest();rows[0]["audio"]="../not_allowed.wav";self.write_manifest(p,rows)
        with self.assertRaises(GateError):load_manifest(p)
    def test_manifest_empty_transcript(self):
        p,rows=self.manifest();rows[0]["transcript"]="...";self.write_manifest(p,rows)
        with self.assertRaises(GateError):load_manifest(p)
    def test_consent_required(self):
        p,_=self.manifest(kind="human")
        with self.assertRaises(GateError):authorize(load_manifest(p)[0],provider="xtts",hosted=False,permit_hosted=False,base=self.base)
    def test_consent_mock_evidence(self):
        # Tests only declaration plumbing using synthetic fixture pretending to be human; no model executed.
        p,_=self.manifest();r=load_manifest(p)[0];e=self.base/"mock_evidence.txt";e.write_text("MOCK TEST ONLY, NOT CONSENT")
        c={"adult":True,"voice_cloning":True,"research":True,"withdrawn":False,"license_allows_cloning":True,
           "evidence_file":e.name,"evidence_sha256":sha256_file(e),"authorized_hosted_providers":["elevenlabs"]}
        fake=replace(r,kind="human",consent=c)
        authorize(fake,provider="qwen-0.6b",hosted=False,permit_hosted=False,base=self.base)
        with self.assertRaises(GateError):authorize(fake,provider="elevenlabs",hosted=True,permit_hosted=False,base=self.base)
        authorize(fake,provider="elevenlabs",hosted=True,permit_hosted=True,base=self.base)
        with self.assertRaises(GateError):authorize(fake,provider="other",hosted=True,permit_hosted=True,base=self.base)
        e.write_text("Changed")
        with self.assertRaises(GateError):authorize(fake,provider="elevenlabs",hosted=True,permit_hosted=True,base=self.base)
    def test_fixture_cannot_clone(self):
        p,_=self.manifest()
        with self.assertRaises(GateError):authorize(load_manifest(p)[0],provider="xtts",hosted=False,permit_hosted=False,base=self.base)
    def test_human_preparation_requires_consent(self):
        p,_=self.manifest(kind="human")
        r=prepare(load_manifest(p),self.base/"refs",[10],extras=False,manifest_base=p.parent)
        self.assertEqual(len(r["references"]),0);self.assertGreater(len(r["failures"]),0)
    def test_whole_utterances(self):
        items=[("a",4),("b",6),("c",5),("d",5)]
        chosen=select_whole(items,10,.01,42)
        self.assertEqual(sum(dict(items)[x] for x in chosen),10)
        self.assertEqual(chosen,select_whole(items[::-1],10,.01,42))
    def test_whole_utterance_count(self):
        chosen=select_whole([("a",10),("b",5),("c",5)],10,.01,42,2)
        self.assertEqual(set(chosen),{"b","c"})
    def test_no_feasible_subset(self):
        with self.assertRaises(ValueError):select_whole([("a",3)],10,.1,1)
    def test_provenance(self):
        p,_=self.manifest();rows=load_manifest(p)
        r=prepare(rows,self.base/"refs",[10],extras=False)
        path,chosen=validate_reference(r["references"][0],{x.uid:x for x in rows},self.base/"refs")
        self.assertEqual(len(chosen),2);self.assertEqual(load_audio(path).duration,10)
    def test_provenance_tamper(self):
        p,_=self.manifest();rows=load_manifest(p)
        r=prepare(rows,self.base/"refs",[10],extras=False)["references"][0]
        path=self.base/"refs"/r["path"];save_wav(self.audio(10,24000,444),path);r["sha256"]=sha256_file(path)
        with self.assertRaises(GateError):validate_reference(r,{x.uid:x for x in rows},self.base/"refs")
    def test_linguistic_unavailable(self):
        r=analyze(["Ein guter Test.","Was ist das?"],"de",extras=False)
        self.assertEqual(r["word_count"],6);self.assertEqual(r["sentence_types"]["question"],1);self.assertIsNone(r["phonemes"])
    def test_sentence_heuristics(self):
        self.assertEqual(sentence_type("Open the door."),"possible_command")
        self.assertEqual(sentence_type("Was für ein Tag!"),"exclamation_or_command")
    def test_wer_identity(self):self.assertEqual(wer_details("Guten Tag!","guten tag")["wer"],0)
    def test_wer_changes(self):
        r=wer_details("one two three","one four three five")
        self.assertAlmostEqual(r["wer"],2/3);self.assertEqual(r["substitutions"]+r["deletions"]+r["insertions"],2)
    def test_wer_empty(self):
        with self.assertRaises(ValueError):wer_details("","something")
    def test_wer_over_one(self):self.assertEqual(wer_details("a","b c d")["wer"],3)
    def test_cer_preserves_german(self):
        self.assertAlmostEqual(cer('Straße','Strasse'),2/6)
        self.assertEqual(cer('Guten Tag!','guten tag'),0)
    def test_german_utmos_na(self):
        e=NeuralEvaluator({'metrics':['naturalness']});e._load=Mock(side_effect=RuntimeError('must not load'))
        r=e.score(self.audio(),'de','Satz',[])
        self.assertIsNone(r['predicted_naturalness']);e._load.assert_not_called();self.assertIn('NA for German',r['metric_errors']['naturalness'])
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,0],[1,1]),2**-.5)
        self.assertAlmostEqual(cosine([1,0],[-1,0]),-1)
    def test_cosine_zero(self):
        with self.assertRaises(ValueError):cosine([0,0],[1,0])
    def test_rtf(self):
        self.assertEqual(real_time_factor(2,4),.5)
        with self.assertRaises(ValueError):real_time_factor(2,0)
    def test_config(self):
        with self.assertRaises(ValueError):_check_config({"models":{"unknown":{}}})
    def test_voxtral_explicit_capability_gate(self):
        with self.assertRaises(ModelUnavailable):adapter_for("voxtral",{}).load()
    def test_elevenlabs_disabled(self):
        with self.assertRaises(ModelUnavailable):adapter_for("elevenlabs",{}).load()
    def test_xtts_license_gate(self):
        with self.assertRaises(ModelUnavailable):adapter_for("xtts",{}).load()
    def test_qwen_mock_prompt(self):
        model=adapter_for("qwen-0.6b",{});model.model=Mock()
        model.prepare_reference(Path("mock.wav"),"Test")
        model.model.create_voice_clone_prompt.assert_called_once_with(ref_audio="mock.wav",ref_text="Test",x_vector_only_mode=False)
        with self.assertRaises(ValueError):model.prepare_reference(Path("mock.wav"),"")
    def test_qwen_mock_generation(self):
        m=adapter_for("qwen-1.7b",{});m.model=Mock();m.model.generate_voice_clone.return_value=([np.zeros(24000)],24000)
        m.torch=Mock();m.device="cpu"
        a=m.generate("mock","Guten Tag","de",3);self.assertEqual(a.duration,1)
        m.model.generate_voice_clone.assert_called_once_with(text="Guten Tag",language="German",voice_clone_prompt="mock",max_new_tokens=2048)
    def test_xtts_mock_latents(self):
        m=adapter_for("xtts",{});m.model=Mock();m.prepare_reference(Path("mock.wav"),"ignored")
        m.model.get_conditioning_latents.assert_called_once_with(audio_path=["mock.wav"],max_ref_length=30,gpt_cond_len=30,gpt_cond_chunk_len=4,sound_norm_refs=False)
    def test_elevenlabs_mock_pcm(self):
        m=adapter_for("elevenlabs",{});m.session=Mock()
        m.session.post.return_value=Mock(status_code=200,content=np.zeros(24000,dtype="<i2").tobytes())
        a=m.generate("testvoice","Test","de",42);self.assertEqual(a.duration,1)
        self.assertIn("pcm_24000",str(m.session.post.call_args))
    def test_elevenlabs_mock_verification(self):
        m=adapter_for("elevenlabs",{});m.session=Mock();m.pending_voice_ids=[]
        m.session.post.return_value=Mock(status_code=200);m.session.post.return_value.json.return_value={"voice_id":"fake","requires_verification":True}
        p=self.base/"fake.wav";save_wav(self.audio(),p)
        with self.assertRaises(ModelUnavailable):m.prepare_reference(p,"dummy")
    def test_end_to_end_smoke(self):
        result=smoke(self.base/"smoke")
        self.assertEqual(result["reference_count"],4);self.assertEqual(result["gate_records"],20)
        self.assertFalse(result["model_inference_performed"])
        self.assertIsNone(result["quality_metrics"])
if __name__=="__main__":unittest.main()
# ==== End AI-generated ====
