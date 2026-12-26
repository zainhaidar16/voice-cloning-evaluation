# ==== AI-generated (ChatGPT, prompt: "Implement ElevenLabs IVC with paid-use, specific upload consent and no credential logging") ====
from __future__ import annotations
import os
from importlib.metadata import version
from urllib.parse import quote
import numpy as np
from ..audio import Audio
from .base import Adapter,ModelUnavailable

class ElevenLabs(Adapter):
    hosted=True
    model_id="eleven_multilingual_v2"
    # Additional duration conditions requested by Zain; exploratory until verified live.
    allowed_s={10,15,20,30}
    def load(self):
        if self.config.get("permit_hosted") is not True:
            raise ModelUnavailable("Hosted calls and spending require explicit approval")
        if not os.getenv("ELEVENLABS_API_KEY"):
            raise ModelUnavailable("ELEVENLABS_API_KEY unavailable")
        try: import requests
        except ImportError as e: raise ModelUnavailable("Install requests") from e
        self.session=requests.Session()
        self.session.headers.update({"xi-api-key":os.environ["ELEVENLABS_API_KEY"]})
        self.version=version("requests")
        self.settings={"provider":"ElevenLabs","model":"eleven_multilingual_v2","output_format":"pcm_24000",
                       "remove_background_noise":False,"effective_reference_cap_s":None,
                       "model_load_remote":None,"seed_support":"best effort","cleanup":"manual unless expressly enabled"}
        self.pending_voice_ids=[]
    def _checked(self,response):
        if not 200<=response.status_code<300:
            # Never include raw returned request details in errors/logs.
            raise RuntimeError(f"ElevenLabs API HTTP {response.status_code}")
        return response
    def prepare_reference(self,audio,transcript):
        with audio.open("rb") as stream:
            r=self.session.post("https://api.elevenlabs.io/v1/voices/add",
                files=[("files[]",("reference.wav",stream,"audio/wav"))],
                data={"name":"P1 research reference","remove_background_noise":"false"},timeout=(15,120))
        payload=self._checked(r).json()
        voice=str(payload["voice_id"])
        self.pending_voice_ids.append(voice)
        if payload.get("requires_verification") or payload.get("library_voice_match"):
            raise ModelUnavailable("Provider voice verification required; no bypass")
        return voice
    def generate(self,prompt,text,language,seed):
        r=self.session.post("https://api.elevenlabs.io/v1/text-to-speech/"+quote(prompt,safe=""),
             params={"output_format":"pcm_24000"},json={"text":text,"model_id":self.model_id,
             "seed":seed,"voice_settings":{"stability":0.5,"similarity_boost":0.75,
             "style":0,"use_speaker_boost":True}},timeout=(15,120))
        raw=self._checked(r).content
        if not raw or len(raw)%2: raise RuntimeError("Unexpected empty/truncated PCM")
        return Audio(np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768,24000)
    def close(self,prompt):
        if self.config.get("delete_created_voice_after_run",False):
            self._checked(self.session.delete("https://api.elevenlabs.io/v1/voices/"+quote(prompt,safe=""),timeout=(15,60)))
            self.pending_voice_ids.remove(prompt)
# ==== End AI-generated ====
