# ==== AI-generated (ChatGPT, prompt: "Implement explicit Voxtral public-reference capability gate according to vLLM Omni recipe") ====
from .base import Adapter,ModelUnavailable

class Voxtral(Adapter):
    model_id="mistralai/Voxtral-4B-TTS-2603"
    allowed_s=set()
    def load(self):
        raise ModelUnavailable("Reference cloning blocked: public Voxtral checkpoint lacks reference audio encoder weights. "
                               "Preset voices are not duration-dependent cloning. Await licensed supported encoder and local validation.")
    def prepare_reference(self,audio,transcript):
        raise ModelUnavailable("Public reference encoder unavailable")
    def generate(self,prompt,text,language,seed):
        raise ModelUnavailable("Public reference encoder unavailable")
# ==== End AI-generated ====
