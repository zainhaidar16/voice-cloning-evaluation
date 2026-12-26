# ==== AI-generated (ChatGPT, prompt: "Implement XTTS-v2 with explicit conditioning duration and license gate") ====
from __future__ import annotations
from importlib.metadata import version
from pathlib import Path
import numpy as np
from ..audio import Audio
from .base import Adapter,ModelUnavailable

class XTTS(Adapter):
    model_id="coqui/XTTS-v2"
    # Additional duration conditions requested by Zain; exploratory until verified live.
    allowed_s={5,10,15,20,30}
    def load(self):
        if self.config.get("noncommercial_license_reviewed") is not True:
            raise ModelUnavailable("Review and accept Coqui Public Model License for noncommercial research")
        ckpt=self.config.get("checkpoint_dir")
        revision=self.config.get("revision")
        if not ckpt or not revision: raise ModelUnavailable("Local pinned XTTS checkpoint directory and revision required")
        try:
            import torch
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts
        except ImportError as e: raise ModelUnavailable("Install maintained coqui-tts and PyTorch in its own env") from e
        device=self.config.get("device","cuda:0")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelUnavailable("XTTS CUDA requested but unavailable")
        if device=="cpu" and not self.config.get("explicit_cpu_trial",False):
            raise ModelUnavailable("Explicit CPU feasibility trial required")
        config=XttsConfig()
        config.load_json(str(Path(ckpt)/"config.json"))
        self.model=Xtts.init_from_config(config)
        self.model.load_checkpoint(config,checkpoint_dir=ckpt,eval=True,use_deepspeed=False)
        self.model.to(device)
        self.torch=torch; self.device=device
        self.settings={"device":device,"revision":revision,"gpt_cond_len":30,"gpt_cond_chunk_len":4,
                       "max_ref_length":30,"sound_norm_refs":False,"sample_rate":24000,
                       "temperature":0.65,"length_penalty":1.0,"repetition_penalty":10.0,
                       "top_k":50,"top_p":0.85}
        self.version=version("coqui-tts")
    def synchronize(self):
        if self.device.startswith("cuda"): self.torch.cuda.synchronize()
    def prepare_reference(self,audio,transcript):
        return self.model.get_conditioning_latents(audio_path=[str(audio)],max_ref_length=30,
                 gpt_cond_len=30,gpt_cond_chunk_len=4,sound_norm_refs=False)
    def generate(self,prompt,text,language,seed):
        self.torch.manual_seed(seed)
        if self.device.startswith("cuda"): self.torch.cuda.manual_seed_all(seed)
        latent,embedding=prompt
        result=self.model.inference(text,language,latent,embedding,temperature=.65,length_penalty=1.0,
                                   repetition_penalty=10.0,top_k=50,top_p=.85,enable_text_splitting=False)
        return Audio(np.asarray(result["wav"],dtype=np.float32),24000)
# ==== End AI-generated ====
