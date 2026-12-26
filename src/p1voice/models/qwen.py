# ==== AI-generated (ChatGPT, prompt: "Implement Qwen3-TTS Base 0.6B/1.7B reference prompt reuse using official API") ====
from __future__ import annotations
from importlib.metadata import version
from pathlib import Path
import numpy as np
from ..audio import Audio
from ..manifest import sha256_file
from .base import Adapter,ModelUnavailable

class Qwen(Adapter):
    # Additional duration conditions requested by Zain; exploratory until verified live.
    allowed_s={5,10,15,20,30}
    def __init__(self,config):
        super().__init__(config)
        size=config.get("size","0.6B")
        if size not in {"0.6B","1.7B"}: raise ValueError("Invalid Qwen size")
        self.model_id=f"Qwen/Qwen3-TTS-12Hz-{size}-Base"
        self.max_new_tokens=int(self.config.get("max_new_tokens",2048))
        if not 1<=self.max_new_tokens<=2048: raise ModelUnavailable("Invalid generation cap")
    def load(self):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as e: raise ModelUnavailable("Install qwen-tts in a separate supported environment") from e
        device=self.config.get("device","cuda:0")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelUnavailable("Qwen CUDA requested but no GPU detected")
        if device=="cpu" and not self.config.get("explicit_cpu_trial",False):
            raise ModelUnavailable("CPU Qwen feasibility unverified; explicitly request CPU trial")
        revision=self.config.get("revision")
        if not revision: raise ModelUnavailable("Pin checkpoint revision before running")
        # Explicit CPU BF16 feasibility trial, not an implicit change of precision.
        cpu_dtype=self.config.get("cpu_dtype","float32")
        if cpu_dtype not in {"float32","bfloat16"}: raise ModelUnavailable("Unsupported CPU precision")
        if device=="cpu" and cpu_dtype=="bfloat16" and not getattr(torch.cpu,"_is_avx512_bf16_supported",lambda:False)():
            raise ModelUnavailable("CPU BF16 hardware capability not verified")
        dtype=(getattr(torch,cpu_dtype) if device=="cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
        local=self.config.get("checkpoint_dir")
        kwargs={"revision":revision} if not local else {"local_files_only":True}
        source=self.model_id
        if local:
            root=Path(local).resolve(); expected=self.config.get("checkpoint_sha256",{})
            required={"config.json","generation_config.json","merges.txt","model.safetensors","preprocessor_config.json","tokenizer_config.json","vocab.json","speech_tokenizer/config.json","speech_tokenizer/configuration.json","speech_tokenizer/model.safetensors","speech_tokenizer/preprocessor_config.json"}
            if not isinstance(expected,dict) or not required.issubset(expected):raise ModelUnavailable("Pinned local checkpoint requires all recorded SHA-256 digests")
            for name in sorted(required):
                f=(root/name).resolve()
                if not f.is_relative_to(root) or not f.is_file() or sha256_file(f)!=expected[name]:
                    raise ModelUnavailable("Local Qwen checkpoint integrity mismatch")
            source=str(root)
        self.model=Qwen3TTSModel.from_pretrained(source,device_map=device,dtype=dtype,attn_implementation="sdpa",**kwargs)
        self.torch=torch; self.device=device
        self.settings={"device":device,"dtype":str(dtype),"revision":revision,"attention":"sdpa",
                       "x_vector_only_mode":False,"max_new_tokens":self.max_new_tokens,"local_checkpoint":bool(local),
                       "effective_reference_cap_s":None}
        self.version=version("qwen-tts")
    def synchronize(self):
        if self.device.startswith("cuda"): self.torch.cuda.synchronize()
    def prepare_reference(self,audio:Path,transcript:str):
        if not transcript.strip(): raise ValueError("Qwen ICL requires actual reference transcript")
        return self.model.create_voice_clone_prompt(ref_audio=str(audio),ref_text=transcript,
                                                    x_vector_only_mode=False)
    def generate(self,prompt,text,language,seed):
        self.torch.manual_seed(seed)
        if self.device.startswith("cuda"): self.torch.cuda.manual_seed_all(seed)
        wavs,sr=self.model.generate_voice_clone(text=text,language={"de":"German","en":"English"}[language],
              voice_clone_prompt=prompt,max_new_tokens=self.max_new_tokens)
        return Audio(np.asarray(wavs[0],dtype=np.float32),int(sr))
# ==== End AI-generated ====
