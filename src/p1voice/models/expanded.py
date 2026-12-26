# [AI] ChatGPT, 26 December 2026: add two local-only consent-gated benchmark adapters. [/AI]
from pathlib import Path
from importlib.metadata import version
import numpy as np
from ..audio import Audio
from ..manifest import sha256_file
from .base import Adapter,ModelUnavailable

def verified_local(config,required):
    root=config.get('checkpoint_dir'); rev=config.get('revision'); expected=config.get('checkpoint_sha256',{})
    if not root or not rev or not set(required).issubset(expected):raise ModelUnavailable('Pin local model files and verified digests first')
    root=Path(root).resolve()
    for name in sorted(required):
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or sha256_file(p)!=expected[name]:raise ModelUnavailable('Local checkpoint integrity mismatch: '+name)
    return root

class ChatterboxV3(Adapter):
    model_id='ResembleAI/chatterbox (Multilingual V3)'; allowed_s={5,10,15,20,30}
    files={'ve.pt','s3gen.pt','t3_mtl23ls_v3.safetensors','grapheme_mtl_merged_expanded_v1.json','Cangjie5_TC.json'}
    def load(self):
        root=verified_local(self.config,self.files)
        import torch,inspect
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        if 't3_model' not in inspect.signature(ChatterboxMultilingualTTS.from_local).parameters:raise ModelUnavailable('Installed package does not expose V3 loader; reviewed upstream source required')
        self.device=self.config.get('device','cpu');self.torch=torch
        self.model=ChatterboxMultilingualTTS.from_local(root,self.device,t3_model='v3')
        self.version=version('chatterbox-tts');self.settings=dict(device=self.device,revision=self.config['revision'],source_revision=self.config.get('source_revision'),t3_model='v3',exaggeration=0.5,cfg_weight=0.5,temperature=0.8,repetition_penalty=2.0,min_p=0.05,top_p=1.0,encoder_prompt_cap_s=6,decoder_prompt_cap_s=10,speaker_encoder_input='whole reference audio; separate speaker-embedding windows',effective_reference_cap_s=None)
    def prepare_reference(self,audio,transcript):
        self.model.prepare_conditionals(str(audio),exaggeration=0.5);return self.model.conds
    def generate(self,prompt,text,language,seed):
        self.torch.manual_seed(seed);self.model.conds=prompt
        wav=self.model.generate(text,language_id=language,exaggeration=.5,cfg_weight=.5,temperature=.8,repetition_penalty=2.0,min_p=.05,top_p=1.0)
        return Audio(np.asarray(wav.detach().cpu().squeeze(),dtype=np.float32),int(self.model.sr))
    def synchronize(self):
        if str(self.device).startswith('cuda'):self.torch.cuda.synchronize()

class VoxCPM2(Adapter):
    model_id='openbmb/VoxCPM2'; allowed_s={5,10,15,20,30}
    files={'audiovae.pth','config.json','model.safetensors','special_tokens_map.json','tokenization_voxcpm2.py','tokenizer.json','tokenizer_config.json'}
    def load(self):
        root=verified_local(self.config,self.files)
        import torch
        from voxcpm import VoxCPM
        self.torch=torch; self.device=self.config.get('device','cpu')
        # CPU checkpoint is BF16. Construct its parameters using the stated checkpoint precision to avoid peak FP32 allocation; upstream loads its VAE in FP32.
        old_dtype=torch.get_default_dtype();init_bf16=bool(self.config.get('bf16_init',False))
        try:
            if init_bf16:torch.set_default_dtype(torch.bfloat16)
            self.model=VoxCPM(voxcpm_model_path=str(root),enable_denoiser=False,optimize=False,device=self.device)
        finally:torch.set_default_dtype(old_dtype)
        self.version=version('voxcpm');self.settings=dict(device=self.device,torch_version=torch.__version__,dtype=str(next(self.model.tts_model.parameters()).dtype),revision=self.config['revision'],max_len=256,bf16_initialization=init_bf16,conditioning='isolated reference plus continuation prompt with exact transcript',denoise=False,normalize=False,cfg_value=2.0,inference_timesteps=10,retry_badcase=False,effective_reference_cap_s=None,optimization=False)
    def prepare_reference(self,audio,transcript):
        if not transcript.strip():raise ValueError('Actual reference transcript required')
        return (str(audio),transcript)
    def generate(self,prompt,text,language,seed):
        self.torch.manual_seed(seed)
        wav=self.model.generate(text=text,reference_wav_path=prompt[0],prompt_wav_path=prompt[0],prompt_text=prompt[1],cfg_value=2.0,inference_timesteps=10,normalize=False,denoise=False,retry_badcase=False,max_len=256)
        return Audio(np.asarray(wav,dtype=np.float32).reshape(-1),int(self.model.tts_model.sample_rate))
    def synchronize(self):
        if str(self.device).startswith('cuda'):self.torch.cuda.synchronize()
