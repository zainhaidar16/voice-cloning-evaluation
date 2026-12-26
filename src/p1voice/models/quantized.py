# [AI] Memory-constrained Qwen3-TTS adapter. Explicit quantized research condition. [/AI]
from __future__ import annotations
import os,subprocess,tempfile,time
from pathlib import Path
import psutil
from .base import Adapter,ModelUnavailable
from ..audio import load_audio
from ..manifest import sha256_file

class QwenQuantized(Adapter):
    model_id='Qwen/Qwen3-TTS-12Hz-0.6B-Base (Q4_K_M GGUF, speaker embedding)'
    allowed_s={5,10,15,20,30}
    def load(self):
        c=self.config
        self.exe=Path(c['engine_exe']).resolve()
        self.root=Path(c['checkpoint_dir']).resolve()
        if not self.exe.is_file() or sha256_file(self.exe)!=c['engine_sha256']:
            raise ModelUnavailable('Server model engine integrity mismatch')
        for name,digest in c['checkpoint_sha256'].items():
            target=self.root/name
            if not target.is_file() or not target.resolve().is_relative_to(self.root) or sha256_file(target)!=digest:
                raise ModelUnavailable('Quantized checkpoint integrity mismatch')
        self.model=self.root/'qwen-talker-0.6b-base-Q4_K_M.gguf'
        self.codec=self.root/'qwen-tokenizer-12hz-Q4_K_M.gguf'
        self.version='qwentts.cpp f7e9ad5 + two-thread 1024-context patch'
        self.settings={'device':'cpu','dtype':'Q4_K_M','revision':c['revision'],'x_vector_only_mode':True,'max_new_tokens':180,'codec_chunk_s':24,'threads':2,'effective_reference_cap_s':None,'latency_includes_model_load':True}
    def prepare_reference(self,audio,transcript):
        return Path(audio)
    def generate(self,prompt,text,language,seed):
        with tempfile.TemporaryDirectory(prefix='p1-gguf-') as tmp:
            output=Path(tmp)/'output.wav'
            args=[str(self.exe),'--device','CPU','--model',str(self.model),'--codec',str(self.codec),'--ref-wav',str(prompt),'--seed',str(seed),'--lang',{'de':'German','en':'English'}[language],'--max-new','180','-o',str(output)]
            with tempfile.TemporaryFile(mode='w+b') as log:
                p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
                peak=0; start=time.monotonic()
                try:
                    p.stdin.write(text.encode('utf-8'));p.stdin.close();proc=psutil.Process(p.pid)
                    while p.poll() is None:
                        try:peak=max(peak,proc.memory_info().rss)
                        except psutil.NoSuchProcess:break
                        if time.monotonic()-start>120:p.kill();raise RuntimeError('Quantized generation timed out')
                        time.sleep(.1)
                    if p.wait()!=0 or not output.is_file():
                        log.seek(0); lines=log.read().decode('utf-8','replace').splitlines()
                        raise RuntimeError('Quantized model failed: '+(lines[-1][:160] if lines else 'no audio'))
                    self.last_resources={'peak_model_worker_rss_mb':round(peak/2**20,2)}
                    return load_audio(output)
                finally:
                    if p.poll() is None:p.kill();p.wait()
