# ==== AI-generated (ChatGPT, prompt: "Model adapter registry") ====
from .qwen import Qwen
from .quantized import QwenQuantized
from .xtts import XTTS
from .elevenlabs import ElevenLabs
from .voxtral import Voxtral
from .base import Adapter,ModelUnavailable
from .expanded import ChatterboxV3,VoxCPM2

def adapter_for(name,config):
    if name=="qwen-0.6b-q4": return QwenQuantized(config)
    if name=="qwen-0.6b": return Qwen(dict(config,size="0.6B"))
    if name=="qwen-1.7b": return Qwen(dict(config,size="1.7B"))
    if name=="xtts": return XTTS(config)
    if name=="elevenlabs": return ElevenLabs(config)
    if name=="voxtral": return Voxtral(config)
    if name=="chatterbox-v3": return ChatterboxV3(config)
    if name=="voxcpm2": return VoxCPM2(config)
    raise ValueError(f"Unknown model: {name}")
# ==== End AI-generated ====
