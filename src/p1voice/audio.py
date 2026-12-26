# ==== AI-generated (ChatGPT, prompt: "Implement reproducible audio validation, conversion, trimming and QC") ====
from __future__ import annotations
import math
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

@dataclass
class Audio:
    samples: np.ndarray
    sr: int
    @property
    def duration(self) -> float: return len(self.samples) / self.sr

def load_audio(path: Path) -> Audio:
    """Load WAV; decode other formats using ffmpeg to a temporary WAV without affecting source."""
    def read_wav(file):
        sr,x = wavfile.read(file)
        if np.issubdtype(x.dtype, np.unsignedinteger):
            m=(np.iinfo(x.dtype).max+1)/2; x=(x.astype(np.float64)-m)/m
        elif np.issubdtype(x.dtype,np.signedinteger):
            x=x.astype(np.float64)/(-np.iinfo(x.dtype).min)
        else:
            x=x.astype(np.float64)
        if x.ndim==2: x=x.mean(axis=1)
        if sr<=0 or x.ndim!=1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid audio")
        if np.max(np.abs(x))>1.00001: raise ValueError("Audio outside [-1,1]")
        return Audio(x.astype(np.float32), int(sr))
    if path.suffix.lower()==".wav": return read_wav(path)
    with tempfile.TemporaryDirectory() as td:
        target=Path(td)/"decoded.wav"
        subprocess.run(["ffmpeg","-v","error","-nostdin","-i",str(path),"-vn","-acodec","pcm_s16le",str(target)],
                       check=True, capture_output=True, timeout=300)
        return read_wav(target)

def resample(a: Audio,sr: int=24000)->Audio:
    if sr <=0: raise ValueError("Sample rate must be positive")
    g=math.gcd(a.sr,sr)
    x=resample_poly(a.samples,sr//g,a.sr//g) if a.sr!=sr else a.samples.copy()
    # Resampling can overshoot. Fail rather than silently distort heavily clipped inputs.
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.01:
        raise ValueError("Resample exceeds acceptable range")
    return Audio(np.clip(x,-1,1).astype(np.float32),sr)

def active_frames(a:Audio,threshold_db:float=-45,frame_ms:float=10)->tuple[np.ndarray,int]:
    if not (-100<=threshold_db<0) or frame_ms<=0: raise ValueError("Invalid silence threshold")
    frame=max(1,round(a.sr*frame_ms/1000))
    n=math.ceil(len(a.samples)/frame)
    padded=np.pad(a.samples,(0,n*frame-len(a.samples))).reshape(n,frame)
    rms=np.sqrt(np.mean(padded.astype(np.float64)**2,axis=1))
    return rms >= 10**(threshold_db/20),frame

def trim(a:Audio,threshold_db:float=-45,pad_ms:float=0)->Audio:
    """Only boundary silence removed; interior pauses retained, preserving transcript words."""
    mask,frame=active_frames(a,threshold_db)
    indices=np.flatnonzero(mask)
    if not len(indices): raise ValueError("No above-threshold signal")
    pad=round(pad_ms*a.sr/1000)
    start=max(0,int(indices[0])*frame-pad)
    stop=min(len(a.samples),(int(indices[-1])+1)*frame+pad)
    return Audio(a.samples[start:stop].copy(),a.sr)

def quality(a:Audio,threshold_db:float=-45)->dict:
    mask,frame=active_frames(a,threshold_db)
    rms=float(np.sqrt(np.mean(a.samples.astype(np.float64)**2)))
    peak=float(np.max(np.abs(a.samples)))
    # Correct final shorter frame length for sample-based duration.
    sizes=np.minimum(frame,np.maximum(0,len(a.samples)-np.arange(len(mask))*frame))
    active=float(sizes[mask].sum()/a.sr)
    clip=float(np.mean(np.abs(a.samples)>=.999))
    return {"duration_s":a.duration,"sample_rate":a.sr,"rms_dbfs":20*math.log10(max(rms,1e-12)),
            "peak_dbfs":20*math.log10(max(peak,1e-12)),"clip_fraction":clip,
            "above_threshold_s":active,"silence_fraction":1-active/a.duration,
            "qc_flags":(["clipping"] if clip>.001 else [])+(["excess_low_energy"] if active/a.duration<.5 else [])}

def save_wav(a:Audio,path:Path)->None:
    if a.samples.ndim !=1 or not np.isfinite(a.samples).all() or not len(a.samples) or a.sr<=0:
        raise ValueError("Invalid output waveform")
    if np.max(np.abs(a.samples))>1.00001: raise ValueError("Output outside [-1,1]")
    path.parent.mkdir(parents=True,exist_ok=True)
    wavfile.write(path,a.sr,np.rint(np.clip(a.samples,-1,1)*32767).astype(np.int16))
# ==== End AI-generated ====
