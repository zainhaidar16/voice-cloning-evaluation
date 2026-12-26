# ==== AI-generated (ChatGPT, prompt: "Create consistent model adapter interface and timing boundaries") ====
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from ..audio import Audio

class ModelUnavailable(RuntimeError): pass

class Adapter(ABC):
    hosted = False
    # Deliberately narrow predeclared pilot; longer or shorter durations require
    # documented verification of effective conditioning and comparison amendment.
    allowed_s = {10,30}
    model_id = ""
    def __init__(self,config:dict[str,Any]):
        self.config=config
        self.settings={}
        self.version=None
    @abstractmethod
    def load(self)->None: ...
    @abstractmethod
    def prepare_reference(self,audio:Path,transcript:str)->Any: ...
    @abstractmethod
    def generate(self,prompt:Any,text:str,language:str,seed:int)->Audio: ...
    def close(self,prompt:Any)->None: pass
    def synchronize(self)->None: pass
# ==== End AI-generated ====
