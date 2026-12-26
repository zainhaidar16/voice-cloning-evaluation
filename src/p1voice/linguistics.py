# ==== AI-generated (ChatGPT, prompt: "Implement linguistic measures including optional POS and phonemization") ====
from __future__ import annotations
import re
from collections import Counter
from functools import lru_cache
from .manifest import norm_text

def sentence_type(text: str) -> str:
    """Transparent heuristic; commands only selected initial imperatives, manual adjudication required."""
    t=text.strip()
    if t.endswith("?"): return "question"
    if t.endswith("!"): return "exclamation_or_command"
    first=norm_text(t).split()[0] if norm_text(t) else ""
    if first in {"please","open","close","take","give","read","write","turn","bring","put","place",
                 "bitte","öffne","schließe","nimm","gib","lies","schreib","bring","stell"}:
        return "possible_command"
    return "statement_or_other"

@lru_cache(maxsize=2)
def _pos_model(lang:str):
    import spacy
    return spacy.load({"en":"en_core_web_sm","de":"de_core_news_sm"}[lang])

def analyze(texts: list[str],lang:str,*,extras:bool=True)->dict:
    if lang not in {"de","en"}: raise ValueError("Unsupported language")
    result={"utterance_count":len(texts),"word_count":sum(len(norm_text(t).split()) for t in texts),
            "sentence_types":dict(Counter(sentence_type(t) for t in texts)),
            "sentence_type_method":"punctuation/limited imperative heuristic; manual verification required",
            "phonemes":None,"phoneme_pairs":None,"phoneme_count":None,"phoneme_pair_count":None,
            "pos_counts":None,"linguistic_notes":[]}
    if not extras:
        result["linguistic_notes"].append("Optional linguistic models not requested")
        return result
    try:
        from phonemizer import phonemize
        from phonemizer.separator import Separator
        # Portable optional backend: use installed wheel's explicitly exposed library/data paths.
        try:
            import espeakng_loader
            from phonemizer.backend.espeak.wrapper import EspeakWrapper
            if hasattr(EspeakWrapper,"set_data_path"):
                EspeakWrapper.set_library(espeakng_loader.get_library_path())
                EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        except ImportError:
            pass
        phones=phonemize(texts,language={"en":"en-us","de":"de"}[lang],backend="espeak",
                         separator=Separator(phone=" ",word=" | ",syllable=""),
                         strip=True,preserve_punctuation=False,njobs=1)
        allphones=set()
        pairs=set()
        for row in phones:
            seq=[p for p in row.split() if p!="|"]
            allphones.update(seq); pairs.update(zip(seq,seq[1:]))
        result.update(phonemes=sorted(allphones),phoneme_pairs=[list(p) for p in sorted(pairs)],
                      phoneme_count=len(allphones),phoneme_pair_count=len(pairs),
                      phoneme_method="eSpeak IPA grapheme-to-phoneme; adjacent pairs across words within utterance")
    except (ImportError,RuntimeError,FileNotFoundError,OSError) as exc:
        result["linguistic_notes"].append(f"Phonemes unavailable: {type(exc).__name__}")
    try:
        nlp=_pos_model(lang)
        counts=Counter(t.pos_ for doc in nlp.pipe(texts) for t in doc if not t.is_punct and not t.is_space)
        result["pos_counts"]=dict(counts)
        result["pos_method"]=nlp.meta.get("name","spaCy") + ":" + str(nlp.meta.get("version","unknown"))
    except (ImportError,OSError,RuntimeError) as exc:
        result["linguistic_notes"].append(f"POS unavailable: {type(exc).__name__}")
    return result
# ==== End AI-generated ====
