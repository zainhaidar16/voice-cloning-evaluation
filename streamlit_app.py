# [AI] P1 clean testing dashboard. No historical experiments or example results. [/AI]
"""Browser-based research lab for public datasets and self-recorded samples."""
from __future__ import annotations
import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from p1voice.dashboard import (DURATIONS,MODEL_LABELS,METRICS,ROOT,authorized_audio,
    config_for,execute,inventory,metric_values,plan,read_json,results,workspace)

st.set_page_config(page_title="Voice Cloning Lab",page_icon="🎙️",layout="wide")
st.markdown("""<style>.block-container{max-width:1120px;padding-top:2rem}
[data-testid="stMetric"]{border:1px solid rgba(148,163,184,.24);border-radius:10px;padding:12px}
h1{letter-spacing:-.03em}
[data-baseweb="select"] > div {background-color:#26313A!important;color:#FFFFFF!important;border-color:#637686!important;}
[data-baseweb="tag"], [data-testid="stMultiSelect"] [data-testid="stTag"] {background-color:#086B62!important;color:#FFFFFF!important;}
[role="listbox"], [data-baseweb="popover"] [role="listbox"] {background-color:#26313A!important;color:#FFFFFF!important;}
[role="option"] {background-color:#26313A!important;color:#FFFFFF!important;}
[role="option"]:hover, [role="option"][aria-selected="true"] {background-color:#124D49!important;color:#FFFFFF!important;}
</style>""",unsafe_allow_html=True)
# Every browser session has an isolated temporary workspace.
if "private_session_directory" not in st.session_state:
    st.session_state["private_session_directory"]=tempfile.TemporaryDirectory(prefix="p1-research-")
ws=Path(st.session_state["private_session_directory"].name)
manifest=ws/"manifest.json"
st.title("Voice Cloning Lab")
st.caption("University of Vienna · P1 | Test voice cloning using public speech or your own microphone recordings.")
st.subheader("1. Select the data")
groups=[]
if manifest.is_file():
    try: _,groups=inventory(manifest)
    except Exception as e: st.error(f"Cannot read dataset: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
# ==== AI-generated (ChatGPT, prompt: "Add recording option matching the P1 milestone protocol") ====
from p1voice.microphone import (DATASET as MIC_DATASET, ATTESTATION, add_recording,
    microphone_clips, duration_readiness, clear_recordings)
source=st.radio("Sample source",["dataset","microphone"],format_func=lambda x:
    "Public dataset" if x=="dataset" else "Record my voice",horizontal=True,key="sample_source")
language=st.selectbox("Dataset" if source=="dataset" else "Recording language",["de","en"],
    format_func=lambda x:({"de":"German — Thorsten-Voice","en":"English — AlephTTS (CC0)"} if source=="dataset" else {"de":"German","en":"English"})[x])
mic_clips=[]
if source=="dataset":
    eligible=[g for g in groups if g["language"]==language and g["authorized"] and g["dataset"]!=MIC_DATASET]
    if not eligible:
        st.caption("Original speech recordings from Hugging Face. No sign-in or token is needed.")
        if st.button("Load selected dataset",key="setup_data"):
            try:
                from p1voice.local_setup import setup_dataset
                with st.status("Preparing dataset",expanded=True) as phase:
                    setup_dataset(ws,language,progress=phase.write)
                    phase.update(label="Dataset ready",state="complete")
                st.rerun()
            except Exception as e:
                st.error(f"Could not load the sample: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
else:
    st.caption("Use one speaker, the same microphone, a quiet room and a consistent distance. Record complete sentences. Your microphone audio is uploaded to this app's server; no third-party cloning API is used.")
    st.caption("Record reference clips around 5, 10, 15, 20 or 30 seconds. Add a separate evaluation recording of a different sentence, so the comparison uses original speech not used to clone the voice.")
    purpose=st.radio("Recording purpose",["reference","evaluation"],
        format_func=lambda x:"Reference for cloning" if x=="reference" else "Independent evaluation",horizontal=True)
    if purpose=="reference":
        st.caption("Read your own sentences, then enter their exact words below. Avoid the test sentences.")
        transcript=st.text_area("Exact spoken transcript",key=f"mic_text_{language}",max_chars=4000)
    else:
        sentences=[item["text"] for item in read_json(ROOT/"configs"/"test_sentences.json")["sentences"] if item["language"]==language]
        transcript=st.selectbox("Read this evaluation sentence",sentences,key=f"mic_eval_{language}")
    conditions=st.text_input("Recording conditions (optional)",placeholder="e.g. laptop microphone, quiet room, 20 cm",key=f"mic_conditions_{language}",max_chars=500)
    nonce=st.session_state.get("mic_nonce",0)
    clip=st.audio_input("Record audio",sample_rate=48000,key=f"mic_{language}_{purpose}_{nonce}")
    st.caption(ATTESTATION)
    if st.button("Use my recording",disabled=not (clip and transcript.strip()),key="save_microphone"):
        try:
            info=add_recording(ws,language,purpose,clip.getvalue(),transcript,conditions,self_attested=True)
            st.session_state["mic_notice"]=f"Recording saved: {info['file_s']:.2f} s usable file length; {info['active_s']:.2f} s estimated active speech."
            st.session_state["mic_nonce"]=nonce+1
            st.session_state.pop("current_run",None)
            st.rerun()
        except Exception as e:st.error(str(e).splitlines()[0][:180])
    if "mic_notice" in st.session_state:
        st.success(st.session_state.pop("mic_notice"))
    try:mic_clips=microphone_clips(ws,language)
    except Exception as e:st.error(f"Cannot read recordings: {str(e).splitlines()[0][:180]}")
    if mic_clips:
        st.dataframe(pd.DataFrame([{"Purpose":c["split"],"File seconds":round(c["file_s"],2),
            "Estimated active seconds":round(c["active_s"],2),"Transcript":c["transcript"]} for c in mic_clips]),hide_index=True,width="stretch")
        if st.button("Clear my recordings for this language",key="clear_microphone"):
            clear_recordings(ws,language)
            st.session_state.pop("current_run",None)
            st.session_state["mic_nonce"]=nonce+1
            st.rerun()
    if not any(c["split"]=="reference" for c in mic_clips) or not any(c["split"]=="evaluation" for c in mic_clips):
        st.info("Save at least one reference recording and one separate evaluation recording to begin.")
    eligible=[g for g in groups if g["language"]==language and g["authorized"] and g["dataset"]==MIC_DATASET]
group=st.selectbox("Speaker",[(g["dataset"],g["speaker_id"],g["language"]) for g in eligible],
    format_func=lambda x:"My recorded voice" if x[0]==MIC_DATASET else x[1],
    placeholder="Add recordings first" if source=="microphone" else "Load the selected dataset first",disabled=not eligible)
# ==== End AI-generated ====
if group:
    selected=next(g for g in eligible if (g["dataset"],g["speaker_id"],g["language"])==group)
    a,b=st.columns(2);a.metric("Reference recordings",selected["reference_clips"]);b.metric("Independent evaluation recordings",selected["heldout_clips"])
st.divider()
st.subheader("2. Select the model and recording length")
left,right=st.columns(2)
with left:
    local_models=["elevenlabs","qwen-0.6b","qwen-1.7b","voxtral","xtts","qwen-0.6b-q4"]
    models=st.multiselect("Models",local_models,default=["qwen-0.6b-q4"],format_func=MODEL_LABELS.get)
    st.caption("The meeting models remain listed. The additional compact Qwen variant is verified on this free host.")
    model_limits={
        "elevenlabs":"ElevenLabs IVC: deferred as requested.",
        "qwen-0.6b":"Qwen3-TTS 0.6B (full): the live test exceeded server RAM.",
        "qwen-1.7b":"Qwen3-TTS 1.7B (full): larger than the tested 0.6B model; needs a more capable runtime.",
        "voxtral":"Mistral Voxtral: the available checkpoint lacks a reference-voice encoder.",
        "xtts":"XTTS v2: the hosted runtime is not configured yet.",
    }
    unavailable=[m for m in models if m in model_limits]
    for m in unavailable: st.warning(model_limits[m])
with right:
    durations=st.multiselect("Reference recording lengths",list(DURATIONS),default=[10],format_func=lambda d:f"{d} seconds")
basis=st.radio("Recording duration",["file","active"],format_func=lambda x:"Total recording length" if x=="file" else "Estimated active speech",horizontal=True)
mic_ready=True
if source=="microphone":
    ready=duration_readiness(mic_clips,durations,basis)
    mic_ready=bool(ready) and all(v is not None for v in ready.values())
    if ready:
        st.caption("Reference preparation uses complete recordings within ±0.3 seconds of each selected length. No words are cut.")
        for target,actual in ready.items():
            if actual is None:st.warning(f"{target} s: add or re-record a reference clip closer to this length.")
            else:st.success(f"{target} s reference ready ({actual:.2f} s).")

if "qwen-0.6b-q4" in models:
    try:
        existing=config_for(ws)
        needs=[m for m in models if m=="qwen-0.6b-q4" and not existing["models"].get(m,{}).get("checkpoint_dir")]
    except Exception:
        needs=[m for m in models if m=="qwen-0.6b-q4"]
    if needs and st.button("Load selected model(s)",key="setup_models"):
        try:
            from p1voice.local_setup import setup_quantized
            with st.status("Preparing models",expanded=True) as phase:
                from p1voice.web_runtime import ensure_runtime
                ensure_runtime(ws,progress=phase.write,quantized=True)
                setup_quantized(ws,progress=phase.write)
                phase.update(label="Model ready",state="complete")
            st.rerun()
        except Exception as e:st.error(f"Model setup failed: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
cfg=None;matrix=[]
try:
    cfg=config_for(ws)
    matrix=plan(models,durations,cfg,False)
    if models and not unavailable and durations and all(cfg["models"].get(m,{}).get("checkpoint_dir") for m in models):
        st.success("Selected models are prepared. Run the test to measure their performance.")
    elif models and not unavailable:
        st.caption("Select Load selected model(s) once to prepare the models on the server.")
except Exception as e:
    st.error(f"Model configuration unavailable: {str(e).splitlines()[0][:180]}")
with st.expander("Test sentences"):
    for item in read_json(ROOT/"configs"/"test_sentences.json")["sentences"]:
        if item["language"]==language: st.write(item["text"])
st.divider()
st.subheader("3. Run test")
disabled=not(group and mic_ready and models and not unavailable and durations and cfg and matrix and all(x["status"]!="Blocked" for x in matrix) and all(cfg["models"].get(m,{}).get("checkpoint_dir") for m in models))
if st.button("Run test",key="run_real",type="primary",disabled=disabled):
    st.session_state.pop("current_run",None)
    try:
        with st.status("Running voice cloning test",expanded=True) as phase:
            from p1voice.web_runtime import launch_test
            directory=launch_test(ws,group,models,durations,basis,progress=phase.write)
            meta=read_json(directory/"run.json")
            phase.update(label=f"Test: {meta['status']}",state="complete" if meta["status"]=="finished" else "error")
        st.session_state["current_run"]=str(directory)
    except Exception as e:
        st.error(f"Test failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
if disabled:
    st.caption("Prepare your sample source and a supported model, choose a valid length, then run the test.")
# Only results produced by the current browser session are shown. Never read old run directories or archived metrics.
if "current_run" in st.session_state:
    directory=Path(st.session_state["current_run"])
    if directory.is_relative_to(ws/"runs") and directory.is_dir():
        st.divider()
        st.subheader("Current test output")
        meta=read_json(directory/"run.json")
        data=results(directory)
        if meta.get("error"):st.error(meta["error"])
        generated=[r for r in data if r.get("status")=="generated"]
        a,b,c=st.columns(3)
        a.metric("Generated recordings",len(generated))
        b.metric("Blocked",sum(r.get("status")=="blocked" for r in data))
        c.metric("Failed",sum(r.get("status") in ("failed","cleanup_failed") for r in data))
        if data:
            metric=st.selectbox("Metric",list(METRICS),format_func=lambda m:METRICS[m][0]);st.caption(METRICS[metric][1])
            values=metric_values(data,metric)
            if values:
                summary=pd.DataFrame(values).groupby(["model","target_s"],as_index=False)["value"].agg(["mean","count"]).reset_index(drop=True)
                summary["model"]=summary["model"].map(MODEL_LABELS)
                st.dataframe(summary,hide_index=True,width="stretch")
            else: st.info("This metric was not measured.")
            if generated:
                idx=st.selectbox("Recording",range(len(generated)),format_func=lambda j:f"{MODEL_LABELS.get(generated[j]['model'],generated[j]['model'])} · {generated[j]['target_s']} s · {generated[j].get('test_id')}")
                row=generated[idx]
                st.write(row.get("generated_sentence",""))
                st.caption("AI-generated research audio; not an original speaker recording.")
                try:
                    original,clone,held=authorized_audio(ws,directory,row)
                    a,b=st.columns(2)
                    with a: st.markdown("**Original reference**");st.audio(original.read_bytes(),format="audio/wav")
                    with b: st.markdown("**Generated voice**");st.audio(clone.read_bytes(),format="audio/wav")
                    if held and row.get("dataset")==MIC_DATASET:
                        relevant=next((x for x in held if x.transcript==row.get("generated_sentence")),None)
                        comparison=relevant or held[0]
                        st.markdown("**Independent original recording**")
                        st.caption(comparison.transcript + ("" if relevant else " (different sentence, same speaker)"))
                        st.audio(comparison.audio.read_bytes(),format="audio/wav")
                except Exception as e: st.warning(f"Audio playback unavailable: {str(e).splitlines()[0][:160]}")
            cols=["model","target_s","actual_s","status","test_id","speaker_similarity","wer","cer","generation_s","error"]
            st.dataframe(pd.DataFrame(data).reindex(columns=cols),hide_index=True,width="stretch")
            st.caption("WER and CER use Whisper Base. Speaker similarity uses WavLM. Missing values are not zero. The compact model uses speaker embeddings, not the reference transcript.")
            csv=directory/"results"/"pilot.csv"
            if csv.is_file():st.download_button("Download current test CSV",csv.read_bytes(),file_name="current_test.csv")
        if st.button("Clear displayed test",key="clear_current"):st.session_state.pop("current_run",None);st.rerun()
st.caption("[AI] Research interface generated with ChatGPT; student review and explanation required. See AI_USAGE.md. [/AI]")
