# [AI] P1 clean testing dashboard. No historical experiments or example results. [/AI]
"""Run on a trusted local machine for cloning; hosted UI never accepts private audio."""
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
[data-testid="stMetric"]{border:1px solid #DDE4E7;border-radius:10px;padding:12px}
h1{letter-spacing:-.03em}</style>""",unsafe_allow_html=True)
local_mode=os.environ.get("P1_LOCAL_TESTING")=="1"
# Keep data and audio isolated by browser session on the host. A different
# visitor cannot see any previous session recordings or gated originals.
if not local_mode:
    if "private_session_directory" not in st.session_state:
        st.session_state["private_session_directory"]=tempfile.TemporaryDirectory(prefix="p1-research-")
    ws=Path(st.session_state["private_session_directory"].name)
else:
    ws=workspace()
manifest=ws/"manifest.json"
st.title("Voice Cloning Lab")
st.caption("University of Vienna · P1 | Test voice cloning using an authorized dataset and a selected model.")
st.subheader("1. Select the data")
groups=[]
if manifest.is_file():
    try: _,groups=inventory(manifest)
    except Exception as e: st.error(f"Cannot read dataset: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
language=st.selectbox("Dataset",["de","en"],format_func=lambda x:{"de":"German — Thorsten-Voice","en":"English — Voice Cloning is Style Transfer"}[x])
eligible=[g for g in groups if g["language"]==language and g["authorized"]]
if not eligible:
    if language=="en":
        st.caption("English dataset: Hugging Face, original recordings only. If your account is not signed in, enter a Hugging Face read token once. It is not stored.")
        hf_token=st.text_input("Hugging Face read token (only if needed)",type="password")
    else:
        hf_token=None
        st.caption("German dataset: Thorsten-Voice, Hugging Face.")
    if st.button("Load selected dataset",key="setup_data"):
        try:
            from p1voice.local_setup import setup_dataset
            with st.status("Preparing dataset",expanded=True) as phase:
                if language=="en" and not local_mode and not hf_token:
                    raise RuntimeError("Enter a Hugging Face read token from your account with access to the gated English dataset.")
                setup_dataset(ws,language,progress=phase.write,token=hf_token)
                phase.update(label="Dataset ready",state="complete")
            st.rerun()
        except Exception as e:
            s=str(e).lower()
            if "gated" in s or "401" in s or "403" in s:st.error("Hugging Face requires an account with access to the English dataset and a valid read token. Use your existing approved account.")
            else:
                detail=(getattr(e,"name","") or type(e).__name__) if isinstance(e,ModuleNotFoundError) else type(e).__name__
                st.error(f"Dataset setup could not finish: {detail}. Check your dataset access and connection.")
group=st.selectbox("Speaker",[(g["dataset"],g["speaker_id"],g["language"]) for g in eligible],
    format_func=lambda x:x[1],placeholder="Load the selected dataset first",disabled=not eligible)
if group:
    selected=next(g for g in eligible if (g["dataset"],g["speaker_id"],g["language"])==group)
    a,b=st.columns(2);a.metric("Reference recordings",selected["reference_clips"]);b.metric("Independent evaluation recordings",selected["heldout_clips"])
st.divider()
st.subheader("2. Select the model and recording length")
left,right=st.columns(2)
with left:
    local_models=list(MODEL_LABELS)
    models=st.multiselect("Models",local_models,default=["qwen-0.6b"],format_func=MODEL_LABELS.get)
    st.caption("ElevenLabs is deferred; Mistral Voxtral does not currently have a supported reference-cloning encoder.")
with right:
    durations=st.multiselect("Reference recording lengths",list(DURATIONS),default=[10],format_func=lambda d:f"{d} seconds")
basis=st.radio("Recording duration",["file","active"],format_func=lambda x:"Total recording length" if x=="file" else "Estimated active speech",horizontal=True)
if language=="en" and basis=="file":
    st.caption("English: 10 and 30 seconds are paired; other lengths are independently selected complete recordings.")
if any(m in ("qwen-0.6b","qwen-1.7b") for m in models):
    try:
        existing=config_for(ws)
        needs=[m for m in models if m.startswith("qwen") and not existing["models"].get(m,{}).get("checkpoint_dir")]
    except Exception:
        needs=[m for m in models if m.startswith("qwen")]
    if needs and st.button("Load selected model(s)",key="setup_models"):
        try:
            from p1voice.local_setup import setup_models
            with st.status("Preparing models",expanded=True) as phase:
                setup_models(ws,needs,progress=phase.write)
                phase.update(label="Model ready",state="complete")
            st.rerun()
        except Exception as e:st.error(f"Model setup failed: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
cfg=None;matrix=[]
try:
    cfg=config_for(ws)
    matrix=plan(models,durations,cfg,False)
    if matrix:
        df=pd.DataFrame(matrix);df["model"]=df["model"].map(MODEL_LABELS)
        st.dataframe(df[["model","target_s","status","reason"]].rename(columns={"model":"Model","target_s":"Seconds","status":"Readiness","reason":"Reason"}),hide_index=True,width="stretch")
except Exception as e:
    st.error(f"Model configuration unavailable: {str(e).splitlines()[0][:180]}")
with st.expander("Test sentences"):
    for item in read_json(ROOT/"configs"/"test_sentences.json")["sentences"]:
        if item["language"]==language: st.write(item["text"])
st.divider()
st.subheader("3. Run test")
disabled=not(group and models and durations and cfg and matrix and all(x["status"]!="Blocked" for x in matrix))
if st.button("Run test",key="run_real",type="primary",disabled=disabled):
    st.session_state.pop("current_run",None)
    try:
        with st.status("Running voice cloning test",expanded=True) as phase:
            if local_mode:
                directory=execute(ws,group,models,durations,basis,False,progress=phase.write)
            else:
                from p1voice.web_runtime import launch_test
                directory=launch_test(ws,group,models,durations,basis,progress=phase.write)
            meta=read_json(directory/"run.json")
            phase.update(label=f"Test: {meta['status']}",state="complete" if meta["status"]=="finished" else "error")
        st.session_state["current_run"]=str(directory)
    except Exception as e:
        st.error(f"Test failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
if disabled:
    st.caption("Load a dataset and a supported model, choose a length, then run the test.")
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
                try:
                    original,clone,_=authorized_audio(ws,directory,row)
                    a,b=st.columns(2)
                    with a: st.markdown("**Original reference**");st.audio(original.read_bytes(),format="audio/wav")
                    with b: st.markdown("**Generated voice**");st.audio(clone.read_bytes(),format="audio/wav")
                except Exception as e: st.warning(f"Audio playback unavailable: {str(e).splitlines()[0][:160]}")
            cols=["model","target_s","actual_s","status","test_id","speaker_similarity","wer","cer","generation_s","error"]
            st.dataframe(pd.DataFrame(data).reindex(columns=cols),hide_index=True,width="stretch")
            st.caption("WER and CER are fractions in the raw table. Missing values are not zero.")
            csv=directory/"results"/"pilot.csv"
            if csv.is_file():st.download_button("Download current test CSV",csv.read_bytes(),file_name="current_test.csv")
        if st.button("Clear displayed test",key="clear_current"):st.session_state.pop("current_run",None);st.rerun()
st.caption("[AI] Research interface generated with ChatGPT; student review and explanation required. See AI_USAGE.md. [/AI]")
