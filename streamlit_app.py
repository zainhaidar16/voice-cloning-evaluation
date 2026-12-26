# [AI] P1 clean testing dashboard. No historical experiments or example results. [/AI]
"""Run on a trusted local machine for cloning; hosted UI never accepts private audio."""
from __future__ import annotations
import os
import sys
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
ws=workspace()
manifest=ws/"manifest.json"
local_mode=os.environ.get("P1_LOCAL_TESTING")=="1"
st.title("Voice Cloning Lab")
st.caption("University of Vienna · P1 | Test voice cloning using an authorized dataset and a selected model.")
st.subheader("1. Select the data")
groups=[]
if manifest.is_file():
    try: _,groups=inventory(manifest)
    except Exception as e: st.error(f"Cannot read dataset: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
else:
    st.info("No dataset installed in this workspace.")
if not local_mode:
    st.info("This hosted page is the testing interface. Real voice testing runs on your own computer, where the consented audio and model weights stay private.")
if not groups:
    with st.expander("Set up German data and Qwen 0.6B",expanded=True):
        st.markdown("[Donor permission](https://community.mozilladatacollective.com/on-contributing-my-thorsten-voice-voice-datasets/) · [Dataset](https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full)")
        st.caption("First-time setup downloads the reviewed German dataset and pinned Qwen checkpoint. Whisper and WavLM weights download locally when needed. This can take time and requires adequate disk space and RAM.")
        approved=st.checkbox("I have reviewed the donor's permission and approve local, non-commercial academic use only.",key="review_consent",disabled=not local_mode)
        if st.button("Set up dataset and model",key="setup_data",disabled=not(local_mode and approved)):
            try:
                from p1voice.local_setup import setup
                with st.status("Preparing data and model",expanded=True) as phase:
                    setup(ws,approved,progress=phase.write)
                    phase.update(label="Setup finished",state="complete")
                st.rerun()
            except Exception as e:
                st.error(f"Setup could not finish: {type(e).__name__}: {str(e).splitlines()[0][:230]}")
        if not local_mode:
            st.caption("Download the private repository and launch Start_Dashboard.bat on Windows. The same interface then enables setup and actual testing.")
        st.caption("For English, load a separately reviewed local English dataset manifest. Do not upload human voice recordings to the hosted page.")
language=st.selectbox("Language",["de","en"],format_func=lambda x:{"de":"German","en":"English"}[x])
eligible=[g for g in groups if g["language"]==language and g["authorized"]]
group=st.selectbox("Authorized speaker / dataset",[(g["dataset"],g["speaker_id"],g["language"]) for g in eligible],
    format_func=lambda x:f"{x[0]} · {x[1]}",placeholder="No verified local dataset",disabled=not eligible)
if group:
    selected=next(g for g in eligible if (g["dataset"],g["speaker_id"],g["language"])==group)
    a,b=st.columns(2);a.metric("Reference recordings",selected["reference_clips"]);b.metric("Independent evaluation recordings",selected["heldout_clips"])
else:
    st.caption("A verified authorization manifest, source recordings and independent held-out recordings are required before testing.")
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
disabled=not(local_mode and group and models and durations and cfg and matrix and all(x["status"]!="Blocked" for x in matrix))
if st.button("Run test",key="run_real",type="primary",disabled=disabled):
    st.session_state.pop("current_run",None)
    try:
        with st.status("Running voice cloning test",expanded=True) as phase:
            directory=execute(ws,group,models,durations,basis,False,progress=phase.write)
            meta=read_json(directory/"run.json")
            phase.update(label=f"Test: {meta['status']}",state="complete" if meta["status"]=="finished" else "error")
        st.session_state["current_run"]=str(directory)
    except Exception as e:
        st.error(f"Test failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
if disabled:
    st.caption("The Run test button becomes available when the dashboard is running locally with a verified dataset, supported configured model and recording length.")
# Only results produced by the current browser session are shown. Never read old run directories or archived metrics.
if "current_run" in st.session_state:
    directory=Path(st.session_state["current_run"])
    if local_mode and directory.is_relative_to(ws/"runs") and directory.is_dir():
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
