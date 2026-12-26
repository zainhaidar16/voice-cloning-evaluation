# ==== AI-generated (ChatGPT; user requested a professional Streamlit voice-cloning comparison app, 5/10/15/20/30s) ====
"""Run locally: streamlit run streamlit_app.py. Do not expose private voices on a public host."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import altair as alt
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from p1voice.dashboard import (DURATIONS, MODEL_LABELS, METRICS, ROOT, authorized_audio,
    config_for, execute, history, hosted_enabled, inventory, metric_values, plan, read_json, results, workspace)
from p1voice.runner import hardware
from p1voice.smoke import smoke

st.set_page_config(page_title="P1 | Voice Cloning Lab",page_icon="🎙️",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 1280px; }
[data-testid="stSidebar"] { border-right: 1px solid #DDE4E7; }
[data-testid="stMetric"] { border: 1px solid #DDE4E7; border-radius: 12px; padding: 14px; }
h1 { font-weight: 720; letter-spacing: -0.035em; }
h2,h3 { letter-spacing: -0.018em; }
</style>
""",unsafe_allow_html=True)
WS=workspace()
MANIFEST=WS/"manifest.json"
LANGS={"en":"English","de":"German"}
with st.sidebar:
    st.caption("UNIVERSITY OF VIENNA  /  P1")
    st.subheader("Voice Cloning Lab")
    page=st.radio("Workspace",["Experiment","Results","Data & method","System check"],label_visibility="collapsed")
    st.divider()
    st.caption("PRIVATE RESEARCH • MILESTONES 2–3")
    st.markdown("**Protocol**  \n10 / 30 seconds · primary  \n5 / 15 / 20 seconds · exploratory")
    st.caption("No invented model metrics. Experimental audio stays local unless a separately approved hosted run is enabled.")

def get_data():
    if not MANIFEST.is_file():
        return [],[], "No reviewed dataset manifest installed."
    try:
        rows,groups=inventory(MANIFEST)
        return rows,groups,None
    except Exception as e:
        return [],[], f"Dataset unavailable: {type(e).__name__}: {str(e).splitlines()[0][:230]}"

def heading(label,desc):
    st.title(label)
    st.caption(desc)

if page=="Experiment":
    heading("Voice cloning experiment","Compare reference recording length and voice-cloning models using a consistent test sentence set.")
    rows,groups,data_error=get_data()
    a,b,c=st.columns(3)
    a.metric("Reviewed data groups",sum(g["authorized"] for g in groups))
    b.metric("Reference lengths",len(DURATIONS),help="5, 10, 15, 20, and 30 seconds. Not all providers accept every duration.")
    c.metric("Saved experiments",len(history(WS)))
    if data_error:
        st.warning(data_error+" Use Data & method to see how to prepare the private dataset.")
    st.subheader("01  Experimental conditions")
    left,right=st.columns(2,gap="large")
    with left:
        language=st.selectbox("Language",["en","de"],format_func=lambda x: LANGS[x])
        eligible=[g for g in groups if g["language"]==language and g["authorized"]]
        group=st.selectbox("Authorized speaker / dataset",
             [(g["dataset"],g["speaker_id"],g["language"]) for g in eligible],
             format_func=lambda x: f"{x[0]} · {x[1]}",placeholder="No eligible reviewed speaker",disabled=not eligible)
        durations=st.multiselect("Reference recording lengths",list(DURATIONS),default=list(DURATIONS),format_func=lambda d:f"{d} s")
        basis=st.radio("Duration measured as",["file","active"],format_func=lambda x: "Total file length" if x=="file" else "Estimated active speech",help="Total file length is useful for shared provider duration limits. Active speech follows the original primary protocol. Do not mix the two in an analysis.")
    with right:
        models=st.multiselect("Models to compare",list(MODEL_LABELS),default=["qwen-0.6b","qwen-1.7b","xtts"],format_func=lambda x:MODEL_LABELS[x])
        st.info("The same five authored sentences, selected reference utterances and seed are used for each model in a run. Models may fail or be unsupported, and those outcomes remain visible.")
        hosted=st.checkbox("Enable the separately authorized hosted run",disabled=not hosted_enabled(),help="Requires P1_ALLOW_HOSTED=1 in the local server, runtime.json provider approval, documented speaker consent, voice/character limits and API credentials. Never enable without actual authorization.")
        st.caption("ElevenLabs has a 10-second minimum. Public Voxtral lacks the reference encoder. Additional local-model durations are exploratory, pending real verification.")
    st.subheader("02  Review the run matrix")
    cfg=None
    matrix=[]
    try:
        cfg=config_for(WS)
        matrix=plan(models,durations,cfg,hosted)
        if matrix:
            df=pd.DataFrame(matrix)
            df["model"]=df["model"].map(MODEL_LABELS)
            st.dataframe(df.rename(columns={"model":"Model","target_s":"Seconds","condition":"Condition","status":"Readiness","reason":"Reason"}),hide_index=True,width="stretch")
            planned=sum(x["status"]!="Blocked" for x in matrix)
            st.caption(f"{len(matrix)} model × duration conditions · {planned} configured for a runtime attempt. Configuration does not prove model availability.")
        else:
            st.info("Select at least one model and one duration.")
    except Exception as e:
        st.error(f"Runtime configuration unavailable: {str(e).splitlines()[0][:160]}")
    with st.expander("Fixed test sentences",expanded=False):
        items=read_json(ROOT/"configs"/"test_sentences.json")["sentences"]
        for x in items:
            if x["language"]==language: st.markdown(f"- {x['text']}")
    st.subheader("03  Run experiment")
    st.caption("This is an actual model run, not a simulation. The runner checks source/consent hashes, builds nested whole-utterance references and records outputs, timings and metric failures.")
    run_disabled=not (group and models and durations and cfg and any(x["status"]!="Blocked" for x in matrix))
    if st.button("Run selected experiment",type="primary",disabled=run_disabled,key="run_real"):
        try:
            with st.status("Running experiment",expanded=True) as phase:
                directory=execute(WS,group,models,durations,basis,hosted,progress=phase.write)
                meta=read_json(directory/"run.json")
                phase.update(label=f"Run saved: {meta['status']}",state="complete" if meta["status"]=="finished" else "error")
            st.success("Experiment records saved. Open Results to inspect outcomes.")
        except Exception as e:
            st.error(f"Run could not start: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
    if run_disabled:
        st.caption("Run remains disabled until a reviewed speaker, at least one supported configured model and reference lengths are available.")

elif page=="Results":
    heading("Experiment results","Every value comes from saved experiment records. Missing measurements are not zero.")
    dirs=history(WS)
    archived=ROOT/"results"/"metrics"/"german_pilot.json"
    if archived.is_file():
        snapshot=read_json(archived)
        st.subheader("German model comparison · measured pilot")
        st.caption("Archived numeric results from the 26 December CPU pilot. Private recordings are available only in the authorized original workspace. One speaker; five test sentences per duration; total file length, not active speech duration.")
        combined=[]
        for model,run in snapshot.get("runs",{}).items():
            name=MODEL_LABELS.get(run["rows"][0]["model"], model) if run.get("rows") else model
            combined.extend(dict(x,Model=name) for x in run.get("duration_summary",[]))
        if combined:
            df=pd.DataFrame(combined)
            cols=st.columns(3)
            cols[0].metric("Generated",f"{int(df.generated.sum())} / 75")
            cols[1].metric("Similarity scored",int(df.similarity_n.sum()))
            cols[2].metric("WER scored",int(df.wer_n.sum()))
            measures={"mean_cosine":"Mean speaker cosine similarity", "corpus_wer":"Word error rate (%)", "mean_generation_s":"Mean generation time (seconds)","mean_sentence_cer":"Mean sentence character error rate (%)"}
            chosen=st.selectbox("Archived comparison metric",list(measures),format_func=measures.get,key="archived_metric")
            display=df.copy()
            for k in ("corpus_wer","mean_sentence_cer"):
                display[k]=display[k]*100
            st.altair_chart(alt.Chart(display.dropna(subset=[chosen])).mark_line(point=True).encode(x=alt.X("target_s:Q",title="Reference seconds",axis=alt.Axis(values=list(DURATIONS))),y=alt.Y(f"{chosen}:Q",title=measures[chosen],scale=alt.Scale(zero=False)),color=alt.Color("Model:N"),tooltip=["Model","target_s",alt.Tooltip(f"{chosen}:Q",format=".3f"),"generated","similarity_n","wer_n"]),width="stretch")
            st.dataframe(display.rename(columns={"target_s":"Reference seconds","generated":"Generated","similarity_n":"Similarity scored","wer_n":"WER scored",**measures}),hide_index=True,width="stretch")
            st.caption("Cosine similarity is not accuracy. WER is normalized word edits divided by reference words; lower is better. Missing values are not zero. German naturalness is not measured. No population-level inference from one speaker.")
            st.download_button("Download archived numeric results",archived.read_bytes(),file_name="P1_German_Pilot_Results.json",mime="application/json")
        st.divider()
    expansion=ROOT/"results"/"metrics"/"expansion_pilot.json"
    if expansion.is_file():
        x=read_json(expansion)
        st.subheader("Milestone 4 · measured expansion")
        st.caption("Additional real experiments, kept separate from the original three-model German pilot. Partial runs are explicitly marked; no unmeasured scores.")
        summary=[];conditions=[]
        for name,run in x.get("runs",{}).items():
            value=run["overall"]; summary.append(dict(Run=name,Expected=run["expected"],**value))
            conditions.extend(dict(Run=name,**c) for c in run.get("per_condition",[]))
        if summary:
            frame=pd.DataFrame(summary);frame["corpus_wer"]=frame["corpus_wer"]*100
            st.dataframe(frame.rename(columns={"mean_cosine":"Cosine similarity","corpus_wer":"WER (%)","mean_generation_s":"Mean generation (s)"}),hide_index=True,width="stretch")
            with st.expander("Per-condition measured results"):
                st.dataframe(pd.DataFrame(conditions),hide_index=True,width="stretch")
        with st.expander("Recording content matched conditions"):
            if x.get("content_design"):st.dataframe(pd.DataFrame(x["content_design"]["trial_conditions"]),hide_index=True,width="stretch")
            st.caption("Matched reference properties measured independently of generated results. Active speech durations are not the same as total file duration.")
        with st.expander("English reference duration design"):
            for v in x.get("english_reference_design",[]):
                st.caption(str(v.get("speaker"))+" · "+str(v.get("design")));st.dataframe(pd.DataFrame(v["durations"]),hide_index=True,width="stretch")
        st.info("Blinded human naturalness ratings: not available; no responses have been collected. A randomized protocol and blank response form are included in the repository.")
        st.download_button("Download expansion measured records",expansion.read_bytes(),file_name="P1_Expansion_Results.json",mime="application/json")
        st.divider()
    if not dirs:
        if archived.is_file(): st.info("No private audio runs are available in this workspace. The archived results above remain available.")
        else: st.info("No real experiments have been recorded yet. Run an authorized experiment to populate this page.")
        st.markdown("**The results will include:** speaker similarity, word error rate, character error rate, English predicted naturalness, generation time and real-time factor.")
        st.caption("The System check is separate; its non-speech fixtures cannot populate experimental accuracy.")
    else:
        with st.expander("Compare saved runs",expanded=False):
            st.caption("Keep each speaker, language, duration basis and run separate. This table is a descriptive comparison, not a causal German-versus-English ranking.")
            choice=st.selectbox("Comparison metric",list(METRICS),format_func=lambda m:METRICS[m][0],key="comparison_metric")
            combined=[]
            for d in dirs:
                m=read_json(d/"run.json")
                for v in metric_values(results(d),choice):
                    combined.append(dict(v,run_id=d.name))
            if combined:
                df=pd.DataFrame(combined)
                summary=df.groupby(["run_id","language","speaker_id","duration_basis","model","target_s"],dropna=False,as_index=False)["value"].agg(["mean","count"])
                summary["model"]=summary["model"].map(MODEL_LABELS)
                st.dataframe(summary,hide_index=True,width="stretch")
                st.download_button("Download comparison summary CSV",summary.to_csv(index=False).encode(),file_name="comparison_summary.csv",mime="text/csv")
            else: st.info("No measured values for this metric across saved runs.")
        directory=st.selectbox("Saved experiment",dirs,format_func=lambda x:x.name)
        meta=read_json(directory/"run.json")
        data=results(directory)
        st.caption(f"Dataset: {meta['dataset']} · Speaker: {meta['speaker_id']} · {LANGS[meta['language']]} · {meta['duration_basis']} duration · seed {meta['seed']}")
        st.caption(f"Run status: {meta['status']}. One speaker and one language per run. Compare matched conditions only.")
        if meta.get("error"): st.error(meta["error"])
        with st.expander("Saved experiment plan"):
            if meta.get("plan"): st.dataframe(pd.DataFrame(meta["plan"]),hide_index=True,width="stretch")
            st.caption("The plan records requested conditions even when preparation, authorization or model loading failed.")
        refs_file=directory/"references"/"references.json"
        if refs_file.exists():
            refs_doc=read_json(refs_file)
            with st.expander("Reference preparation and failures",expanded=not data):
                prepared=refs_doc["references"]
                if prepared:
                    st.dataframe(pd.DataFrame([{"Target (s)":r["target_s"],"File (s)":r["actual_s"],"Active (s)":r["active_s"],"Utterances":len(r["utterance_ids"]),"Nested":r["nested"]} for r in prepared]),hide_index=True,width="stretch")
                for f in refs_doc["failures"]: st.warning(f"{f.get('target_s','Clip')} · {f.get('detail','Preparation failed')}")
        generated=[r for r in data if r.get("status")=="generated"]
        a,b,c=st.columns(3)
        a.metric("Generated recordings",len(generated))
        b.metric("Blocked conditions",sum(r.get("status")=="blocked" for r in data))
        c.metric("Failed records",sum(r.get("status") in ("failed","cleanup_failed") for r in data))
        if not generated: st.warning("No generated recordings or quality measurements for this run.")
        st.subheader("Compare model performance")
        if data:
            metric=st.selectbox("Metric",list(METRICS),format_func=lambda m:METRICS[m][0])
            st.caption(METRICS[metric][1])
            values=metric_values(data,metric)
            if values:
                frame=pd.DataFrame(values)
                grouped=frame.groupby(["model","target_s"],as_index=False)["value"].agg(["mean","count"]).reset_index(drop=True)
                grouped["Model"]=grouped["model"].map(MODEL_LABELS)
                chart=alt.Chart(grouped).mark_line(point=True).encode(
                    x=alt.X("target_s:Q",title="Reference seconds",scale=alt.Scale(domain=[5,30]),axis=alt.Axis(values=list(DURATIONS))),
                    y=alt.Y("mean:Q",title=METRICS[metric][0]+(" (%)" if metric in ("wer","cer") else ""),scale=alt.Scale(zero=False)),
                    color=alt.Color("Model:N",title=None),tooltip=["Model:N","target_s:Q",alt.Tooltip("mean:Q",format=".3f"),"count:Q"])
                st.altair_chart(chart,width="stretch")
                st.dataframe(grouped[["Model","target_s","mean","count"]].rename(columns={"target_s":"Seconds","mean":"Mean measured value","count":"Measured sentences"}),hide_index=True,width="stretch")
                st.caption("Means use only available generated rows. Unequal counts or unpaired utterances do not justify ranking models.")
            else: st.info("Not available. No actual measurements for the selected metric.")
            st.subheader("Listen and inspect")
            if generated:
                idx=st.selectbox("Recording",range(len(generated)),format_func=lambda j:f"{MODEL_LABELS.get(generated[j]['model'],generated[j]['model'])} · {generated[j]['target_s']} s · {generated[j].get('test_id')}")
                row=generated[idx]
                st.markdown(f"**Target sentence:** {row.get('generated_sentence','Not available')}")
                if row.get("hypothesis"): st.markdown(f"**Whisper transcript:** {row['hypothesis']}")
                try:
                    original,cloned,held=authorized_audio(WS,directory,row)
                    a,b=st.columns(2)
                    with a:
                        st.markdown("**Original conditioning reference**")
                        st.audio(original.read_bytes(),format="audio/wav")
                        st.caption("This clip contains different text from the target sentence.")
                        if held:
                            item=st.selectbox("Independent original recording",held,format_func=lambda h:h.uid)
                            from p1voice.audio import load_audio,save_wav
                            import tempfile
                            with tempfile.TemporaryDirectory() as tmp:
                                p=Path(tmp)/"original.wav";save_wav(load_audio(item.audio),p)
                                st.audio(p.read_bytes(),format="audio/wav")
                            st.caption("Used for same-speaker comparison, not included in conditioning audio.")
                    with b:
                        st.markdown("**Generated cloned voice**")
                        st.audio(cloned.read_bytes(),format="audio/wav")
                        st.caption("Generated audio is an AI synthesis, not an original speaker recording.")
                except Exception as e: st.warning(f"Audio playback blocked: {str(e).splitlines()[0][:160]}")
                for a,m in zip(st.columns(3),["speaker_similarity","wer","predicted_naturalness"]):
                    val=row.get(m)
                    disp="Not available" if val is None else (f"{100*val:.2f}%" if m=="wer" else f"{val:.3f}")
                    a.metric(METRICS[m][0],disp)
                with st.expander("Metrics unavailable / timing details"):
                    st.json({k:row.get(k) for k in ("metric_errors","model_version","generation_settings","model_load_s","reference_processing_s","generation_s","output_audio_s","rtf","latency_type","peak_vram_allocated_bytes","peak_vram_reserved_bytes")})
            st.subheader("All actual records")
            visible=["model","target_s","actual_s","active_s","status","test_id","speaker_similarity","wer","cer","predicted_naturalness","generation_s","rtf","error"]
            table=pd.DataFrame(data).reindex(columns=visible)
            st.dataframe(table,hide_index=True,width="stretch")
            st.caption("Unavailable cells are null. WER/CER in the raw table are fractions, not percentages.")
            csv_path=directory/"results"/"pilot.csv"
            if csv_path.is_file():
                a,b=st.columns(2)
                with a: st.download_button("Download real results CSV",csv_path.read_bytes(),file_name=f"{directory.name}.csv",mime="text/csv")
                with b: st.download_button("Download real results JSON",(directory/"results"/"pilot.json").read_bytes(),file_name=f"{directory.name}.json",mime="application/json")

elif page=="Data & method":
    heading("Dataset and evaluation design","A transparent, reproducible protocol for comparing voice cloning on English and German.")
    st.subheader("Candidate speech datasets")
    st.markdown("**German:** [Thorsten-Voice Neutral](https://zenodo.org/records/5525342) — 23+ hours and 22,668 phrases; independently reviewed donor permission for the local German pilot.")
    st.markdown("**English:** [AlephTTS](https://huggingface.co/datasets/alejandro-hp/AlephTTS-data) — 854 clips, about 47 minutes; conditional local candidate.")
    st.markdown("**German reserve:** [Mucky Voice](https://huggingface.co/datasets/Muckylixx/mucky-voice-final) — 11,817 clips, 43.7 hours; donor expressly permits cloning research, but adult status and actual experiment authorization must be verified.")
    st.warning("Public availability is not permission to clone a speaker. Common Voice is excluded. Candidate source files may be staged for data auditing; only independently reviewed permissions and the manifest gate enable synthesis. Hosted use remains off.")
    source_audit=ROOT/"results"/"logs"/"local_source_audit.json"
    if source_audit.is_file():
        data=read_json(source_audit)
        st.subheader("Recorded source-data audit (26 December 2026)")
        st.dataframe(pd.DataFrame(data["datasets"]),hide_index=True,width="stretch")
        st.caption("Historical measured source audit, not a claim that the current computer has the files. Reference and held-out candidate recordings are distinct; this historic audit predates the German donor permission review.")
    st.subheader("Current private data")
    rows,groups,error=get_data()
    if error: st.info(error)
    else:
        st.dataframe(pd.DataFrame(groups),hide_index=True,width="stretch")
        st.caption("Authorization means local manifest and evidence hashes passed. Student must independently verify real consent scope. No synthetic fixtures can qualify.")
    st.markdown("To add your authorized data: set **P1_WORKSPACE** to a private directory, put the reviewed **manifest.json** and referenced audio/evidence there, and configure **runtime.json**. See docs/reproduction.md and docs/dashboard.md. The app does not import unreviewed web recordings or set consent declarations itself.")
    st.subheader("How we evaluate the clone")
    for metric,(label,meaning) in METRICS.items():
        st.markdown(f"**{label}** — {meaning}")
    st.markdown("**Human listening:** blinded native-language ratings of similarity, intelligibility and naturalness are a separate planned evaluation. The dashboard does not invent listener scores or collapse different metrics into a single accuracy percentage.")
    st.divider()
    st.caption("Protocol: 10 and 30 seconds of estimated active speech are the original primary conditions. 5, 15 and 20 seconds are additional exploratory comparisons; the total-file-length option is a separate comparison. Use independent held-out originals and report limitations of cross-language speaker metrics.")

else:
    heading("System check","Verify the implementation separately from scientific voice-cloning performance.")
    hw=hardware()
    a,b,c=st.columns(3)
    a.metric("Logical CPUs",hw["cpu_logical"])
    b.metric("RAM",f"{hw['ram_total_bytes']/2**30:.1f} GiB")
    c.metric("Python",hw["python"])
    st.caption("Real local hardware information. GPU/weights are checked by the selected runtime when a model starts.")
    st.warning("This engineering check uses non-speech synthetic tones. It creates no cloned voice, no model accuracy scores, and makes no external API request.")
    runtime_audit=ROOT/"results"/"logs"/"local_runtime_audit.json"
    if runtime_audit.is_file():
        data=read_json(runtime_audit)
        st.subheader("Local model runtime verification (26 December 2026)")
        st.dataframe(pd.DataFrame(data["models"]),hide_index=True,width="stretch")
        st.caption("Historical CPU engineering check: model loading and fixed algorithmic formant speech only. This is not a human voice-cloning experiment and is not included in Results or quality metrics.")
    if st.button("Run safe implementation check",key="run_smoke",type="primary"):
        output=WS/"engineering_checks"
        with st.spinner("Checking preprocessing and model safety gates"): smoke(output,DURATIONS)
    p=WS/"engineering_checks"/"smoke_summary.json"
    if p.is_file():
        r=read_json(p)
        st.success("Engineering check completed; no real inference performed.")
        a,b,c=st.columns(3)
        a.metric("Test tone clips",r["fixture_count"])
        b.metric("Prepared references",r["reference_count"])
        c.metric("Blocked unauthorized calls",r["gate_records"])
        st.dataframe(pd.DataFrame(r["reference_measurements"])[["id","target_s","actual_s","sample_rate"]],hide_index=True,width="stretch")
        st.caption(f"Measured preprocessing wall time: {r['elapsed_preprocessing_s']:.3f} seconds. Peak process RSS: {r['peak_process_rss_mb']} MiB.")
        st.download_button("Download engineering log",p.read_bytes(),file_name="engineering_smoke_summary.json",mime="application/json")
    else: st.info("Select the engineering check to exercise the actual preprocessing code and authorization gates.")
st.divider()
st.caption("[AI] Interface and research workflow code generated with ChatGPT; student review and explanation required. See AI_USAGE.md. [/AI]")
# ==== End AI-generated ====
