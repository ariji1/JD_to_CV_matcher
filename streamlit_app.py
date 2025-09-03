import json
import os
import requests
import streamlit as st

# Avoid requiring Streamlit secrets; use env var or default
API_BASE = os.environ.get("API_BASE", "http://localhost:7860")

st.set_page_config(page_title="JD Matcher (Ollama)", layout="wide")
st.title("JD Matcher (Ollama)")

with st.sidebar:
    st.header("Server")
    api_base = st.text_input("API Base", value=API_BASE)
    st.caption("Ensure FastAPI is running on port 7860")

st.header("1) Ingest Data")
ingest_mode = st.radio("Source", ["Local CSV", "Kaggle"], horizontal=True)
csv_path = None
kaggle_dataset = None
csv_filename = None
text_col = st.text_input("Text column", value="User_Skills")
id_col = st.text_input("ID column", value="User_ID")

if ingest_mode == "Local CSV":
    csv_path = st.text_input("CSV path", value="Ollama-JD/Job Datsset.csv")
else:
    kaggle_dataset = st.text_input("Kaggle dataset", value="")
    csv_filename = st.text_input("CSV filename inside dataset", value="")

if st.button("Ingest"):
    try:
        payload = {"text_column": text_col, "id_column": id_col}
        if csv_path:
            payload["csv_path"] = csv_path
        if kaggle_dataset:
            payload["kaggle_dataset"] = kaggle_dataset
        if csv_filename:
            payload["csv_filename"] = csv_filename
        r = requests.post(f"{api_base}/ingest", json=payload, timeout=600)
        st.success(r.json())
    except Exception as e:
        st.error(str(e))

st.header("2) Build Rubric from JD")
jd_text = st.text_area("Job Description", height=220, value="")
if st.button("Build Rubric"):
    try:
        r = requests.post(f"{api_base}/rubric", json={"job_description": jd_text}, timeout=300)
        st.json(r.json())
    except Exception as e:
        st.error(str(e))

st.header("3) Evaluate Candidates")
top_k_eval = st.number_input("Shortlist size for evaluation", min_value=5, max_value=200, value=30)
if st.button("Evaluate"):
    try:
        r = requests.post(f"{api_base}/evaluate", json={"job_description": jd_text, "top_k": int(top_k_eval)}, timeout=1200)
        evals = r.json()
        st.session_state["evals"] = evals
        st.success(f"Evaluated {len(evals)} candidates")
        st.dataframe(evals)
    except Exception as e:
        st.error(str(e))

st.header("4) Select Top Candidates")
shortlist_k = st.number_input("Shortlist K", min_value=10, max_value=200, value=40)
top_k = st.number_input("Top K", min_value=1, max_value=10, value=3)
if st.button("Select Top"):
    try:
        r = requests.post(
            f"{api_base}/select_top",
            json={"job_description": jd_text, "shortlist_k": int(shortlist_k), "top_k": int(top_k)},
            timeout=1800,
        )
        results = r.json()
        for i, cand in enumerate(results, 1):
            st.subheader(f"#{i} — Candidate {cand['id']} — Score {cand['score']:.2f}")
            st.write(cand["explanation"])
            with st.expander("Email"):
                st.write(cand["email"]) 
            with st.expander("Resume Text"):
                st.write(cand["text"]) 
    except Exception as e:
        st.error(str(e))


# Orchestrate (Agentic-style) end-to-end
st.header("5) Orchestrate Pipeline")
st.caption("Runs ingest → rubric → evaluate → select_top in sequence")
if st.button("Run End-to-End"):
    try:
        with st.spinner("Ingesting..."):
            payload = {"text_column": text_col, "id_column": id_col}
            if csv_path:
                payload["csv_path"] = csv_path
            if kaggle_dataset:
                payload["kaggle_dataset"] = kaggle_dataset
            if csv_filename:
                payload["csv_filename"] = csv_filename
            _ = requests.post(f"{api_base}/ingest", json=payload, timeout=600)

        with st.spinner("Building rubric..."):
            _ = requests.post(f"{api_base}/rubric", json={"job_description": jd_text}, timeout=300)

        with st.spinner("Evaluating candidates..."):
            _ = requests.post(
                f"{api_base}/evaluate",
                json={"job_description": jd_text, "top_k": int(top_k_eval)},
                timeout=1200,
            )

        with st.spinner("Selecting top candidates..."):
            r = requests.post(
                f"{api_base}/select_top",
                json={"job_description": jd_text, "shortlist_k": int(shortlist_k), "top_k": int(top_k)},
                timeout=1800,
            )
        results = r.json()
        st.success("Pipeline complete")
        for i, cand in enumerate(results, 1):
            st.subheader(f"#{i} — Candidate {cand['id']} — Score {cand['score']:.2f}")
            st.write(cand["explanation"])
            with st.expander("Email"):
                st.write(cand["email"]) 
            with st.expander("Resume Text"):
                st.write(cand["text"]) 
    except Exception as e:
        st.error(str(e))


