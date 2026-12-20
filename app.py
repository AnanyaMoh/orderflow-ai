"""Review UI:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from orderflow.pipeline import build_default_pipeline
from orderflow.synth import read_jsonl

st.set_page_config(page_title="OrderFlow AI", layout="wide")
st.title("OrderFlow AI")
st.caption("Classify an order email, extract its fields, and see whether it can be auto-accepted.")


@st.cache_resource
def load_pipeline():
    return build_default_pipeline()


try:
    pipe = load_pipeline()
except FileNotFoundError as err:
    st.error(f"{err}")
    st.stop()

samples = read_jsonl("data/test.jsonl")[:25] if Path("data/test.jsonl").exists() else []
with st.sidebar:
    st.write("**Extractor:** " + ("LLM (Groq) with rule fallback" if pipe.llm else "rule-based (offline)"))
    choice = st.selectbox("Load a sample email", ["(none)"] + [f"{r['id']} - {r['intent']}" for r in samples])
default = next((r["text"] for r in samples if choice.startswith(r["id"])), "")
email = st.text_area("Email text", value=default, height=320)

if st.button("Process", type="primary", disabled=len(email.strip()) < 20):
    res = pipe.process(email)
    left, right = st.columns(2)
    left.metric("Intent", res.intent.replace("_", " "), f"{res.intent_confidence:.0%} confidence")
    if res.needs_review:
        right.warning("Needs human review")
        for issue in res.issues:
            right.write(f"- {issue}")
    else:
        right.success("Can be auto-accepted")
    st.subheader("Extracted order")
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Customer:** {res.order.customer or '-'}")
    c2.write(f"**PO number:** {res.order.po_number or '-'}")
    c3.write(f"**Delivery date:** {res.order.delivery_date or '-'}")
    if res.order.items:
        st.dataframe(pd.DataFrame([i.model_dump() for i in res.order.items]), hide_index=True)
    with st.expander("Raw JSON"):
        st.json(res.model_dump(mode="json"))
