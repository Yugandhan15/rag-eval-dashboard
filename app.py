import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from retrievers import build, evaluate, make_chunks


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


st.title("RAG Evaluation Dashboard")
pdf = st.file_uploader("PDF", type="pdf")
csv = st.file_uploader("Test questions (CSV: question,page)", type="csv")
k = st.slider("Results checked (k)", 1, 10, 3)

if pdf and csv and st.button("Run evaluation"):
    chunks = make_chunks([p.extract_text() or "" for p in PdfReader(pdf).pages])
    table = pd.read_csv(csv)
    if not chunks or table.empty or not {"question", "page"} <= set(table.columns):
        st.error("Need a text PDF and a CSV with question and page columns.")
        st.stop()
    model = load_model()
    methods = build([t for _, t in chunks],
                    lambda x: model.encode(x, normalize_embeddings=True))
    questions = list(zip(table["question"], table["page"]))
    results = pd.DataFrame(evaluate(methods, chunks, questions, k)).set_index("Method")
    st.dataframe(results)
    st.bar_chart(results[["Hit rate", "MRR"]], stack=False)
