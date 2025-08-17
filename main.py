import os
import urllib.parse as urlparse
import streamlit as st
from dataprocessing import load_bbc_dataset, InvertedIndex, tokenize
from languagemodel import boolean_retrieve
from bm25 import BM25

# Page Configuration

st.set_page_config(
    page_title="IR Project",
    page_icon="📚",
    layout="wide"
)


# Header Image & Title

st.markdown(
    "<h1 style='text-align: center; color: #2E86C1;'>📚 Information Retrieval on BBC Tech Dataset</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center; font-size: 18px; color: gray;'>Using Boolean Retrieval & BM25 Models</p>",
    unsafe_allow_html=True
)

# Load Dataset

@st.cache_data(show_spinner=True)
def _load_and_index(folder: str):
    docs = load_bbc_dataset(folder)
    index = InvertedIndex()
    index.build(docs)
    return docs, index

# Sidebar - Dataset & Params
with st.sidebar:
    st.header("📂 Dataset Settings")
    dataset_dir = st.text_input("Path to dataset folder", value="bbc_tech")
    k = st.slider("🔝 Top-K Results", 1, 10, 5)

    with st.expander("⚙️ Advanced (BM25 Parameters)"):
        k1 = st.number_input("k1", value=1.5, step=0.1, format="%.2f")
        b = st.number_input("b", value=0.75, step=0.05, format="%.2f")

try:
    docs, index = _load_and_index(dataset_dir)
    bm25 = BM25(index, k1=k1, b=b)
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

# Document Reading Mode-
qp = st.query_params
doc_param = qp.get("doc")
if doc_param:
    doc_name = doc_param if isinstance(doc_param, str) else doc_param[0]
    if doc_name in docs:
        st.markdown(f"<h2>📄 {doc_name}</h2>", unsafe_allow_html=True)
        st.write(docs[doc_name])
    st.stop()

# Search Interface
st.success(f"✅ Loaded {len(docs)} documents from '{dataset_dir}'. Vocabulary size: {len(index)}")

query = st.text_input(
    "🔍 Enter your query",
    value="microsoft search engine",
    help="Supports Boolean operators: AND, OR, NOT, parentheses (e.g., 'microsoft AND (search OR engine)')"
)

if st.button("🚀 Search") or query:
    col1, col2 = st.columns(2)

    # Boolean Results
    with col1:
        st.markdown("## 🔎 Boolean Retrieval")
        bool_results = boolean_retrieve(query, index)
        if not bool_results:
            st.info("No Boolean match found.")
        else:
            for i, doc_id in enumerate(bool_results[:k], start=1):
                snippet = docs[doc_id][:200].replace("\n", " ") + "..."
                view_link = f"?doc={urlparse.quote(doc_id)}"
                st.markdown(
                    f"**{i}. {doc_id}**  \n_{snippet}_  \n[📖 Open Document]({view_link})"
                )

    # BM25 Results
    with col2:
        st.markdown("## 📊 BM25 Retrieval")
        bm25_scored = bm25.top_k(query, k=k)
        if not bm25_scored:
            st.info("No BM25 match found.")
        else:
            for i, (doc_id, score) in enumerate(bm25_scored, start=1):
                snippet = docs[doc_id][:200].replace("\n", " ") + "..."
                view_link = f"?doc={urlparse.quote(doc_id)}"
                st.markdown(
                    f"**{i}. {doc_id}** — score: `{score:.4f}`  \n_{snippet}_  \n[📖 Open Document]({view_link})"
                )

# Footer
st.divider()
st.markdown(
    "<p style='text-align: center; color: gray;'>🎓 Final IR Project by <b>Subarna Dahal</b></p>",
    unsafe_allow_html=True
)
