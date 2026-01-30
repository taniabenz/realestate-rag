import streamlit as st
from rag_core import index_pdf, retrieve, answer_with_citations

st.set_page_config(page_title="Real Estate RAG", layout="wide")

st.title("🏢 Real Estate Document Q&A")
st.caption("Ask questions about leases and get cited answers (RAG).")

# --- Sidebar controls ---
st.sidebar.header("Scope")

property_id = st.sidebar.selectbox("Property", ["P1"])
doc_type = st.sidebar.selectbox("Document type", ["lease"])

st.sidebar.divider()
st.sidebar.header("Indexing")

pdf_path = st.sidebar.text_input("PDF path", value="data/P1/lease.pdf")

if st.sidebar.button("Re-index this PDF"):
    with st.spinner("Indexing PDF..."):
        try:
            n = index_pdf(pdf_path, property_id=property_id, doc_type=doc_type)
            st.sidebar.success(f"Indexed {n} chunks")
        except Exception as e:
            st.sidebar.error(f"Indexing failed: {e}")

# --- Main Q&A area ---
st.subheader("Ask a question")

question = st.text_input("Question", value="What is the renewal notice period in this lease?")

col1, col2 = st.columns([1, 1])
with col1:
    k = st.slider("How many sources to retrieve", min_value=3, max_value=10, value=5)

ask = st.button("Ask")

if ask:
    with st.spinner("Retrieving relevant clauses..."):
        hits = retrieve(question, property_id=property_id, doc_type=doc_type, k=k)

    if not hits:
        st.warning("No sources found for that query. Try a different question.")
    else:
        with st.spinner("Generating answer with citations..."):
            answer = answer_with_citations(question, hits)

        st.markdown("### ✅ Answer")
        st.write(answer)

        st.markdown("### 📌 Sources")
        for i, (doc, meta) in enumerate(hits, start=1):
            st.markdown(f"**Source {i}** — page **{meta['page']}**, chunk **{meta['chunk_index']}**")
            with st.expander(f"Show Source {i} text"):
                st.write(doc)
