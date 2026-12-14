import os
import tempfile
import streamlit as st
import config
from ingestion import load_pdf, split_documents
from vector_store import VectorStoreManager
from chain import RAGAssistant

# Page configuration
st.set_page_config(
    page_title="RAGCraft AI - Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean, modern RAGCraft-inspired UI
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6B7280;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .source-card {
        background-color: #F8FAFC;
        border-left: 3px solid #4F46E5;
        padding: 0.75rem 1rem;
        border-radius: 0.375rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: #1E293B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_manager" not in st.session_state:
    st.session_state.vector_manager = None
if "assistant" not in st.session_state:
    st.session_state.assistant = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0


def index_files(file_paths, display_names, api_key, chunk_size, chunk_overlap, llm_model, embed_model):
    """Loads, splits, embeds, and indexes PDF files into the vector store."""
    os.environ["GOOGLE_API_KEY"] = api_key
    config.GOOGLE_API_KEY = api_key
    config.CHUNK_SIZE = chunk_size
    config.CHUNK_OVERLAP = chunk_overlap
    config.LLM_MODEL = llm_model
    config.EMBEDDING_MODEL = embed_model

    vector_manager = VectorStoreManager()
    assistant = RAGAssistant()

    all_chunks = []
    for path, name in zip(file_paths, display_names):
        raw_docs = load_pdf(path)
        for doc in raw_docs:
            doc.metadata["source"] = name
        chunks = split_documents(raw_docs)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No extractable text found in the selected PDF(s).")

    ids = vector_manager.add_documents(all_chunks)
    st.session_state.vector_manager = vector_manager
    st.session_state.assistant = assistant
    st.session_state.indexed_files = display_names
    st.session_state.total_chunks = len(ids)


# Sidebar: Configuration & Document Ingestion
with st.sidebar:
    st.markdown("## ⚙️ RAGCraft AI Studio")
    st.caption("Configure your RAG pipeline & knowledge base")

    with st.expander("🔑 API & Model Settings", expanded=True):
        api_key = st.text_input(
            "Google API Key",
            value=config.GOOGLE_API_KEY or "",
            type="password",
            help="Loaded from .env by default. Override here if needed.",
        )
        llm_model = st.text_input("LLM Model", value=config.LLM_MODEL)
        embed_model = st.text_input("Embedding Model", value=config.EMBEDDING_MODEL)

    with st.expander("🧩 Chunking & Retrieval", expanded=False):
        chunk_size = st.slider("Chunk Size", min_value=200, max_value=3000, value=config.CHUNK_SIZE, step=100)
        chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=1000, value=config.CHUNK_OVERLAP, step=50)
        top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=10, value=config.TOP_K_RESULTS)

    st.divider()
    st.markdown("### 📄 Knowledge Base")

    doc_source = st.radio(
        "Document Source",
        ["Default (HR-Policy.pdf)", "Upload PDF(s)"],
        index=0,
    )

    uploaded_files = None
    if doc_source == "Upload PDF(s)":
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

    if st.button("🚀 Build / Rebuild Index", use_container_width=True, type="primary"):
        if not api_key:
            st.error("Please provide a valid Google API Key.")
        else:
            with st.spinner("Extracting text, chunking, and generating embeddings..."):
                try:
                    if doc_source == "Default (HR-Policy.pdf)":
                        if not os.path.exists(config.PDF_PATH):
                            st.error(f"Default file not found at {config.PDF_PATH}")
                        else:
                            index_files(
                                [config.PDF_PATH],
                                ["HR-Policy.pdf"],
                                api_key,
                                chunk_size,
                                chunk_overlap,
                                llm_model,
                                embed_model,
                            )
                            st.success("Knowledge base indexed!")
                    else:
                        if not uploaded_files:
                            st.warning("Please upload at least one PDF file first.")
                        else:
                            temp_paths = []
                            names = []
                            for uf in uploaded_files:
                                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                                    tmp.write(uf.read())
                                    temp_paths.append(tmp.name)
                                    names.append(uf.name)
                            try:
                                index_files(
                                    temp_paths,
                                    names,
                                    api_key,
                                    chunk_size,
                                    chunk_overlap,
                                    llm_model,
                                    embed_model,
                                )
                                st.success(f"Indexed {len(names)} file(s)!")
                            finally:
                                for p in temp_paths:
                                    if os.path.exists(p):
                                        os.remove(p)
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

    st.divider()
    # Knowledge Base Status Metrics
    st.markdown("### 📊 Index Status")
    col1, col2 = st.columns(2)
    col1.metric("Documents", len(st.session_state.indexed_files))
    col2.metric("Chunks", st.session_state.total_chunks)

    if st.session_state.indexed_files:
        st.caption("**Active Files:** " + ", ".join(st.session_state.indexed_files))
    else:
        st.info("No index built yet. Click **Build / Rebuild Index** to start.")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Main Workspace
st.markdown('<div class="main-header">RAGCraft AI — Document Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask grounded questions against your indexed PDF documents with source citations.</div>',
    unsafe_allow_html=True,
)

# Auto-index default HR-Policy.pdf on initial load if API key is available
if st.session_state.vector_manager is None and api_key and os.path.exists(config.PDF_PATH):
    with st.spinner("Initializing default knowledge base (HR-Policy.pdf)..."):
        try:
            index_files(
                [config.PDF_PATH],
                ["HR-Policy.pdf"],
                api_key,
                chunk_size,
                chunk_overlap,
                llm_model,
                embed_model,
            )
        except Exception as e:
            st.warning(f"Auto-indexing skipped: {e}")

# Suggested starter prompts when chat is empty
if not st.session_state.messages:
    st.markdown("#### 💡 Suggested Questions")
    q_cols = st.columns(3)
    sample_questions = [
        "What is the leave and vacation policy?",
        "What are the standard working hours and remote work rules?",
        "Summarize the key employee benefits in this document.",
    ]
    for idx, sample in enumerate(sample_questions):
        if q_cols[idx].button(sample, use_container_width=True):
            st.session_state.pending_prompt = sample
            st.rerun()

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Retrieved Context ({len(msg['sources'])} chunks)"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"""<div class="source-card">
                        <strong>Chunk {i}</strong> — <em>{src['source']}</em> (Page {src['page']})<br><br>
                        {src['content']}
                        </div>""",
                        unsafe_allow_html=True,
                    )

# Handle Chat Input (typed or clicked sample question)
user_query = st.chat_input("Ask a question about your documents...")
if "pending_prompt" in st.session_state:
    user_query = st.session_state.pop("pending_prompt")

if user_query:
    if st.session_state.vector_manager is None or st.session_state.assistant is None:
        st.error("Please build the knowledge base index from the sidebar first.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Retrieve & Generate Answer
        with st.chat_message("assistant"):
            with st.spinner("Searching context and generating answer..."):
                try:
                    retrieved_docs = st.session_state.vector_manager.search(
                        user_query, k=top_k
                    )
                    answer = st.session_state.assistant.generate_answer(
                        user_query, retrieved_docs
                    )
                    st.markdown(answer)

                    sources_payload = [
                        {
                            "source": os.path.basename(doc.metadata.get("source", "Document")),
                            "page": doc.metadata.get("page", "N/A"),
                            "content": doc.page_content,
                        }
                        for doc in retrieved_docs
                    ]

                    if sources_payload:
                        with st.expander(f"📚 Retrieved Context ({len(sources_payload)} chunks)"):
                            for i, src in enumerate(sources_payload, start=1):
                                st.markdown(
                                    f"""<div class="source-card">
                                    <strong>Chunk {i}</strong> — <em>{src['source']}</em> (Page {src['page']})<br><br>
                                    {src['content']}
                                    </div>""",
                                    unsafe_allow_html=True,
                                )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources_payload,
                        }
                    )
                except Exception as e:
                    st.error(f"Error generating response: {e}")
