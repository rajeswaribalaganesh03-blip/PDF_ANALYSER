import shutil
import tempfile
from pathlib import Path
import streamlit as st

from config import (
    DOCS_DIR,
    GEMINI_MODEL,
    GROQ_MODEL,
    PROVIDER,
    SUPPORTED_EXTENSIONS,
)
from graph import ask_rag, build_rag_graph
from ingestion import UnsupportedFileError, build_vector_store, load_documents, split_documents

st.set_page_config(
    page_title="PDF Analyser",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Production-ready purple theme (high-contrast dark violet surface)
st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 85% 0%, rgba(139, 92, 246, 0.22) 0%, rgba(109, 40, 217, 0.08) 38%, transparent 65%),
                linear-gradient(180deg, #120b24 0%, #0b0716 55%, #07040f 100%);
            color: #f3e8ff;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #180f30 0%, #100922 100%);
            border-right: 1px solid rgba(167, 139, 250, 0.18);
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(38, 20, 74, 0.92) 0%, rgba(23, 12, 48, 0.94) 100%);
            border: 1px solid rgba(192, 132, 252, 0.28);
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 16px;
            box-shadow: 0 12px 32px rgba(9, 4, 22, 0.45);
        }
        .hero-title {
            font-size: 1.7rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 6px 0;
            color: #faf5ff;
        }
        .hero-sub {
            color: #d8b4fe;
            font-size: 0.95rem;
            margin: 0;
        }
        .pill {
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            background: rgba(139, 92, 246, 0.2);
            color: #e9d5ff;
            border: 1px solid rgba(192, 132, 252, 0.42);
            margin-right: 8px;
        }
        .source-chip {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 8px;
            font-size: 0.8rem;
            background: rgba(59, 28, 110, 0.75);
            border: 1px solid rgba(192, 132, 252, 0.35);
            color: #f3e8ff;
            margin: 6px 6px 0 0;
        }
        .rewrite-box {
            font-size: 0.83rem;
            color: #e9d5ff;
            background: rgba(29, 15, 58, 0.82);
            border-left: 3px solid #a855f7;
            padding: 7px 12px;
            border-radius: 0 8px 8px 0;
            margin-top: 8px;
        }
        div[data-testid="stMetric"] {
            background: rgba(29, 15, 58, 0.82);
            border: 1px solid rgba(167, 139, 250, 0.24);
            border-radius: 12px;
            padding: 10px 14px;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #7c3aed 0%, #9333ea 100%);
            border: 1px solid rgba(216, 180, 254, 0.35);
            color: #ffffff;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #8b5cf6 0%, #a855f7 100%);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

active_model = GEMINI_MODEL if PROVIDER == "gemini" else GROQ_MODEL

# Sidebar controls
with st.sidebar:
    st.markdown("### Index & Session")
    backend = st.selectbox("Vector Store", ["chroma", "faiss"], index=0)
    thread_id = st.text_input("Conversation Thread ID", value="pdf-analyser-session-1").strip() or "pdf-analyser-session-1"
    uploaded_files = st.file_uploader(
        "Upload PDF / TXT (or test .docx error)",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    use_sample_docs = st.checkbox("Include sample_docs folder", value=True)

    col_a, col_b = st.columns(2)
    rebuild_btn = col_a.button("Rebuild Index", type="primary", use_container_width=True)
    clear_btn = col_b.button("Clear Chat", use_container_width=True)

    st.divider()
    st.markdown("### Active Runtime")
    st.caption(f"Provider: `{PROVIDER.upper()}`")
    st.caption(f"Model: `{active_model}`")

# Session state initialization
if "rag_app" not in st.session_state:
    st.session_state.rag_app = None
    st.session_state.chunk_count = 0
    st.session_state.doc_count = 0
    st.session_state.chat_history = []
    st.session_state.ingest_warnings = []
    st.session_state.pending_prompt = None
    st.session_state.last_error = None

if clear_btn:
    st.session_state.chat_history = []
    st.session_state.last_error = None
    st.rerun()


def build_index():
    st.session_state.last_error = None
    paths = []
    warnings = []

    if use_sample_docs and DOCS_DIR.exists():
        for p in sorted(DOCS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(p)

    tmp_dir = None
    try:
        if uploaded_files:
            tmp_dir = Path(tempfile.mkdtemp(prefix="pdf_analyser_uploads_"))
            for uf in uploaded_files:
                dest = tmp_dir / Path(uf.name).name
                dest.write_bytes(uf.getbuffer())
                paths.append(dest)

        if not paths:
            st.session_state.last_error = "No files selected. Enable sample_docs or upload PDF/TXT files."
            return

        docs, load_warnings = load_documents(paths)
        warnings.extend(load_warnings)
        if not docs:
            st.session_state.last_error = "No valid PDF/TXT documents could be loaded."
            return

        chunks = split_documents(docs)
        vector_store = build_vector_store(chunks, backend=backend)
        st.session_state.rag_app = build_rag_graph(vector_store)
        st.session_state.chunk_count = len(chunks)
        st.session_state.doc_count = len({d.metadata.get("source", i) for i, d in enumerate(docs)})
        st.session_state.ingest_warnings = warnings
        st.session_state.chat_history = []
        st.toast(f"Indexed {len(chunks)} chunks on {backend.upper()}", icon="✅")
    except UnsupportedFileError as exc:
        st.session_state.last_error = f"Ingestion failed: {exc}"
    except Exception as exc:
        st.session_state.last_error = f"Unexpected indexing error: {exc}"
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if rebuild_btn or st.session_state.rag_app is None:
    with st.spinner("Loading documents, splitting chunks, and building vector index..."):
        build_index()

# Header
st.markdown(
    f"""
    <div class="hero-card">
        <div style="margin-bottom: 8px;">
            <span class="pill">LangChain</span>
            <span class="pill">LangGraph</span>
            <span class="pill">{PROVIDER.upper()} · {active_model}</span>
        </div>
        <div class="hero-title">PDF Analyser</div>
        <p class="hero-sub">
            Production-ready multi-step RAG studio with query rewriting, relevance grading,
            source citations, conversation memory, and out-of-scope guardrails.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents", st.session_state.doc_count)
m2.metric("Indexed Chunks", st.session_state.chunk_count)
m3.metric("Vector Backend", backend.upper())
m4.metric("Conversation Turns", len(st.session_state.chat_history))

if st.session_state.last_error:
    st.error(st.session_state.last_error)

for warning in st.session_state.ingest_warnings:
    st.warning(warning)

# Tabs: Workspace vs Inspector
chat_tab, inspector_tab = st.tabs(["◈ Chat Workspace", "◫ Graph Inspector"])

with chat_tab:
    st.caption("Quick demo prompts:")
    q1, q2, q3 = st.columns(3)
    if q1.button("Minimum attendance?", use_container_width=True):
        st.session_state.pending_prompt = "What is the minimum attendance required?"
    if q2.button("Follow-up: below limit", use_container_width=True):
        st.session_state.pending_prompt = "What happens if I am below that?"
    if q3.button("Guardrail: weather test", use_container_width=True):
        st.session_state.pending_prompt = "What is the weather in Chennai today?"

    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn.get("rewritten_query"):
                st.markdown(
                    f'<div class="rewrite-box"><strong>Rewritten Query:</strong> {turn["rewritten_query"]}</div>',
                    unsafe_allow_html=True,
                )
            if turn.get("sources"):
                chips = "".join(f'<span class="source-chip">{s}</span>' for s in turn["sources"])
                st.markdown(chips, unsafe_allow_html=True)

    typed_prompt = st.chat_input("Ask a question grounded in your PDF/TXT files...")
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        if st.session_state.rag_app is None:
            st.error("Vector index is not ready. Click **Rebuild Index** in the sidebar.")
        else:
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Rewriting query → Retrieving → Grading → Generating..."):
                        result = ask_rag(st.session_state.rag_app, prompt, thread_id=thread_id)
                    st.markdown(result["answer"])
                    if result.get("rewritten_query"):
                        st.markdown(
                            f'<div class="rewrite-box"><strong>Rewritten Query:</strong> {result["rewritten_query"]}</div>',
                            unsafe_allow_html=True,
                        )
                    if result.get("sources"):
                        chips = "".join(f'<span class="source-chip">{s}</span>' for s in result["sources"])
                        st.markdown(chips, unsafe_allow_html=True)
                    st.session_state.chat_history.append({"question": prompt, **result})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

with inspector_tab:
    st.markdown("#### Execution Flow")
    st.code(
        "START -> rewrite_query -> retrieve -> grade_documents "
        "--(relevant)--> generate -> END\n"
        "                                 |--(retry rewrite)--> rewrite_query\n"
        "                                 |--(irrelevant)----> reject_irrelevant -> END",
        language="text",
    )
    st.markdown(f"**Thread ID:** `{thread_id}`")
    if st.button("Clear Chat", key="inspector_clear_chat"):
        st.session_state.chat_history = []
        st.session_state.last_error = None
        st.rerun()