import os
import sys

# Allow imports from project root (config.py, rag/)
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from dotenv import load_dotenv

from rag.document_processor import DocumentProcessor
from rag.vector_store import VectorStoreManager
from rag.rag_chain import RAGChain
from config import DEFAULT_LLM_MODEL, DEFAULT_TOP_K

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Academic Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Header */
    .app-title { font-size: 2rem; font-weight: 700; color: #1a3a6b; margin-bottom: 0; }
    .app-subtitle { color: #666; font-size: 0.95rem; margin-top: 0.2rem; margin-bottom: 1.2rem; }

    /* Source citation card */
    .source-card {
        background: #f0f4ff;
        border-left: 4px solid #1a3a6b;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        line-height: 1.4;
    }
    .source-card strong { color: #1a3a6b; }
    .source-card .snippet { color: #555; margin-top: 4px; }

    /* Doc badge */
    .doc-badge {
        display: inline-block;
        background: #e8f0fe;
        color: #1a3a6b;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        margin: 2px 2px;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
def _init():
    if "processor" not in st.session_state:
        st.session_state.processor = DocumentProcessor()
    if "vs" not in st.session_state:
        st.session_state.vs = VectorStoreManager()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "docs" not in st.session_state:
        st.session_state.docs = []  # list of filenames


def _get_chain() -> RAGChain | None:
    key = st.session_state.get("api_key") or os.getenv("DEEPSEEK_API_KEY", "")
    if not key:
        return None
    return RAGChain(
        vector_store=st.session_state.vs,
        model=st.session_state.get("llm_model", DEFAULT_LLM_MODEL),
        temperature=st.session_state.get("temperature", 0.1),
        api_key=key,
        base_url="https://api.deepseek.com",
    )


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 📚 Academic Assistant")
        st.divider()

        # ── API Key & Model settings ──
        st.markdown("### ⚙️ Settings")
        api_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            value=os.getenv("DEEPSEEK_API_KEY", ""),
            placeholder="sk-...",
            help="Set DEEPSEEK_API_KEY env var or enter here",
        )
        if api_key:
            st.session_state.api_key = api_key

        st.session_state.llm_model = st.selectbox(
            "Model", ["deepseek-chat", "deepseek-reasoner"], index=0,
            help="deepseek-chat = DeepSeek-V3，deepseek-reasoner = DeepSeek-R1（慢但更强）",
        )
        st.session_state.temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
        st.session_state.top_k = st.slider("Context chunks (k)", 3, 12, DEFAULT_TOP_K)

        st.divider()

        # ── Document upload ──
        st.markdown("### 📄 Upload Papers")
        uploaded = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded:
            new = [f for f in uploaded if f.name not in st.session_state.docs]
            if new:
                prog = st.progress(0, text="Processing…")
                for i, f in enumerate(new):
                    prog.progress((i + 1) / len(new), text=f"Processing {f.name}…")
                    try:
                        chunks = st.session_state.processor.load_from_bytes(f.read(), f.name)
                        st.session_state.vs.add_documents(chunks, f.name)
                        st.session_state.docs.append(f.name)
                        st.toast(f"✓ {f.name} — {len(chunks)} chunks", icon="📄")
                    except Exception as e:
                        st.error(f"Failed: {f.name}\n{e}")
                prog.empty()

        # ── Loaded papers ──
        if st.session_state.docs:
            st.markdown("**Loaded papers:**")
            for name in st.session_state.docs:
                short = name if len(name) <= 32 else name[:29] + "…"
                st.markdown(f"<span class='doc-badge'>📄 {short}</span>", unsafe_allow_html=True)

            st.markdown("")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑 Clear docs", use_container_width=True):
                    st.session_state.vs.clear()
                    st.session_state.docs.clear()
                    st.session_state.history.clear()
                    st.rerun()
            with col2:
                if st.button("💬 Clear chat", use_container_width=True):
                    st.session_state.history.clear()
                    st.rerun()

            # ── Summarize button ──
            st.divider()
            st.markdown("### 📝 Summarize Paper")
            selected = st.selectbox("Choose paper", st.session_state.docs, label_visibility="collapsed")
            if st.button("Generate Summary", use_container_width=True, type="primary"):
                chain = _get_chain()
                if chain:
                    st.session_state.history.append(
                        {"role": "user", "content": f"Please summarize: **{selected}**"}
                    )
                    st.session_state["pending_summary"] = selected
                    st.rerun()
                else:
                    st.error("请在侧边栏输入 DeepSeek API Key。")

        st.divider()
        st.caption(
            "**Stack:** LangChain · FAISS · sentence-transformers · DeepSeek\n\n"
            "Embeddings 本地运行；只有你的问题会发送到 DeepSeek API。"
        )


# ── Chat area ──────────────────────────────────────────────────────────────────
def render_chat():
    st.markdown('<p class="app-title">AI Academic Assistant</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">Upload research papers → ask questions → get cited answers</p>',
        unsafe_allow_html=True,
    )

    # Empty state
    if not st.session_state.docs:
        st.info("👈 Upload one or more PDF papers from the sidebar to get started.")
        with st.expander("Example questions you can ask"):
            for q in [
                "What is the main contribution of this paper?",
                "Explain the proposed methodology.",
                "What datasets were used for evaluation?",
                "What are the key results and metrics?",
                "What limitations do the authors acknowledge?",
                "How does this work differ from prior approaches?",
                "Summarize the related work section.",
            ]:
                st.markdown(f"- {q}")
        return

    # Render conversation history
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("sources"):
                _render_sources(turn["sources"])

    # Handle pending paper summary (triggered from sidebar)
    if "pending_summary" in st.session_state:
        paper = st.session_state.pop("pending_summary")
        chain = _get_chain()
        if chain:
            with st.chat_message("assistant"):
                placeholder = st.empty()
                text = ""
                for chunk in chain.summarize_paper(paper):
                    text += chunk.content
                    placeholder.markdown(text + "▌")
                placeholder.markdown(text)
            st.session_state.history.append({"role": "assistant", "content": text, "sources": []})

    # Chat input
    question = st.chat_input("Ask a question about your papers…")
    if not question:
        return

    chain = _get_chain()
    if not chain:
        st.error("请在侧边栏输入 DeepSeek API Key。")
        return

    # Show user message immediately
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.history.append({"role": "user", "content": question})

    # Stream assistant response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        sources = []

        try:
            stream, sources = chain.stream_query(
                question,
                history=st.session_state.history[:-1],
                k=st.session_state.get("top_k", DEFAULT_TOP_K),
            )
            for chunk in stream:
                full_text += chunk.content
                placeholder.markdown(full_text + "▌")
            placeholder.markdown(full_text)

            if sources:
                _render_sources(sources)

        except Exception as e:
            full_text = f"**Error:** {e}"
            placeholder.error(full_text)

    st.session_state.history.append(
        {"role": "assistant", "content": full_text, "sources": sources}
    )


def _render_sources(sources: list[dict]):
    with st.expander(f"📎 {len(sources)} source(s) retrieved", expanded=False):
        for s in sources:
            st.markdown(
                f"<div class='source-card'>"
                f"<strong>📄 {s['source']}</strong> &nbsp;·&nbsp; Page {s['page']} "
                f"&nbsp;·&nbsp; Relevance: {s['relevance']}"
                f"<div class='snippet'>{s['snippet']}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    _init()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
