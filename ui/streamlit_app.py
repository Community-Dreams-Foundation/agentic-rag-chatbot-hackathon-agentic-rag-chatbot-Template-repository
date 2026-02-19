from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import streamlit as st

# Ensure `app/` package is importable even when streamlit is launched from ui/.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.memory import decide_memory_write, read_memory_entries, write_company_memory, write_user_memory
from app.rag import ask, get_index_stats, ingest_path, list_index_sources, reset_index


UPLOAD_DIR = Path("artifacts/uploads")


def _save_uploaded_file(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    out_path = UPLOAD_DIR / uploaded_file.name
    out_path.write_bytes(uploaded_file.getbuffer())
    return out_path


def _render_header() -> None:
    st.markdown(
        """
        <style>
        .stApp {
          background:
            radial-gradient(1100px 520px at 10% 0%, rgba(15, 118, 110, 0.08), transparent 60%),
            radial-gradient(900px 500px at 90% 10%, rgba(34, 197, 94, 0.07), transparent 55%),
            linear-gradient(180deg, #f7fbf8 0%, #eef6f1 100%);
          color: #1f2937;
        }
        h1, h2, h3 {
          font-family: "Trebuchet MS", "Segoe UI", sans-serif;
          letter-spacing: 0.2px;
          color: #1f2937;
        }
        p, span, label, div, li, small {
          color: #1f2937 !important;
        }
        [data-testid="stMarkdownContainer"] p {
          color: #1f2937 !important;
        }
        [data-testid="stCodeBlock"] {
          border-radius: 10px;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
          background: #ffffff !important;
          color: #1f2937 !important;
          border: 1px solid #d1d5db !important;
        }
        [data-testid="stNumberInput"] input {
          color: #1f2937 !important;
          background: #ffffff !important;
        }
        [data-testid="stSidebar"] {
          background: #eaf4ee;
        }
        .stButton > button {
          background: #0f766e !important;
          color: #ffffff !important;
          border: 1px solid #0f766e !important;
        }
        .stButton > button:hover {
          background: #115e59 !important;
          color: #ffffff !important;
        }
        .stDownloadButton > button {
          background: #ffffff !important;
          color: #0f766e !important;
          border: 1px solid #99d0c9 !important;
        }
        [data-baseweb="tab-list"] button {
          background: #f3f7f4 !important;
          color: #374151 !important;
        }
        [data-baseweb="tab-list"] button[aria-selected="true"] {
          background: #d9efe5 !important;
          color: #0f766e !important;
        }
        [data-testid="stDataFrame"], table {
          color: #1f2937 !important;
        }
        .mode-chip {
          display: inline-block;
          padding: 0.2rem 0.6rem;
          border-radius: 999px;
          background: #d9efe5;
          color: #0f766e;
          font-size: 0.8rem;
          margin-bottom: 0.4rem;
          border: 1px solid #99d0c9;
        }
        .card {
          border: 1px solid #d1d5db;
          border-radius: 12px;
          padding: 0.8rem 1rem;
          background: #ffffffd9;
          color: #1f2937 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Agentic RAG Chatbot UI")
    st.caption("Thin frontend over existing backend pipeline (RAG + memory + index ops)")


def _answer_stream(answer: str):
    try:
        delay = float(st.session_state.get("stream_delay", 0.02))
    except Exception:
        delay = 0.02
    for token in answer.split():
        yield token + " "
        if delay > 0:
            time.sleep(delay)


def _render_ingest_panel() -> None:
    st.subheader("Ingestion")
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload files (.txt/.pdf) and ingest",
            type=["txt", "pdf"],
            accept_multiple_files=True,
        )
    with col2:
        folder_path = st.text_input("Or ingest local path", value="sample_docs")

    if st.button("Run Ingestion", use_container_width=True):
        ingested_total = 0
        try:
            if uploaded:
                for file in uploaded:
                    saved = _save_uploaded_file(file)
                    ingested_total += ingest_path(saved)
            if folder_path.strip():
                path = Path(folder_path.strip())
                if path.exists():
                    ingested_total += ingest_path(path)
            st.success(f"Ingestion complete. Chunks added: {ingested_total}")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")


def _render_ask_panel() -> None:
    st.subheader("Ask")
    question = st.text_area("Question", placeholder="Ask something grounded in uploaded docs")
    top_k = st.slider("Top-k", min_value=1, max_value=10, value=3)
    st.session_state["stream_delay"] = st.slider(
        "Streaming delay (seconds/token)",
        min_value=0.0,
        max_value=0.08,
        value=0.02,
        step=0.01,
        key="ask_stream_delay",
    )

    if st.button("Get Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Enter a question first.")
            return
        try:
            result = ask(question=question, top_k=top_k)
            st.markdown(f"<span class='mode-chip'>mode: {result.answer_mode}</span>", unsafe_allow_html=True)
            st.write_stream(_answer_stream(result.answer))
            st.markdown("**Citations**")
            if not result.citations:
                st.write("None")
            for idx, c in enumerate(result.citations, start=1):
                st.code(
                    f"[C{idx}]\nsource={c.source}\nlocator={c.locator}\nsnippet={c.snippet}",
                    language="text",
                )
        except Exception as exc:
            st.error(f"Query failed: {exc}")


def _render_chat_panel() -> None:
    st.subheader("Chat")
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = uuid4().hex[:8]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.caption(f"Session: {st.session_state.chat_session_id}")
    top_k = st.slider("Chat top-k", min_value=1, max_value=10, value=3, key="chat_top_k")
    st.session_state["stream_delay"] = st.slider(
        "Chat streaming delay (seconds/token)",
        min_value=0.0,
        max_value=0.08,
        value=0.02,
        step=0.01,
        key="chat_stream_delay",
    )
    chat_question = st.text_input("Message", placeholder="Type your message")
    send = st.button("Send", use_container_width=True)

    if send and chat_question.strip():
        try:
            result = ask(question=chat_question, top_k=top_k)
            st.markdown(f"<span class='mode-chip'>mode: {result.answer_mode}</span>", unsafe_allow_html=True)
            st.write_stream(_answer_stream(result.answer))
            st.session_state.chat_history.append(
                {
                    "time": datetime.utcnow().isoformat(),
                    "question": chat_question,
                    "answer": result.answer,
                    "mode": result.answer_mode,
                    "citations": [c.__dict__ for c in result.citations],
                }
            )
        except Exception as exc:
            st.error(f"Chat failed: {exc}")

    for turn in reversed(st.session_state.chat_history):
        st.markdown(f"**You:** {turn['question']}")
        st.markdown(f"<span class='mode-chip'>mode: {turn['mode']}</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='card'>{turn['answer']}</div>", unsafe_allow_html=True)
        if turn["citations"]:
            with st.expander("Citations"):
                for idx, c in enumerate(turn["citations"], start=1):
                    st.code(
                        f"[C{idx}]\nsource={c['source']}\nlocator={c['locator']}\nsnippet={c['snippet']}",
                        language="text",
                    )


def _render_memory_panel() -> None:
    st.subheader("Memory")
    target = st.selectbox("Target", options=["USER", "COMPANY"])
    summary = st.text_area("Candidate memory summary")
    c1, c2 = st.columns(2)

    with c1:
        if st.button("Dry Run Decision", use_container_width=True):
            decision = decide_memory_write(summary=summary, target=target)
            st.json(
                {
                    "should_write": decision.should_write,
                    "target": decision.target,
                    "summary": decision.summary,
                    "confidence": decision.confidence,
                    "reason": decision.reason,
                }
            )

    with c2:
        if st.button("Write Memory", use_container_width=True):
            if target == "USER":
                ok = write_user_memory(summary, Path("USER_MEMORY.md"))
            else:
                ok = write_company_memory(summary, Path("COMPANY_MEMORY.md"))
            st.success("Memory written.") if ok else st.warning("Memory not written (filtered or duplicate).")

    st.markdown("**Current USER memory**")
    st.code("\n".join(read_memory_entries(Path("USER_MEMORY.md"))) or "No entries", language="text")
    st.markdown("**Current COMPANY memory**")
    st.code("\n".join(read_memory_entries(Path("COMPANY_MEMORY.md"))) or "No entries", language="text")


def _render_index_panel() -> None:
    st.subheader("Index Ops")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Refresh Stats", use_container_width=True):
            st.session_state.index_stats = get_index_stats()
    with c2:
        if st.button("Reset Index", use_container_width=True):
            reset_index()
            st.warning("Index reset complete.")

    stats = st.session_state.get("index_stats", get_index_stats())
    st.json(stats)

    limit = st.slider("Source list scan limit", min_value=10, max_value=1000, value=200, step=10)
    if st.button("List Sources", use_container_width=True):
        st.session_state.source_rows = list_index_sources(limit=limit)
    rows = st.session_state.get("source_rows", [])
    if rows:
        st.markdown("**Indexed Sources**")
        st.table(rows)


def main() -> None:
    st.set_page_config(page_title="Agentic RAG Chatbot", page_icon=":books:", layout="wide")
    _render_header()
    tab_ingest, tab_ask, tab_chat, tab_memory, tab_index = st.tabs(
        ["Ingest", "Ask", "Chat", "Memory", "Index"]
    )

    with tab_ingest:
        _render_ingest_panel()
    with tab_ask:
        _render_ask_panel()
    with tab_chat:
        _render_chat_panel()
    with tab_memory:
        _render_memory_panel()
    with tab_index:
        _render_index_panel()

    with st.expander("Session Snapshot"):
        st.code(json.dumps(st.session_state.to_dict(), indent=2, default=str), language="json")


if __name__ == "__main__":
    main()
