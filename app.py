"""
Streamlit UI for Agentic RAG Chatbot

Run with: streamlit run app.py
"""

import streamlit as st
import os
from pathlib import Path
from typing import List, Dict, Optional
import json

# Import backend components
from src.graph.graph import get_workflow
from src.graph.state import AgentState
# Note: get_llm is not needed for the UI
from src.ingestion.parsers import parse_file
from src.ingestion.smart_chunking import smart_chunk_documents
from src.indexing.vectorstore import get_vectorstore, add_documents_to_vectorstore, get_all_documents
from src.memory.writer import read_memory
from src.knowledge_graph.graph_storage import get_knowledge_graph
from src.knowledge_graph.entity_extraction import extract_entities_from_documents, extract_relationships_llm
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document


# Page configuration
st.set_page_config(
    page_title="Agentic RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        margin-left: 20%;
    }
    .assistant-message {
        background-color: #f5f5f5;
        margin-right: 20%;
    }
    .citation {
        font-size: 0.85rem;
        color: #666;
        margin-top: 0.5rem;
        padding: 0.5rem;
        background-color: #f9f9f9;
        border-left: 3px solid #1f77b4;
    }
    .memory-entry {
        font-size: 0.9rem;
        padding: 0.5rem;
        margin: 0.5rem 0;
        background-color: #fff3cd;
        border-left: 3px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "workflow" not in st.session_state:
    st.session_state.workflow = get_workflow()


def process_url_upload(url: str) -> bool:
    """Process URL and add to vector store."""
    try:
        # Parse URL
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text(f"🌐 Fetching URL: {url}...")
        progress_bar.progress(10)
        
        documents = parse_file(url)  # parse_file handles URLs
        
        if not documents:
            st.error(f"❌ Failed to parse URL: {url}")
            return False
        
        # Show parsing success info
        total_text_length = sum(len(doc.page_content) for doc in documents)
        st.info(f"✅ Fetched and parsed {len(documents)} document section(s) with {total_text_length:,} characters")
        
        # Smart chunking
        status_text.text("✂️ Chunking documents (section-aware + semantic)...")
        progress_bar.progress(30)
        chunks = smart_chunk_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=200,
            use_semantic=True,
            use_sections=True
        )
        
        # Build knowledge graph
        status_text.text("🔗 Building knowledge graph...")
        progress_bar.progress(60)
        try:
            knowledge_graph = get_knowledge_graph()
            entity_to_docs = extract_entities_from_documents(chunks)
            
            for entity_name, doc_ids in entity_to_docs.items():
                for doc_id in doc_ids:
                    knowledge_graph.add_entity(entity_name, doc_id)
            
            # Extract relationships (sample chunks to avoid too many LLM calls)
            for chunk in chunks[:min(20, len(chunks))]:
                chunk_id = f"{chunk.metadata.get('source', '')}_{chunk.metadata.get('chunk_id', '')}"
                chunk_entities = [e for e, doc_ids in entity_to_docs.items() if chunk_id in doc_ids]
                
                if len(chunk_entities) >= 2:
                    relationships = extract_relationships_llm(chunk.page_content, chunk_entities[:5])
                    for rel in relationships:
                        source = rel.get("source", "").strip()
                        target = rel.get("target", "").strip()
                        relation = rel.get("relation", "").strip()
                        if source and target and relation:
                            knowledge_graph.add_relationship(source, target, relation, chunk_id)
            
            knowledge_graph.save()
        except Exception as e:
            st.warning(f"⚠️ Knowledge graph error (continuing): {e}")
        
        # Index in vector store
        status_text.text("🔍 Indexing in vector store...")
        progress_bar.progress(80)
        vectorstore = get_vectorstore()
        ids = add_documents_to_vectorstore(vectorstore, chunks)
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        return True
    except Exception as e:
        st.error(f"❌ Error processing URL: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return False


def process_file_upload(uploaded_file) -> bool:
    """Process uploaded file and add to vector store."""
    try:
        # Save uploaded file temporarily
        temp_dir = Path("temp_uploads")
        temp_dir.mkdir(exist_ok=True)
        
        file_path = temp_dir / uploaded_file.name
        file_extension = Path(uploaded_file.name).suffix.lower()
        
        # For HTML files, ensure proper encoding
        if file_extension in ['.html', '.htm']:
            # HTML files should be saved as text with UTF-8 encoding
            try:
                # Try UTF-8 first
                content = uploaded_file.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                # Fallback to latin-1 if UTF-8 fails
                try:
                    content = uploaded_file.getvalue().decode("latin-1")
                except UnicodeDecodeError:
                    # Last resort: try with error handling
                    content = uploaded_file.getvalue().decode("utf-8", errors="replace")
            
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
        else:
            # For other files (PDF, DOCX, etc.), save as binary
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        
        # Parse file
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Show file type being processed
        file_type_display = {
            '.pdf': 'PDF',
            '.html': 'HTML',
            '.htm': 'HTML',
            '.txt': 'Text',
            '.docx': 'Word Document'
        }.get(file_extension, 'Document')
        
        status_text.text(f"📄 Parsing {file_type_display} file: {uploaded_file.name}...")
        progress_bar.progress(10)
        documents = parse_file(str(file_path))
        
        if not documents:
            st.error(f"❌ Failed to parse {uploaded_file.name}. Please check if the file is valid.")
            file_path.unlink()
            return False
        
        # Show parsing success info
        total_text_length = sum(len(doc.page_content) for doc in documents)
        st.info(f"✅ Parsed {len(documents)} document section(s) with {total_text_length:,} characters")
        
        # Smart chunking
        status_text.text("✂️ Chunking documents (section-aware + semantic)...")
        progress_bar.progress(30)
        chunks = smart_chunk_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=200,
            use_semantic=True,
            use_sections=True
        )
        
        # Build knowledge graph
        status_text.text("🔗 Building knowledge graph...")
        progress_bar.progress(60)
        try:
            knowledge_graph = get_knowledge_graph()
            entity_to_docs = extract_entities_from_documents(chunks)
            
            for entity_name, doc_ids in entity_to_docs.items():
                for doc_id in doc_ids:
                    knowledge_graph.add_entity(entity_name, doc_id)
            
            # Extract relationships (sample chunks to avoid too many LLM calls)
            for chunk in chunks[:min(20, len(chunks))]:
                chunk_id = f"{chunk.metadata.get('source', '')}_{chunk.metadata.get('chunk_id', '')}"
                chunk_entities = [e for e, doc_ids in entity_to_docs.items() if chunk_id in doc_ids]
                
                if len(chunk_entities) >= 2:
                    relationships = extract_relationships_llm(chunk.page_content, chunk_entities[:5])
                    for rel in relationships:
                        source = rel.get("source", "").strip()
                        target = rel.get("target", "").strip()
                        relation = rel.get("relation", "").strip()
                        if source and target and relation:
                            knowledge_graph.add_relationship(source, target, relation, chunk_id)
            
            knowledge_graph.save()
        except Exception as e:
            st.warning(f"⚠️ Knowledge graph error (continuing): {e}")
        
        # Index in vector store
        status_text.text("🔍 Indexing in vector store...")
        progress_bar.progress(80)
        vectorstore = get_vectorstore()
        ids = add_documents_to_vectorstore(vectorstore, chunks)
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        # Clean up temp file
        file_path.unlink()
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        return True
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return False


def get_answer(query: str, filters: Optional[Dict] = None) -> Dict:
    """Get answer from RAG pipeline."""
    try:
        workflow = st.session_state.workflow
        
        # Get existing messages from session state (for conversation history)
        existing_messages_dict = st.session_state.get("messages", [])
        
        # Convert dict messages to LangChain message objects for workflow
        from langchain_core.messages import HumanMessage, AIMessage
        existing_messages = []
        for msg in existing_messages_dict:
            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    existing_messages.append(HumanMessage(content=msg.get("content", "")))
                elif msg.get("role") == "assistant":
                    existing_messages.append(AIMessage(content=msg.get("content", "")))
            else:
                # Already a LangChain message object
                existing_messages.append(msg)
        
        # Initialize state with conversation history
        initial_state: AgentState = {
            "messages": existing_messages + [HumanMessage(content=query)],  # Include history + new query
            "query": query,
            "documents": [],
            "retrieval_needed": True,
            "retrieval_filters": filters,
            "answer": "",
            "citations": [],
            "user_context": {},
            "memory_candidates": [],
            "user_memory_candidates": [],
            "company_memory_candidates": [],
            "memory_target": None,
            "session_id": st.session_state.session_id,
            "error": None
        }
        
        # Run workflow
        result = workflow.invoke(initial_state)
        
        # Note: Messages are stored as dicts in session state for display compatibility
        # The workflow uses LangChain message objects internally
        
        # Extract answer from result
        answer = result.get("answer", "")
        if not answer and not result.get("error"):
            # Fallback if answer is empty but no error
            answer = "I couldn't generate an answer. Please make sure you have uploaded and indexed documents."
        
        return {
            "answer": answer,
            "citations": result.get("citations", []),
            "error": result.get("error")
        }
    except Exception as e:
        return {
            "answer": "",
            "citations": [],
            "error": str(e)
        }


def main():
    """Main Streamlit app."""
    
    # Header
    st.markdown('<div class="main-header">🤖 Agentic RAG Chatbot</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📁 File Management")
        
        # URL input
        st.subheader("🌐 Or Enter URL")
        url_input = st.text_input(
            "Enter URL to parse",
            placeholder="https://docs.python.org/3/library/dataclasses.html",
            help="Enter a URL to fetch and parse HTML content"
        )
        
        if url_input:
            if st.button("📥 Fetch & Index URL", use_container_width=True, type="primary"):
                if process_url_upload(url_input):
                    st.success(f"✅ {url_input} fetched and indexed!")
                    st.rerun()
        
        st.divider()
        
        # File upload
        st.subheader("📤 Or Upload File")
        uploaded_file = st.file_uploader(
            "Upload Document",
            type=["pdf", "txt", "html", "htm", "docx"],
            help="Upload PDF, TXT, HTML, or DOCX files. HTML files will be parsed to extract text content."
        )
        
        if uploaded_file is not None:
            file_info = st.info(f"📄 Selected: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📤 Upload & Index", use_container_width=True, type="primary"):
                    if process_file_upload(uploaded_file):
                        st.success(f"✅ {uploaded_file.name} uploaded and indexed!")
                        if uploaded_file.name not in st.session_state.uploaded_files:
                            st.session_state.uploaded_files.append(uploaded_file.name)
                        st.rerun()
            with col2:
                if st.button("❌ Cancel", use_container_width=True):
                    st.rerun()
        
        # No filters - removed Settings, Memory, and Indexed Files sections
        retrieval_filters = None
    
    # Main chat interface
    # Display chat history
    for message in st.session_state.messages:
        # Handle both dict format (from previous sessions) and LangChain message objects
        if isinstance(message, dict):
            role = message.get("role", "user")
            content = message.get("content", "")
            citations = message.get("citations", [])
        else:
            # LangChain message object (HumanMessage or AIMessage)
            from langchain_core.messages import HumanMessage, AIMessage
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                role = "assistant"  # Default
            
            content = message.content if hasattr(message, 'content') else str(message)
            citations = getattr(message, 'citations', []) if hasattr(message, 'citations') else []
        
        # Use neutral emoji avatars
        avatar = "👤" if role == "user" else "💬"
        with st.chat_message(role, avatar=avatar):
            st.markdown(content)
            
            # Show citations if available
            if citations:
                with st.expander(f"📎 {len(citations)} Citation(s)"):
                    for i, citation in enumerate(citations, 1):
                        st.markdown(f"""
                        **Citation {i}:**
                        - **Source:** `{citation.get('source', 'N/A')}`
                        - **Locator:** {citation.get('locator', 'N/A')}
                        - **Snippet:** 
                        > {citation.get('snippet', 'N/A')[:300]}...
                        """)
                        if i < len(citations):
                            st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user", avatar="👤").markdown(prompt)
        
        # Get answer
        with st.chat_message("assistant", avatar="💬"):
            with st.spinner("Thinking..."):
                result = get_answer(prompt, filters=retrieval_filters)
            
            if result.get("error"):
                st.error(f"❌ Error: {result['error']}")
                answer = f"I encountered an error: {result['error']}"
                st.markdown(answer)
            else:
                answer = result.get("answer", "")
                citations = result.get("citations", [])
                
                if answer:
                    st.markdown(answer)
                else:
                    st.warning("⚠️ No answer generated. Please check if documents are uploaded and indexed.")
                    answer = "I couldn't generate an answer. Please make sure you have uploaded and indexed documents."
                    st.markdown(answer)
                
                # Show citations
                if citations:
                    with st.expander(f"📎 {len(citations)} Citation(s)"):
                        for i, citation in enumerate(citations, 1):
                            st.markdown(f"""
                            **Citation {i}:**
                            - **Source:** `{citation.get('source', 'N/A')}`
                            - **Locator:** {citation.get('locator', 'N/A')}
                            - **Snippet:** 
                            > {citation.get('snippet', 'N/A')[:300]}...
                            """)
                            if i < len(citations):
                                st.divider()
        
        # Add assistant message to history
        # Store as dict for compatibility with display logic
        answer_content = answer if answer else (result.get("answer", "I couldn't generate an answer.") if not result.get("error") else f"I encountered an error: {result.get('error', 'Unknown error')}")
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_content,
            "citations": result.get("citations", [])
        })
        
        st.rerun()


if __name__ == "__main__":
    main()
