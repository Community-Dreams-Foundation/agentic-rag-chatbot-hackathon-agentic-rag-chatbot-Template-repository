"""LangGraph state schema for agent orchestration"""

from typing import TypedDict, List, Dict, Optional, Literal
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document


class AgentState(TypedDict):
    """
    State managed by LangGraph throughout the agent workflow.
    
    This state is passed between nodes and contains all information
    needed for RAG, memory, and response generation.
    """
    # Conversation
    messages: List[BaseMessage]  # Conversation history
    query: str  # Current user question
    
    # Retrieval
    documents: List[Document]  # Retrieved documents from vector store
    retrieval_needed: bool  # Flag: should we retrieve?
    retrieval_filters: Optional[Dict]  # Metadata filters for retrieval (e.g., {"source": "file.pdf"})
    
    # RAG
    answer: str  # Generated answer
    citations: List[Dict]  # Citation metadata: [{"source": "...", "locator": "...", "snippet": "..."}]
    
    # Memory
    user_context: Dict  # User-specific context for memory extraction
    memory_candidates: List[Dict]  # Facts extracted: [{should_write, target, summary, confidence}]
    user_memory_candidates: List[Dict]  # Candidates for USER_MEMORY.md
    company_memory_candidates: List[Dict]  # Candidates for COMPANY_MEMORY.md
    memory_target: Optional[Literal["USER", "COMPANY", "BOTH", None]]  # Where to write memory
    
    # Metadata
    session_id: Optional[str]  # Session identifier
    error: Optional[str]  # Error message if something fails
