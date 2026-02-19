"""LangGraph workflow construction"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import Literal

from src.graph.state import AgentState
from src.graph.nodes import (
    retrieve_node,
    rag_node,
    memory_decision_node,
    memory_write_node,
    should_continue_to_memory
)


def create_workflow() -> StateGraph:
    """
    Create the LangGraph workflow for RAG chatbot.
    
    Flow:
    1. retrieve -> Get documents from vector store
    2. rag -> Generate answer using retrieved context
    3. memory_decision -> Decide if memory should be written
    4. memory_write (conditional) -> Write to USER/COMPANY_MEMORY.md
    
    Returns:
        Compiled StateGraph workflow
    """
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("memory_decision", memory_decision_node)
    workflow.add_node("memory_write", memory_write_node)
    
    # Set entry point
    workflow.set_entry_point("retrieve")
    
    # Add edges
    workflow.add_edge("retrieve", "rag")
    workflow.add_edge("rag", "memory_decision")
    
    # Conditional edge: write memory or end
    workflow.add_conditional_edges(
        "memory_decision",
        should_continue_to_memory,
        {
            "write": "memory_write",
            "end": END
        }
    )
    
    # Memory write always ends
    workflow.add_edge("memory_write", END)
    
    # Compile graph
    app = workflow.compile()
    
    return app


# Global workflow instance (lazy loaded)
_workflow = None


def get_workflow() -> StateGraph:
    """Get or create global workflow instance"""
    global _workflow
    if _workflow is None:
        _workflow = create_workflow()
    return _workflow
