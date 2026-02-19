"""Citation extraction and formatting utilities"""

from typing import List, Dict
from langchain_core.documents import Document


def extract_citations_from_documents(
    documents: List[Document],
    query: str
) -> List[Dict]:
    """
    Extract citation information from retrieved documents.
    
    Each citation includes:
    - source: filename or document source
    - locator: page number, section, or chunk identifier
    - snippet: relevant text snippet from the document
    
    Args:
        documents: List of retrieved Document objects
        query: Original query (for snippet relevance)
        
    Returns:
        List of citation dictionaries
    """
    citations = []
    
    for i, doc in enumerate(documents):
        # Extract source
        source = doc.metadata.get("filename") or doc.metadata.get("source", "Unknown")
        
        # Extract locator (page, chunk_id, etc.)
        locator_parts = []
        if "page" in doc.metadata:
            locator_parts.append(f"page {doc.metadata['page']}")
        if "chunk_id" in doc.metadata:
            locator_parts.append(f"chunk {doc.metadata['chunk_id']}")
        
        locator = ", ".join(locator_parts) if locator_parts else "document"
        
        # Extract snippet (first 200 chars of document content)
        snippet = doc.page_content[:200].strip()
        if len(doc.page_content) > 200:
            snippet += "..."
        
        citation = {
            "source": str(source),
            "locator": locator,
            "snippet": snippet
        }
        
        citations.append(citation)
    
    return citations


def format_citations_for_display(citations: List[Dict]) -> str:
    """
    Format citations as a readable string for display.
    
    Args:
        citations: List of citation dictionaries
        
    Returns:
        Formatted citation string
    """
    if not citations:
        return ""
    
    formatted = "\n\n**Citations:**\n"
    for i, citation in enumerate(citations, start=1):
        formatted += f"{i}. {citation['source']} ({citation['locator']})\n"
        formatted += f"   \"{citation['snippet']}\"\n"
    
    return formatted
