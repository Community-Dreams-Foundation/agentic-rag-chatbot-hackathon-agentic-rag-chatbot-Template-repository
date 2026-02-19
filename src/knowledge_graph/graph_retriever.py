"""Graph-based retrieval for RAG"""

from typing import List, Set
from langchain_core.documents import Document

from src.knowledge_graph.graph_storage import get_knowledge_graph
from src.knowledge_graph.entity_extraction import extract_entities_llm


def graph_retrieve(
    query: str,
    all_documents: List[Document],
    vector_retriever,
    k: int = 4
) -> List[Document]:
    """
    Retrieve documents using knowledge graph + vector search.
    
    Strategy:
    1. Extract entities from query
    2. Find related entities in knowledge graph
    3. Get documents containing these entities
    4. Also do vector search
    5. Combine and deduplicate results
    
    Args:
        query: Query string
        all_documents: All documents in collection
        vector_retriever: Vector-based retriever
        k: Number of documents to return
        
    Returns:
        List of retrieved Document objects
    """
    knowledge_graph = get_knowledge_graph()
    
    # 1. Extract entities from query
    query_entities = extract_entities_llm(query)
    entity_names = [e.get("entity", "") for e in query_entities if e.get("entity")]
    
    # 2. Find related entities in graph
    related_entities = set()
    for entity_name in entity_names:
        related = knowledge_graph.get_related_entities(entity_name, max_depth=2)
        related_entities.update(related)
        related_entities.add(entity_name)  # Include query entities themselves
    
    # 3. Get documents containing these entities
    graph_doc_ids = knowledge_graph.get_documents_by_entities(list(related_entities))
    
    # Create doc_id to Document mapping
    doc_id_to_doc = {}
    for doc in all_documents:
        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
        doc_id_to_doc[doc_id] = doc
    
    # Get graph-based documents
    graph_docs = [doc_id_to_doc[doc_id] for doc_id in graph_doc_ids if doc_id in doc_id_to_doc]
    
    # 4. Do vector search
    vector_docs = vector_retriever.invoke(query)
    
    # 5. Combine results (prioritize graph results, then add vector results)
    combined = []
    seen_ids = set()
    
    # Add graph results first (they're entity-relevant)
    for doc in graph_docs[:k]:
        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
        if doc_id not in seen_ids:
            combined.append(doc)
            seen_ids.add(doc_id)
    
    # Add vector results to fill remaining slots
    for doc in vector_docs:
        if len(combined) >= k:
            break
        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
        if doc_id not in seen_ids:
            combined.append(doc)
            seen_ids.add(doc_id)
    
    return combined[:k]
