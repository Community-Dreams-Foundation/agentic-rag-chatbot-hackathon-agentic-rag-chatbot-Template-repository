"""Hybrid retrieval combining BM25 and embeddings"""

from typing import List, Optional, Dict
from langchain_core.documents import Document

from src.indexing.bm25 import BM25Retriever
from src.indexing.vectorstore import get_vectorstore, get_retriever


class HybridRetriever:
    """Combines BM25 (lexical) and embedding (semantic) retrieval"""
    
    def __init__(
        self,
        vectorstore,
        documents: List[Document],
        alpha: float = 0.5,
        k: int = 4
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vectorstore: ChromaDB vector store instance
            documents: All documents in the collection
            alpha: Weight for embeddings (0-1). 0.5 = equal weight, >0.5 = more weight to embeddings
            k: Number of documents to retrieve
        """
        self.vectorstore = vectorstore
        self.documents = documents
        self.alpha = alpha  # Weight for embeddings
        self.k = k
        
        # Create BM25 retriever
        self.bm25_retriever = BM25Retriever(documents)
        
        # Create embedding retriever
        self.embedding_retriever = get_retriever(vectorstore, k=k * 2, search_type="similarity")
    
    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Document]:
        """
        Retrieve documents using hybrid BM25 + embedding search.
        
        Args:
            query: Query string
            k: Number of documents to retrieve (defaults to self.k)
            filters: Metadata filters for ChromaDB
            
        Returns:
            List of retrieved Document objects
        """
        k = k or self.k
        
        # Get BM25 results
        bm25_results = self.bm25_retriever.retrieve(query, k=k * 2)
        
        # Get embedding results
        if filters:
            # Apply filters to embedding retriever
            embedding_retriever = get_retriever(
                self.vectorstore,
                k=k * 2,
                search_type="similarity",
                filters=filters  # Pass filters to retriever
            )
            embedding_results = embedding_retriever.invoke(query)
        else:
            embedding_results = self.embedding_retriever.invoke(query)
        
        # Apply filters to BM25 results (post-filter)
        if filters:
            filtered_bm25 = []
            for doc in bm25_results:
                # Check if document matches filters
                matches = True
                for key, value in filters.items():
                    if doc.metadata.get(key) != value:
                        matches = False
                        break
                if matches:
                    filtered_bm25.append(doc)
            bm25_results = filtered_bm25
        
        # Combine results using reciprocal rank fusion (RRF)
        combined = self._reciprocal_rank_fusion(bm25_results, embedding_results, k)
        
        return combined
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Document],
        embedding_results: List[Document],
        k: int
    ) -> List[Document]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF score = sum(1 / (k + rank)) for each result list
        
        Args:
            bm25_results: BM25 retrieval results
            embedding_results: Embedding retrieval results
            k: Number of final results
            
        Returns:
            Combined and ranked Document list
        """
        # Create document ID to document mapping
        doc_map = {}
        for doc in bm25_results + embedding_results:
            # Use metadata source + chunk_id as unique identifier
            doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
        
        # Compute RRF scores
        rrf_scores = {}
        
        # BM25 scores (weighted by 1 - alpha)
        for rank, doc in enumerate(bm25_results, start=1):
            doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1 - self.alpha) / (60 + rank)
        
        # Embedding scores (weighted by alpha)
        for rank, doc in enumerate(embedding_results, start=1):
            doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.alpha / (60 + rank)
        
        # Sort by RRF score and return top-k
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        top_k_ids = [doc_id for doc_id, score in sorted_docs[:k]]
        
        return [doc_map[doc_id] for doc_id in top_k_ids if doc_id in doc_map]


def get_hybrid_retriever(
    vectorstore,
    documents: List[Document],
    alpha: float = 0.5,
    k: int = 4,
    filters: Optional[Dict] = None
) -> HybridRetriever:
    """
    Get or create hybrid retriever.
    
    Args:
        vectorstore: ChromaDB vector store
        documents: All documents in collection
        alpha: Weight for embeddings (0-1)
        k: Number of documents to retrieve
        filters: Metadata filters
        
    Returns:
        HybridRetriever instance
    """
    return HybridRetriever(vectorstore, documents, alpha=alpha, k=k)
