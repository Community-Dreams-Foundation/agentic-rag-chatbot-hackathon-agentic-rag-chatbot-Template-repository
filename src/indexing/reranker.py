"""Reranking using cross-encoder models"""

from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class Reranker:
    """Cross-encoder reranker for improving retrieval quality"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize reranker with cross-encoder model.
        
        Args:
            model_name: Name of the cross-encoder model
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Lazy load the cross-encoder model"""
        if self.model is None:
            print(f"Loading reranker model: {self.model_name}")
            self.model = CrossEncoder(self.model_name)
            print("✅ Reranker model loaded")
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 4
    ) -> List[Document]:
        """
        Rerank documents based on query relevance.
        
        Args:
            query: Query string
            documents: List of Document objects to rerank
            top_k: Number of top documents to return
            
        Returns:
            Reranked list of Document objects
        """
        if not documents:
            return []
        
        if len(documents) <= top_k:
            return documents
        
        self._load_model()
        
        # Create query-document pairs
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Sort documents by score (descending)
        scored_docs = list(zip(scores, documents))
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        
        # Return top-k
        return [doc for score, doc in scored_docs[:top_k]]


# Global reranker instance (lazy loaded)
_reranker = None


def get_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Reranker:
    """
    Get or create global reranker instance.
    
    Args:
        model_name: Name of the reranker model
        
    Returns:
        Reranker instance
    """
    global _reranker
    if _reranker is None:
        _reranker = Reranker(model_name)
    return _reranker
