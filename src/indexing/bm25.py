"""BM25 lexical search implementation"""

from typing import List, Dict
from langchain_core.documents import Document
import re


class BM25Retriever:
    """BM25 lexical search retriever"""
    
    def __init__(self, documents: List[Document]):
        """
        Initialize BM25 retriever with documents.
        
        Args:
            documents: List of Document objects to index
        """
        self.documents = documents
        self.tokenized_docs = [self._tokenize(doc.page_content) for doc in documents]
        self.doc_freqs = self._compute_doc_freqs()
        self.idf = self._compute_idf()
        self.avg_doc_len = sum(len(doc) for doc in self.tokenized_docs) / len(self.tokenized_docs) if self.tokenized_docs else 0
        
        # BM25 parameters (standard values)
        self.k1 = 1.5
        self.b = 0.75
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words (lowercase, alphanumeric)"""
        # Convert to lowercase and extract words
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def _compute_doc_freqs(self) -> Dict[str, int]:
        """Compute document frequency for each term"""
        doc_freqs = {}
        for doc_tokens in self.tokenized_docs:
            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1
        return doc_freqs
    
    def _compute_idf(self) -> Dict[str, float]:
        """Compute inverse document frequency for each term"""
        n_docs = len(self.tokenized_docs)
        idf = {}
        for term, df in self.doc_freqs.items():
            idf[term] = max(1.0, (n_docs - df + 0.5) / (df + 0.5))
        return idf
    
    def _bm25_score(self, query_tokens: List[str], doc_tokens: List[str]) -> float:
        """Compute BM25 score for a document given query tokens"""
        score = 0.0
        doc_len = len(doc_tokens)
        
        # Term frequency in document
        term_freqs = {}
        for token in doc_tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1
        
        # Compute BM25 score
        for token in query_tokens:
            if token in term_freqs:
                tf = term_freqs[token]
                idf = self.idf.get(token, 1.0)
                
                # BM25 formula
                numerator = idf * tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len))
                score += numerator / denominator
        
        return score
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """
        Retrieve top-k documents using BM25.
        
        Args:
            query: Query string
            k: Number of documents to retrieve
            
        Returns:
            List of top-k Document objects
        """
        if not self.documents:
            return []
        
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        
        # Compute scores for all documents
        scores = []
        for i, doc_tokens in enumerate(self.tokenized_docs):
            score = self._bm25_score(query_tokens, doc_tokens)
            scores.append((score, i))
        
        # Sort by score (descending) and get top-k
        scores.sort(reverse=True, key=lambda x: x[0])
        top_indices = [idx for score, idx in scores[:k] if score > 0]
        
        return [self.documents[i] for i in top_indices]


def create_bm25_retriever(documents: List[Document]) -> BM25Retriever:
    """
    Create a BM25 retriever from documents.
    
    Args:
        documents: List of Document objects
        
    Returns:
        BM25Retriever instance
    """
    return BM25Retriever(documents)
