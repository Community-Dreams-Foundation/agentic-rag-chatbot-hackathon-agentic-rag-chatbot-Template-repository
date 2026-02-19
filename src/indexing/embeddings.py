"""Embedding generation - supports Ollama and sentence-transformers"""

from typing import List, Optional
import requests
import json

from src.config import EMBEDDING_PROVIDER, EMBEDDING_MODEL, OLLAMA_BASE_URL


class OllamaEmbeddingModel:
    """Wrapper for Ollama embedding model"""
    
    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama embedding model.
        
        Args:
            model_name: Name of the Ollama embedding model (e.g., "nomic-embed-text")
            base_url: Ollama base URL
        """
        self.model_name = model_name
        self.base_url = base_url
        print(f"Using Ollama embedding model: {model_name}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using Ollama.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        embeddings = []
        for text in texts:
            embedding = self._embed_text(text)
            embeddings.append(embedding)
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query text.
        
        Args:
            text: Query text string
            
        Returns:
            Embedding vector (list of floats)
        """
        return self._embed_text(text)
    
    def _embed_text(self, text: str) -> List[float]:
        """Call Ollama embedding API"""
        url = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model_name,
            "prompt": text
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            return data.get("embedding", [])
        except Exception as e:
            raise ValueError(f"Error getting embedding from Ollama: {str(e)}")


class SentenceTransformerEmbeddingModel:
    """Wrapper for sentence-transformers embedding model"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding model.
        
        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Lazy load the model (only when needed)"""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading sentence-transformers model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("✅ Embedding model loaded")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        self._load_model()
        embeddings = self.model.encode(texts, show_progress_bar=len(texts) > 10)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query text.
        
        Args:
            text: Query text string
            
        Returns:
            Embedding vector (list of floats)
        """
        self._load_model()
        embedding = self.model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()


# Global embedding model instance (lazy loaded)
_embedding_model = None


def get_embedding_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None
):
    """
    Get or create global embedding model instance.
    
    Args:
        provider: "ollama" or "sentence-transformers" (defaults to config)
        model_name: Name of the model (defaults to config)
        
    Returns:
        EmbeddingModel instance (OllamaEmbeddingModel or SentenceTransformerEmbeddingModel)
    """
    global _embedding_model
    
    # Use config defaults if not provided
    provider = provider or EMBEDDING_PROVIDER
    model_name = model_name or EMBEDDING_MODEL
    
    if _embedding_model is None:
        if provider == "ollama":
            _embedding_model = OllamaEmbeddingModel(model_name, OLLAMA_BASE_URL)
        elif provider == "sentence-transformers":
            _embedding_model = SentenceTransformerEmbeddingModel(model_name)
        else:
            raise ValueError(f"Unknown embedding provider: {provider}. Use 'ollama' or 'sentence-transformers'")
    
    return _embedding_model
