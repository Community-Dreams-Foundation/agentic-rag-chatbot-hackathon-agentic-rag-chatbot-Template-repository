"""ChromaDB vector store setup and management"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Optional, Dict
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.config import CHROMA_DB_PATH, CHROMA_COLLECTION_NAME, EMBEDDING_PROVIDER
from src.indexing.embeddings import get_embedding_model


class LangChainEmbeddingsWrapper(Embeddings):
    """Wrapper to make our embedding models compatible with LangChain Embeddings interface"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        return self.embedding_model.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self.embedding_model.embed_query(text)


def get_vectorstore(
    collection_name: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    embedding_model_name: Optional[str] = None
) -> Chroma:
    """
    Get or create ChromaDB vector store.
    
    Args:
        collection_name: Name of the collection (defaults to config)
        embedding_provider: "ollama" or "sentence-transformers" (defaults to config)
        embedding_model_name: Name of embedding model (defaults to config)
        
    Returns:
        Chroma vector store instance
    """
    collection_name = collection_name or CHROMA_COLLECTION_NAME
    
    # Get embedding model
    embedding_model = get_embedding_model(provider=embedding_provider, model_name=embedding_model_name)
    embeddings = LangChainEmbeddingsWrapper(embedding_model)
    
    # Create ChromaDB client
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Get or create collection using langchain-chroma
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DB_PATH)
    )
    
    return vectorstore


def add_documents_to_vectorstore(
    vectorstore: Chroma,
    documents: List[Document]
) -> List[str]:
    """
    Add documents to vector store.
    
    Args:
        vectorstore: Chroma vector store instance
        documents: List of Document objects to add
        
    Returns:
        List of document IDs
    """
    if not documents:
        return []
    
    # Add documents to vector store
    ids = vectorstore.add_documents(documents)
    return ids


def get_all_documents(vectorstore: Chroma) -> List[Document]:
    """
    Get all documents from the vector store.
    
    Args:
        vectorstore: Chroma vector store instance
        
    Returns:
        List of all Document objects in the collection
    """
    try:
        # Access the underlying ChromaDB collection
        collection = vectorstore._collection
        
        # Get all documents from collection
        results = collection.get(include=["documents", "metadatas", "embeddings"])
        
        if not results or not results.get("ids"):
            return []
        
        # Reconstruct Document objects
        documents = []
        ids = results.get("ids", [])
        texts = results.get("documents", [])
        metadatas = results.get("metadatas", [])
        
        for i, doc_id in enumerate(ids):
            text = texts[i] if i < len(texts) else ""
            metadata = metadatas[i] if i < len(metadatas) else {}
            
            # Add document ID to metadata
            metadata["_id"] = doc_id
            
            doc = Document(
                page_content=text,
                metadata=metadata
            )
            documents.append(doc)
        
        return documents
    except Exception as e:
        print(f"Error getting all documents: {e}")
        return []


def get_retriever(
    vectorstore: Chroma,
    k: int = 4,
    search_type: str = "similarity",
    filters: Optional[Dict] = None
):
    """
    Get a retriever from vector store.
    
    Args:
        vectorstore: Chroma vector store instance
        k: Number of documents to retrieve
        search_type: Type of search ("similarity" or "mmr")
        filters: Metadata filters (e.g., {"source": "file.pdf", "page": 1})
        
    Returns:
        Retriever instance
    """
    search_kwargs = {"k": k}
    
    # Add metadata filters if provided
    if filters:
        # ChromaDB filter format
        where_clause = {}
        for key, value in filters.items():
            where_clause[key] = value
        search_kwargs["filter"] = where_clause
    
    if search_type == "similarity":
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs
        )
    elif search_type == "mmr":
        search_kwargs["fetch_k"] = k * 2
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs=search_kwargs
        )
    else:
        raise ValueError(f"Unknown search_type: {search_type}")
