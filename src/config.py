"""Configuration management for the application"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3:8b")

# Embedding Configuration
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama")  # "ollama" or "sentence-transformers"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")  # Ollama model or sentence-transformers model

# ChromaDB Configuration
CHROMA_DB_PATH = Path(os.getenv("CHROMA_DB_PATH", "./chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "documents")

# Application Settings
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Retrieval Settings
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "4"))  # Number of top documents after reranking (default: 4)

# Ensure directories exist
CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
Path("./data").mkdir(parents=True, exist_ok=True)
Path("./artifacts").mkdir(parents=True, exist_ok=True)
