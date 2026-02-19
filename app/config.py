from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = ROOT_DIR / "vector_store" / "chroma"
COLLECTION_NAME = "rag_docs"
DEFAULT_TOP_K = 3

