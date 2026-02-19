"""Text chunking strategies for documents"""

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Chunk documents into smaller pieces for vector indexing.
    
    Uses RecursiveCharacterTextSplitter which tries to split on:
    1. Paragraphs (\n\n)
    2. Sentences (.)
    3. Words (spaces)
    4. Characters
    
    Args:
        documents: List of Document objects to chunk
        chunk_size: Maximum size of each chunk (in characters)
        chunk_overlap: Overlap between chunks (in characters)
        
    Returns:
        List of chunked Document objects with metadata preserved
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = []
    
    for doc in documents:
        # Split the document
        doc_chunks = text_splitter.split_text(doc.page_content)
        
        # Create Document objects for each chunk
        for i, chunk_text in enumerate(doc_chunks):
            # Preserve original metadata
            chunk_metadata = doc.metadata.copy()
            chunk_metadata["chunk_id"] = i
            chunk_metadata["total_chunks"] = len(doc_chunks)
            
            chunk_doc = Document(
                page_content=chunk_text,
                metadata=chunk_metadata
            )
            chunks.append(chunk_doc)
    
    return chunks
