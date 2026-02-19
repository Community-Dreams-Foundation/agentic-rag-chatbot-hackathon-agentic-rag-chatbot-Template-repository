"""Smart chunking with section-awareness and semantic boundaries"""

from typing import List, Dict
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re

from src.indexing.embeddings import get_embedding_model


def detect_sections_pdf(text: str, metadata: Dict) -> List[Dict]:
    """
    Detect sections in PDF text by looking for headings.
    
    Heuristics:
    - Lines that are shorter and end with colon
    - Lines that are all caps
    - Lines followed by blank line
    
    Args:
        text: Document text
        metadata: Document metadata
        
    Returns:
        List of section dicts with 'start', 'end', 'title'
    """
    lines = text.split('\n')
    sections = []
    current_section_start = 0
    current_title = "Introduction"
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        
        # Heuristic: Potential heading if:
        # 1. Short line (< 80 chars)
        # 2. Ends with colon or is all caps
        # 3. Followed by blank line
        is_potential_heading = (
            len(line_stripped) < 80 and
            line_stripped and
            (line_stripped.endswith(':') or 
             line_stripped.isupper() or
             (i + 1 < len(lines) and not lines[i + 1].strip()))
        )
        
        if is_potential_heading and i > current_section_start:
            # End previous section
            if i > current_section_start:
                sections.append({
                    'start': current_section_start,
                    'end': i,
                    'title': current_title
                })
            
            # Start new section
            current_section_start = i
            current_title = line_stripped
    
    # Add final section
    if current_section_start < len(lines):
        sections.append({
            'start': current_section_start,
            'end': len(lines),
            'title': current_title
        })
    
    return sections if sections else [{'start': 0, 'end': len(lines), 'title': 'Document'}]


def detect_sections_html(text: str, metadata: Dict) -> List[Dict]:
    """
    Detect sections in HTML text using heading tags.
    
    Args:
        text: Document text (already extracted from HTML)
        metadata: Document metadata
        
    Returns:
        List of section dicts
    """
    # For HTML, we'd ideally parse the original HTML, but if we only have text,
    # we use similar heuristics as PDF
    return detect_sections_pdf(text, metadata)


def semantic_chunk(
    text: str,
    chunk_size: int = 1000,
    similarity_threshold: float = 0.7
) -> List[str]:
    """
    Chunk text using semantic boundaries.
    
    Uses sentence embeddings to find where semantic similarity drops,
    indicating a good chunk boundary.
    
    Args:
        text: Text to chunk
        chunk_size: Target chunk size (characters)
        similarity_threshold: Minimum similarity to keep in same chunk
        
    Returns:
        List of chunk strings
    """
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) <= 1:
        return [text] if text.strip() else []
    
    # Get embeddings model
    embedding_model = get_embedding_model()
    
    # Compute sentence embeddings
    sentence_embeddings = embedding_model.embed_documents(sentences)
    
    # Find semantic boundaries
    chunks = []
    current_chunk = [sentences[0]]
    current_chunk_size = len(sentences[0])
    
    for i in range(1, len(sentences)):
        # Compute similarity with previous sentence
        if i > 0:
            # Cosine similarity
            prev_emb = sentence_embeddings[i - 1]
            curr_emb = sentence_embeddings[i]
            
            # Dot product (normalized embeddings)
            similarity = sum(a * b for a, b in zip(prev_emb, curr_emb))
            
            # Check if we should start a new chunk
            sentence_size = len(sentences[i])
            exceeds_size = (current_chunk_size + sentence_size) > chunk_size
            low_similarity = similarity < similarity_threshold
            
            if exceeds_size or (low_similarity and current_chunk_size > chunk_size * 0.5):
                # Finalize current chunk
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentences[i]]
                current_chunk_size = sentence_size
            else:
                # Add to current chunk
                current_chunk.append(sentences[i])
                current_chunk_size += sentence_size + 1  # +1 for space
        else:
            current_chunk.append(sentences[i])
            current_chunk_size += len(sentences[i])
    
    # Add final chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def section_aware_chunk(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Chunk documents while preserving section boundaries.
    
    Args:
        documents: List of Document objects
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of chunked Document objects
    """
    all_chunks = []
    
    for doc in documents:
        file_type = doc.metadata.get("file_type", "txt")
        text = doc.page_content
        
        # Detect sections based on file type
        if file_type == "pdf":
            sections = detect_sections_pdf(text, doc.metadata)
        elif file_type == "html":
            sections = detect_sections_html(text, doc.metadata)
        else:
            # For other types, treat as single section
            sections = [{'start': 0, 'end': len(text.split('\n')), 'title': 'Document'}]
        
        # Chunk within each section
        lines = text.split('\n')
        for section in sections:
            section_text = '\n'.join(lines[section['start']:section['end']])
            
            # Use semantic chunking within section
            semantic_chunks = semantic_chunk(section_text, chunk_size=chunk_size)
            
            # If semantic chunking doesn't work well, fall back to recursive splitter
            if not semantic_chunks or len(semantic_chunks) == 1:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=["\n\n", "\n", ". ", " ", ""]
                )
                semantic_chunks = splitter.split_text(section_text)
            
            # Create Document objects for each chunk
            for i, chunk_text in enumerate(semantic_chunks):
                chunk_metadata = doc.metadata.copy()
                chunk_metadata["chunk_id"] = i
                chunk_metadata["section_title"] = section.get('title', 'Unknown')
                chunk_metadata["section_index"] = sections.index(section)
                
                chunk_doc = Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                )
                all_chunks.append(chunk_doc)
    
    return all_chunks


def smart_chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    use_semantic: bool = True,
    use_sections: bool = True
) -> List[Document]:
    """
    Smart chunking with section-awareness and semantic boundaries.
    
    Args:
        documents: List of Document objects
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        use_semantic: Use semantic boundary detection
        use_sections: Preserve section boundaries
        
    Returns:
        List of chunked Document objects
    """
    if use_sections:
        return section_aware_chunk(documents, chunk_size, chunk_overlap)
    elif use_semantic:
        # Semantic chunking without section awareness
        all_chunks = []
        for doc in documents:
            semantic_chunks = semantic_chunk(doc.page_content, chunk_size=chunk_size)
            for i, chunk_text in enumerate(semantic_chunks):
                chunk_metadata = doc.metadata.copy()
                chunk_metadata["chunk_id"] = i
                all_chunks.append(Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                ))
        return all_chunks
    else:
        # Fall back to basic chunking
        from src.ingestion.chunking import chunk_documents
        return chunk_documents(documents, chunk_size, chunk_overlap)
