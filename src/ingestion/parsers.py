"""File parsing module - supports PDF, HTML, TXT, DOCX, and URLs"""

import pdfplumber
from pathlib import Path
from typing import List, Dict, Optional
from langchain_core.documents import Document
from bs4 import BeautifulSoup
import docx
import requests
from urllib.parse import urlparse, urljoin


def parse_pdf(file_path: str) -> List[Document]:
    """
    Parse PDF file using pdfplumber (best accuracy).
    
    Args:
        file_path: Path to PDF file
        
    Returns:
        List of Document objects with text and metadata
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    
    documents = []
    
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                
                if text and text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "page": page_num,
                            "file_type": "pdf",
                            "filename": file_path.name
                        }
                    )
                    documents.append(doc)
    except Exception as e:
        raise ValueError(f"Error parsing PDF {file_path}: {str(e)}")
    
    return documents


def parse_html(file_path: str) -> List[Document]:
    """
    Parse HTML file using BeautifulSoup.
    
    Args:
        file_path: Path to HTML file
        
    Returns:
        List of Document objects
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"HTML file not found: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        if text and text.strip():
            return [Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "file_type": "html",
                    "filename": file_path.name
                }
            )]
        return []
    except Exception as e:
        raise ValueError(f"Error parsing HTML {file_path}: {str(e)}")


def parse_txt(file_path: str) -> List[Document]:
    """
    Parse plain text file.
    
    Args:
        file_path: Path to TXT file
        
    Returns:
        List of Document objects
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"TXT file not found: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if text and text.strip():
            return [Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "file_type": "txt",
                    "filename": file_path.name
                }
            )]
        return []
    except Exception as e:
        raise ValueError(f"Error parsing TXT {file_path}: {str(e)}")


def parse_docx(file_path: str) -> List[Document]:
    """
    Parse DOCX file.
    
    Args:
        file_path: Path to DOCX file
        
    Returns:
        List of Document objects
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DOCX file not found: {file_path}")
    
    try:
        doc = docx.Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = '\n'.join(paragraphs)
        
        if text and text.strip():
            return [Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "file_type": "docx",
                    "filename": file_path.name
                }
            )]
        return []
    except Exception as e:
        raise ValueError(f"Error parsing DOCX {file_path}: {str(e)}")


def parse_url(url: str) -> List[Document]:
    """
    Fetch and parse HTML from a URL.
    
    Args:
        url: URL to fetch HTML from
        
    Returns:
        List of Document objects
    """
    try:
        # Validate URL
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid URL: {url}")
        
        # Fetch HTML content
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Check content type
        content_type = response.headers.get('Content-Type', '').lower()
        if 'html' not in content_type and not url.endswith(('.html', '.htm')):
            # Try to parse anyway if it looks like HTML
            if not response.text.strip().startswith('<'):
                raise ValueError(f"URL does not appear to contain HTML content. Content-Type: {content_type}")
        
        # Save to temporary file for parsing
        from tempfile import NamedTemporaryFile
        import os
        
        with NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            f.write(response.text)
            temp_path = f.name
        
        try:
            # Parse the HTML
            documents = parse_html(temp_path)
            
            # Update metadata to include URL
            for doc in documents:
                doc.metadata['source'] = url
                doc.metadata['url'] = url
                doc.metadata['filename'] = parsed.path.split('/')[-1] or 'index.html'
            
            return documents
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
                
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Error fetching URL {url}: {str(e)}")
    except Exception as e:
        raise ValueError(f"Error parsing URL {url}: {str(e)}")


def parse_file(file_path: str) -> List[Document]:
    """
    Parse file based on extension or URL. Supports PDF, HTML, TXT, DOCX, and URLs.
    
    Args:
        file_path: Path to file or URL
        
    Returns:
        List of Document objects
    """
    # Check if it's a URL
    parsed = urlparse(file_path)
    if parsed.scheme in ('http', 'https'):
        return parse_url(file_path)
    
    # Otherwise, treat as file path
    file_path = Path(file_path)
    extension = file_path.suffix.lower()
    
    parsers = {
        '.pdf': parse_pdf,
        '.html': parse_html,
        '.htm': parse_html,
        '.txt': parse_txt,
        '.docx': parse_docx,
    }
    
    if extension not in parsers:
        raise ValueError(f"Unsupported file type: {extension}. Supported: {list(parsers.keys())} or URLs (http/https)")
    
    return parsers[extension](str(file_path))
