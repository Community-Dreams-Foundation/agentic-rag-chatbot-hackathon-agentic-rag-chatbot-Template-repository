"""CLI interface using Click"""

import click
from pathlib import Path
from typing import Optional
from langchain_core.messages import HumanMessage, AIMessage

from src.ingestion.parsers import parse_file
from src.ingestion.chunking import chunk_documents
from src.ingestion.smart_chunking import smart_chunk_documents
from src.indexing.vectorstore import get_vectorstore, add_documents_to_vectorstore
from src.knowledge_graph.graph_storage import get_knowledge_graph
from src.knowledge_graph.entity_extraction import extract_entities_from_documents, extract_relationships_llm
from src.graph.graph import get_workflow
from src.graph.state import AgentState
from src.utils.citations import format_citations_for_display


@click.group()
def cli():
    """Agentic RAG Chatbot - CLI Interface"""
    pass


@cli.command()
@click.argument('file_path', type=str)
@click.option('--chunk-size', default=1000, help='Chunk size for text splitting')
@click.option('--chunk-overlap', default=200, help='Overlap between chunks')
def upload(file_path: str, chunk_size: int, chunk_overlap: int):
    """
    Upload and index a file or URL.
    
    FILE_PATH can be:
    - A local file path (PDF, HTML, TXT, DOCX)
    - A URL (http:// or https://) to fetch and parse HTML
    
    Examples:
        python -m src.cli.main upload document.pdf
        python -m src.cli.main upload https://docs.python.org/3/library/dataclasses.html
    """
    """
    Upload and index a file (PDF, HTML, TXT, DOCX).
    
    Example:
        python -m src.cli.main upload document.pdf
    """
    # Check if it's a URL
    from urllib.parse import urlparse
    parsed = urlparse(file_path)
    is_url = parsed.scheme in ('http', 'https')
    
    if is_url:
        click.echo(f"🌐 Fetching and parsing URL: {file_path}")
    else:
        click.echo(f"📄 Parsing file: {file_path}")
    
    try:
        # Parse file or URL
        documents = parse_file(file_path)
        click.echo(f"✅ Parsed {len(documents)} document(s)")
        
        # Smart chunking (section-aware + semantic boundaries)
        click.echo(f"📝 Smart chunking documents (size={chunk_size}, overlap={chunk_overlap})...")
        chunks = smart_chunk_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            use_semantic=True,
            use_sections=True
        )
        click.echo(f"✅ Created {len(chunks)} chunks")
        
        # Build knowledge graph from documents
        click.echo("🔗 Building knowledge graph...")
        try:
            knowledge_graph = get_knowledge_graph()
            
            # Extract entities from chunks
            entity_to_docs = extract_entities_from_documents(chunks)
            
            # Add entities to graph
            for entity_name, doc_ids in entity_to_docs.items():
                for doc_id in doc_ids:
                    # Find entity type if available
                    entity_type = None
                    for chunk in chunks:
                        chunk_id = f"{chunk.metadata.get('source', '')}_{chunk.metadata.get('chunk_id', '')}"
                        if chunk_id in doc_ids:
                            # Extract entity info from chunk (would need to store this)
                            break
                    knowledge_graph.add_entity(entity_name, doc_id, entity_type)
            
            # Extract relationships (sample chunks to avoid too many LLM calls)
            entity_list = list(entity_to_docs.keys())
            for chunk in chunks[:min(20, len(chunks))]:  # Limit to first 20 chunks
                chunk_id = f"{chunk.metadata.get('source', '')}_{chunk.metadata.get('chunk_id', '')}"
                # Get entities in this chunk
                chunk_entities = [e for e, doc_ids in entity_to_docs.items() if chunk_id in doc_ids]
                
                if len(chunk_entities) >= 2:
                    relationships = extract_relationships_llm(chunk.page_content, chunk_entities[:5])
                    for rel in relationships:
                        source = rel.get("source", "").strip()
                        target = rel.get("target", "").strip()
                        relation = rel.get("relation", "").strip()
                        if source and target and relation:
                            knowledge_graph.add_relationship(source, target, relation, chunk_id)
            
            knowledge_graph.save()
            click.echo(f"✅ Knowledge graph built with {len(knowledge_graph.graph.nodes)} entities and {len(knowledge_graph.graph.edges)} relationships")
        except Exception as e:
            click.echo(f"⚠️  Knowledge graph error (continuing without it): {e}")
            import traceback
            traceback.print_exc()
        
        # Add to vector store
        click.echo("🔍 Indexing in vector store...")
        vectorstore = get_vectorstore()
        ids = add_documents_to_vectorstore(vectorstore, chunks)
        click.echo(f"✅ Indexed {len(ids)} chunks successfully")
        
        click.echo(f"\n🎉 File '{file_path}' uploaded and indexed!")
        
    except Exception as e:
        click.echo(f"❌ Error: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('question', type=str)
@click.option('--session-id', default=None, help='Session ID for conversation tracking')
@click.option('--filter-source', default=None, help='Filter by source file (e.g., "document.pdf")')
@click.option('--filter-page', default=None, type=int, help='Filter by page number')
def ask(question: str, session_id: Optional[str], filter_source: Optional[str], filter_page: Optional[int]):
    """
    Ask a question and get an answer with citations.
    
    Example:
        python -m src.cli.main ask "What is the main topic?"
    """
    click.echo(f"❓ Question: {question}\n")
    
    try:
        # Get workflow
        workflow = get_workflow()
        
        # Build retrieval filters if provided
        retrieval_filters = None
        if filter_source or filter_page is not None:
            retrieval_filters = {}
            if filter_source:
                retrieval_filters["source"] = filter_source
                retrieval_filters["filename"] = filter_source
            if filter_page is not None:
                retrieval_filters["page"] = filter_page
        
        # Initialize state
        initial_state: AgentState = {
            "messages": [HumanMessage(content=question)],
            "query": question,
            "documents": [],
            "retrieval_needed": True,
            "retrieval_filters": retrieval_filters,
            "answer": "",
            "citations": [],
            "user_context": {},
            "memory_candidates": [],
            "user_memory_candidates": [],
            "company_memory_candidates": [],
            "memory_target": None,
            "session_id": session_id,
            "error": None
        }
        
        # Run workflow
        click.echo("🔍 Retrieving relevant documents...")
        result = workflow.invoke(initial_state)
        
        # Display answer
        answer = result.get("answer", "No answer generated.")
        click.echo(f"💬 Answer:\n{answer}\n")
        
        # Display citations
        citations = result.get("citations", [])
        if citations:
            click.echo(format_citations_for_display(citations))
        else:
            click.echo("📚 No citations available.")
        
        # Check for errors
        if result.get("error"):
            click.echo(f"⚠️  Warning: {result['error']}", err=True)
        
    except Exception as e:
        click.echo(f"❌ Error: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
def chat():
    """
    Start an interactive chat session.
    
    Example:
        python -m src.cli.main chat
    """
    click.echo("💬 Interactive Chat Mode")
    click.echo("Type 'exit' or 'quit' to end the session\n")
    
    # Initialize conversation history
    messages = []
    session_id = "interactive_session"
    
    try:
        workflow = get_workflow()
        
        while True:
            # Get user input
            question = click.prompt("You", type=str, default="")
            
            if question.lower() in ['exit', 'quit', 'q']:
                click.echo("👋 Goodbye!")
                break
            
            if not question.strip():
                continue
            
            # Add to conversation history
            messages.append(HumanMessage(content=question))
            
            # Initialize state
            initial_state: AgentState = {
                "messages": messages.copy(),
                "query": question,
                "documents": [],
                "retrieval_needed": True,
                "retrieval_filters": None,  # Can add filter support to chat mode later
                "answer": "",
                "citations": [],
                "user_context": {},
                "memory_candidates": [],
                "user_memory_candidates": [],
                "company_memory_candidates": [],
                "memory_target": None,
                "session_id": session_id,
                "error": None
            }
            
            # Run workflow
            click.echo("\n🔍 Processing...")
            result = workflow.invoke(initial_state)
            
            # Display answer
            answer = result.get("answer", "No answer generated.")
            click.echo(f"\n🤖 Assistant:\n{answer}\n")
            
            # Add assistant response to history
            messages.append(AIMessage(content=answer))
            
            # Show citations if available
            citations = result.get("citations", [])
            if citations:
                click.echo(format_citations_for_display(citations))
                click.echo()
            
    except KeyboardInterrupt:
        click.echo("\n👋 Goodbye!")
    except Exception as e:
        click.echo(f"❌ Error: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
def list_files():
    """List all indexed files in the vector store."""
    try:
        vectorstore = get_vectorstore()
        # Get collection
        collection = vectorstore._collection
        
        # Get all documents
        results = collection.get()
        
        if not results.get("ids"):
            click.echo("📚 No files indexed yet.")
            return
        
        # Extract unique sources
        metadatas = results.get("metadatas", [])
        sources = set()
        for metadata in metadatas:
            if metadata and "source" in metadata:
                sources.add(metadata["source"])
            elif metadata and "filename" in metadata:
                sources.add(metadata["filename"])
        
        click.echo(f"📚 Indexed files ({len(sources)}):")
        for source in sorted(sources):
            click.echo(f"  - {source}")
            
    except Exception as e:
        click.echo(f"❌ Error: {str(e)}", err=True)


if __name__ == "__main__":
    cli()
