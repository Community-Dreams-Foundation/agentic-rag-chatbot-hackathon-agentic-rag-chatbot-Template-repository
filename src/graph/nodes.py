"""LangGraph nodes for RAG, retrieval, and memory"""

from typing import Dict
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from src.graph.state import AgentState
from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL
from src.indexing.vectorstore import get_vectorstore, get_retriever, get_all_documents
from src.indexing.hybrid_retriever import get_hybrid_retriever
from src.indexing.reranker import get_reranker
from src.knowledge_graph.graph_retriever import graph_retrieve
from src.knowledge_graph.graph_storage import get_knowledge_graph
from src.knowledge_graph.entity_extraction import extract_entities_from_documents, extract_relationships_llm
from src.memory.extractor import extract_memory_candidates
from src.memory.writer import write_memory, read_memory
from src.utils.citations import extract_citations_from_documents


# Initialize LLM (lazy loaded)
_llm = None


def get_llm():
    """Get or create Ollama LLM instance"""
    global _llm
    if _llm is None:
        _llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL
        )
    return _llm


def retrieve_node(state: AgentState) -> AgentState:
    """
    Retrieve relevant documents using hybrid retrieval (BM25 + embeddings) + reranking + knowledge graph.
    
    Strategy:
    1. Get candidate documents from vector store
    2. Use hybrid retriever (BM25 + embeddings) to get better candidates
    3. Optionally use knowledge graph to find entity-related documents
    4. Rerank results using cross-encoder
    5. Return top-k documents
    """
    try:
        query = state["query"]
        
        # Skip retrieval for clearly conversational queries that don't need documents
        conversational_queries = [
            "how are you",
            "hello",
            "hi",
            "hey",
            "what's up",
            "how's it going",
            "good morning",
            "good afternoon",
            "good evening",
            "thanks",
            "thank you",
            "bye",
            "goodbye"
        ]
        
        query_lower = query.lower().strip()
        if query_lower in conversational_queries or any(query_lower.startswith(phrase) for phrase in ["how are", "what's up", "how's it"]):
            # This is a conversational query, no documents needed
            state["documents"] = []
            state["citations"] = []
            state["retrieval_needed"] = False
            return state
        
        # Get vector store
        vectorstore = get_vectorstore()
        
        # Get retrieval filters from state (if any)
        filters = state.get("retrieval_filters")
        
        vector_retriever = get_retriever(vectorstore, k=20, filters=filters)  # Get candidates for initial search
        
        # Get initial candidates from vector search
        candidate_docs = vector_retriever.invoke(query)
        
        if not candidate_docs:
            state["documents"] = []
            state["citations"] = []
            state["retrieval_needed"] = False
            return state
        
        # Get ALL documents from vector store for BM25 and knowledge graph
        # This is needed for proper BM25 indexing and graph-based retrieval
        try:
            all_documents = get_all_documents(vectorstore)
        except Exception as e:
            print(f"Warning: Could not get all documents (using candidates only): {e}")
            all_documents = candidate_docs  # Fallback to candidates
        
        # Use hybrid retrieval (BM25 + embeddings)
        try:
            hybrid_retriever = get_hybrid_retriever(
                vectorstore,
                all_documents,  # Use ALL documents for BM25 (not just candidates)
                alpha=0.6,  # Slightly favor embeddings
                k=10  # Get more for reranking
            )
            hybrid_docs = hybrid_retriever.retrieve(query, k=10, filters=filters)
        except Exception as e:
            # Fallback to vector search if hybrid fails
            print(f"Hybrid retrieval error (using vector only): {e}")
            hybrid_docs = candidate_docs[:10]
        
        # Knowledge graph retrieval (if graph has entities)
        final_docs = hybrid_docs
        try:
            knowledge_graph = get_knowledge_graph()
            if len(knowledge_graph.graph.nodes) > 0:
                graph_docs = graph_retrieve(query, all_documents, vector_retriever, k=4)
                if graph_docs:
                    # Combine: prioritize graph results, then hybrid
                    seen_ids = set()
                    combined = []
                    for doc in graph_docs:
                        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
                        if doc_id not in seen_ids:
                            combined.append(doc)
                            seen_ids.add(doc_id)
                    for doc in hybrid_docs:
                        if len(combined) >= 10:
                            break
                        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
                        if doc_id not in seen_ids:
                            combined.append(doc)
                            seen_ids.add(doc_id)
                    final_docs = combined
        except Exception as e:
            print(f"Graph retrieval error (using hybrid only): {e}")
        
        # Rerank results using cross-encoder
        try:
            from src.config import RERANK_TOP_K
            reranker = get_reranker()
            documents = reranker.rerank(query, final_docs, top_k=RERANK_TOP_K)
        except Exception as e:
            # Fallback if reranking fails
            from src.config import RERANK_TOP_K
            print(f"Reranking error (using unreranked results): {e}")
            # Take up to RERANK_TOP_K documents (or all if fewer available)
            documents = final_docs[:RERANK_TOP_K] if len(final_docs) > RERANK_TOP_K else final_docs
        
        state["documents"] = documents
        state["retrieval_needed"] = False
        
        # Extract citations from retrieved documents (1-4 citations based on available documents)
        citations = extract_citations_from_documents(documents, query)
        state["citations"] = citations
        
    except Exception as e:
        state["error"] = f"Retrieval error: {str(e)}"
        state["documents"] = []
        state["citations"] = []
    
    return state


def rag_node(state: AgentState) -> AgentState:
    """
    Generate answer using RAG (Retrieval-Augmented Generation).
    
    Uses retrieved documents as context to answer the query.
    Also incorporates user memory context if available.
    """
    try:
        query = state["query"]
        documents = state.get("documents", [])
        
        if not documents:
            # No documents retrieved, so no citations should be shown
            state["answer"] = "I couldn't find relevant information in the uploaded documents to answer this question."
            state["citations"] = []  # Clear citations when no documents are used
            return state
        
        # Build context from documents
        context = "\n\n".join([doc.page_content for doc in documents])
        
        # Get user memory context to enhance answers
        memory_context = ""
        try:
            user_memory = read_memory("USER")
            if user_memory and len(user_memory) > 100:  # Has meaningful content
                # Extract recent memory entries (last 5)
                lines = user_memory.split("\n")
                memory_lines = [line for line in lines if line.strip().startswith("- **")][-5:]
                if memory_lines:
                    memory_context = "\n".join(memory_lines)
        except Exception as e:
            # If memory read fails, continue without it
            pass
        
        # Create RAG prompt with optional memory context
        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
            
Use only the information from the context to answer. If the context doesn't contain enough information, say so.
Be precise and cite specific details from the context when possible.

Context:
{context}"""
        
        if memory_context:
            system_prompt += f"\n\nUser Context (IMPORTANT - follow these preferences when formatting your response):\n{memory_context}\n\nWhen answering, please follow the user's preferences mentioned above (e.g., use bullet points if requested, provide detailed explanations with examples if preferred, etc.)."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{question}")
        ])
        
        # Generate answer
        llm = get_llm()
        chain = prompt | llm
        result = chain.invoke({"context": context, "question": query})
        
        # Handle response (OllamaLLM returns string)
        if isinstance(result, str):
            answer = result
        elif hasattr(result, 'content'):
            answer = result.content
        else:
            answer = str(result)
        
        # Handle string response
        if isinstance(answer, str):
            state["answer"] = answer
        else:
            state["answer"] = answer.content if hasattr(answer, 'content') else str(answer)
        
        # Check if answer actually used the documents
        # If answer indicates no information was found, or if the query is clearly conversational/meta,
        # clear citations so we don't pretend to be grounded in documents.
        answer_lower = state["answer"].lower()
        query_lower = query.lower()
        
        # Phrases that suggest we did NOT find/use document context
        no_info_phrases = [
            "i couldn't find",
            "i couldn't find relevant information",
            "the context doesn't contain",
            "doesn't contain enough information",
            "no relevant information"
        ]
        
        # Queries that are conversational or meta (e.g., greetings, capability questions)
        conversational_keywords = [
            "greeting",
            "greetings",
            "how are you",
            "how are u",
            "how's it going",
            "hello",
            "hi ",
            " hi",
            "hey",
            "what's up",
            "who are you",
            "what can you do",
            "what are you",
            "are you not able to answer greetings"
        ]
        
        # Clear citations in two cases:
        # 1) Answer explicitly says we couldn't find relevant info in the documents
        # 2) Query is clearly conversational/meta and not about the uploaded content
        if any(phrase in answer_lower for phrase in no_info_phrases) or \
           ("greet" in query_lower) or \
           any(kw in query_lower for kw in conversational_keywords):
            state["citations"] = []
        
        # Update messages with the answer for memory extraction
        from langchain_core.messages import AIMessage
        if "messages" not in state:
            state["messages"] = []
        state["messages"].append(AIMessage(content=state["answer"]))
        
    except Exception as e:
        state["error"] = f"RAG error: {str(e)}"
        state["answer"] = "I encountered an error while generating the answer. Please try again."
    
    return state


def memory_decision_node(state: AgentState) -> AgentState:
    """
    Decide if we should extract and store memory from the conversation.
    
    Analyzes the conversation to find high-signal facts worth remembering.
    Uses decision structure: {should_write, target, summary, confidence}
    """
    try:
        messages = state.get("messages", [])
        query = state.get("query", "")
        answer = state.get("answer", "")
        
        # Extract memory candidates from conversation
        # Returns list of {should_write, target, summary, confidence}
        memory_candidates = extract_memory_candidates(messages, query, answer)
        
        state["memory_candidates"] = memory_candidates
        
        # Group candidates by target for writing
        user_candidates = [c for c in memory_candidates if c.get("target") == "USER"]
        company_candidates = [c for c in memory_candidates if c.get("target") == "COMPANY"]
        
        # Store grouped candidates
        state["user_memory_candidates"] = user_candidates
        state["company_memory_candidates"] = company_candidates
        
        # Set memory_target based on what we have
        if user_candidates and company_candidates:
            state["memory_target"] = "BOTH"  # Write to both files
        elif user_candidates:
            state["memory_target"] = "USER"
        elif company_candidates:
            state["memory_target"] = "COMPANY"
        else:
            state["memory_target"] = None
            
    except Exception as e:
        state["error"] = f"Memory decision error: {str(e)}"
        state["memory_candidates"] = []
        state["user_memory_candidates"] = []
        state["company_memory_candidates"] = []
        state["memory_target"] = None
    
    return state


def memory_write_node(state: AgentState) -> AgentState:
    """
    Write memory to USER_MEMORY.md and/or COMPANY_MEMORY.md.
    
    Writes candidates to their respective target files based on decision structure.
    Supports writing to both files if there are different types of candidates.
    """
    try:
        memory_target = state.get("memory_target")
        user_candidates = state.get("user_memory_candidates", [])
        company_candidates = state.get("company_memory_candidates", [])
        
        # Write to appropriate files based on target
        if memory_target in ("USER", "BOTH") and user_candidates:
            write_memory("USER", user_candidates)
            state["user_context"] = state.get("user_context", {})
            state["user_context"]["last_memory_write"] = "USER"
        
        if memory_target in ("COMPANY", "BOTH") and company_candidates:
            write_memory("COMPANY", company_candidates)
            state["user_context"] = state.get("user_context", {})
            state["user_context"]["last_memory_write"] = "COMPANY"
        
    except Exception as e:
        state["error"] = f"Memory write error: {str(e)}"
    
    return state


def should_continue_to_memory(state: AgentState) -> str:
    """
    Conditional edge function: should we write memory?
    
    Checks if there are any candidates with should_write=true.
    
    Returns:
        "write" if memory should be written, "end" otherwise
    """
    memory_candidates = state.get("memory_candidates", [])
    
    # Check if any candidates have should_write=true
    has_writable = any(
        c.get("should_write", False) for c in memory_candidates
    )
    
    if has_writable:
        return "write"
    return "end"
