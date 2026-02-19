"""Entity extraction from documents"""

from typing import List, Dict, Set
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import json
import re

from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL


# Global LLM instance
_llm = None


def get_llm():
    """Get or create Ollama LLM instance"""
    global _llm
    if _llm is None:
        _llm = OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
    return _llm


def extract_entities_llm(text: str) -> List[Dict]:
    """
    Extract entities using LLM.
    
    Args:
        text: Text to extract entities from
        
    Returns:
        List of entity dicts: [{"entity": "...", "type": "...", "context": "..."}]
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Extract key entities (people, organizations, concepts, methods, technologies) from the text.
Return JSON array with format:
[
  {"entity": "entity name", "type": "PERSON|ORG|CONCEPT|METHOD|TECH", "context": "brief context"}
]

Only extract significant entities that would be useful for knowledge graph connections."""),
        ("human", "{text}")
    ])
    
    try:
        llm = get_llm()
        chain = prompt | llm
        response = chain.invoke({"text": text[:2000]})  # Limit text length
        
        # Parse JSON response
        response_text = response if isinstance(response, str) else str(response)
        
        # Extract JSON from response
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            response_text = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            response_text = response_text[json_start:json_end].strip()
        
        entities = json.loads(response_text)
        if not isinstance(entities, list):
            entities = []
        
        return entities
    except Exception as e:
        print(f"Entity extraction error: {e}")
        return []


def extract_relationships_llm(text: str, entities: List[str]) -> List[Dict]:
    """
    Extract relationships between entities using LLM.
    
    Args:
        text: Text containing entities
        entities: List of entity names
        
    Returns:
        List of relationship dicts: [{"source": "...", "target": "...", "relation": "..."}]
    """
    if len(entities) < 2:
        return []
    
    entities_str = ", ".join(entities[:10])  # Limit to first 10 entities
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Extract relationships between entities in the text.
Return JSON array with format:
[
  {"source": "entity1", "target": "entity2", "relation": "relationship type"}
]

Only extract relationships that are explicitly mentioned in the text."""),
        ("human", f"Text: {text[:1500]}\n\nEntities: {entities_str}")
    ])
    
    try:
        llm = get_llm()
        chain = prompt | llm
        response = chain.invoke({})
        
        response_text = response if isinstance(response, str) else str(response)
        
        # Extract JSON
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            response_text = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            response_text = response_text[json_start:json_end].strip()
        
        relationships = json.loads(response_text)
        if not isinstance(relationships, list):
            relationships = []
        
        return relationships
    except Exception as e:
        print(f"Relationship extraction error: {e}")
        return []


def extract_entities_from_documents(documents: List[Document]) -> Dict[str, Set[str]]:
    """
    Extract entities from a list of documents.
    
    Args:
        documents: List of Document objects
        
    Returns:
        Dict mapping entity names to sets of document IDs
    """
    entity_to_docs = {}
    
    for doc in documents:
        doc_id = f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"
        text = doc.page_content
        
        # Extract entities
        entities = extract_entities_llm(text)
        
        for entity_info in entities:
            entity_name = entity_info.get("entity", "").strip()
            if entity_name:
                if entity_name not in entity_to_docs:
                    entity_to_docs[entity_name] = set()
                entity_to_docs[entity_name].add(doc_id)
    
    return entity_to_docs
