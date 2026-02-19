"""Knowledge graph storage using NetworkX"""

from typing import Dict, List, Set, Optional
import networkx as nx
from pathlib import Path
import pickle


class KnowledgeGraph:
    """Knowledge graph for storing entities and relationships"""
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize knowledge graph.
        
        Args:
            storage_path: Path to persist graph (optional)
        """
        self.graph = nx.DiGraph()
        self.storage_path = storage_path
        self.entity_to_docs: Dict[str, Set[str]] = {}  # Entity -> set of doc IDs
    
    def add_entity(self, entity: str, doc_id: str, entity_type: Optional[str] = None):
        """
        Add an entity to the graph.
        
        Args:
            entity: Entity name
            doc_id: Document ID containing this entity
            entity_type: Type of entity (PERSON, ORG, etc.)
        """
        if entity not in self.entity_to_docs:
            self.entity_to_docs[entity] = set()
            self.graph.add_node(entity, type=entity_type or "ENTITY")
        
        self.entity_to_docs[entity].add(doc_id)
    
    def add_relationship(self, source: str, target: str, relation: str, doc_id: Optional[str] = None):
        """
        Add a relationship between entities.
        
        Args:
            source: Source entity
            target: Target entity
            relation: Relationship type
            doc_id: Document ID where relationship was found
        """
        if source not in self.graph:
            self.graph.add_node(source)
        if target not in self.graph:
            self.graph.add_node(target)
        
        # Add edge with relationship label
        if self.graph.has_edge(source, target):
            # Update existing edge
            self.graph[source][target]['relations'].append(relation)
        else:
            self.graph.add_edge(source, target, relations=[relation], doc_id=doc_id)
    
    def get_related_entities(self, entity: str, max_depth: int = 2) -> Set[str]:
        """
        Get entities related to a given entity.
        
        Args:
            entity: Entity name
            max_depth: Maximum traversal depth
            
        Returns:
            Set of related entity names
        """
        if entity not in self.graph:
            return set()
        
        related = set()
        
        # Get direct neighbors
        neighbors = list(self.graph.neighbors(entity))
        related.update(neighbors)
        
        # Get neighbors of neighbors (if depth > 1)
        if max_depth > 1:
            for neighbor in neighbors:
                related.update(self.graph.neighbors(neighbor))
        
        return related
    
    def get_documents_by_entities(self, entities: List[str]) -> Set[str]:
        """
        Get document IDs that contain any of the given entities.
        
        Args:
            entities: List of entity names
            
        Returns:
            Set of document IDs
        """
        doc_ids = set()
        for entity in entities:
            if entity in self.entity_to_docs:
                doc_ids.update(self.entity_to_docs[entity])
        return doc_ids
    
    def save(self, path: Optional[str] = None):
        """Save graph to disk"""
        save_path = path or self.storage_path
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'graph': self.graph,
                    'entity_to_docs': self.entity_to_docs
                }, f)
    
    def load(self, path: Optional[str] = None):
        """Load graph from disk"""
        load_path = path or self.storage_path
        if load_path and Path(load_path).exists():
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
                self.graph = data['graph']
                self.entity_to_docs = data['entity_to_docs']


# Global knowledge graph instance
_knowledge_graph = None


def get_knowledge_graph(storage_path: str = "./knowledge_graph.pkl") -> KnowledgeGraph:
    """
    Get or create global knowledge graph instance.
    
    Args:
        storage_path: Path to persist graph
        
    Returns:
        KnowledgeGraph instance
    """
    global _knowledge_graph
    if _knowledge_graph is None:
        _knowledge_graph = KnowledgeGraph(storage_path)
        _knowledge_graph.load()  # Try to load existing graph
    return _knowledge_graph
