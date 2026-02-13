"""
Retriever for RAG-based context fetching.
"""

from typing import List, Dict
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

from utils import logger


class DocumentRetriever:
    """Retrieve relevant documentation chunks for queries."""
    
    def __init__(self, index: VectorStoreIndex, top_k: int = 5):
        """
        Initialize retriever.
        
        Args:
            index: LlamaIndex VectorStoreIndex
            top_k: Number of top results to retrieve
        """
        self.index = index
        self.top_k = top_k
        
        # Create retriever
        self.retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k
        )
        
        logger.info(f"Retriever initialized with top_k={top_k}")
    
    def retrieve(self, query: str, top_k: int = None) -> List[NodeWithScore]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Override default top_k
            
        Returns:
            List of NodeWithScore objects
        """
        k = top_k or self.top_k
        
        logger.info(f"Retrieving top {k} documents for query: {query[:100]}...")
        
        # Update retriever if top_k changed
        if k != self.top_k:
            self.retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=k
            )
        
        # Retrieve
        results = self.retriever.retrieve(query)
        
        logger.info(f"Retrieved {len(results)} documents")
        return results
    
    def retrieve_multiple_queries(self, queries: List[str], top_k: int = None) -> List[NodeWithScore]:
        """
        Retrieve documents for multiple queries and merge results.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            
        Returns:
            Merged list of unique NodeWithScore objects
        """
        logger.info(f"Retrieving for {len(queries)} queries")
        
        all_results = []
        seen_ids = set()
        
        for query in queries:
            results = self.retrieve(query, top_k)
            
            # Add unique results
            for result in results:
                node_id = result.node.node_id
                if node_id not in seen_ids:
                    all_results.append(result)
                    seen_ids.add(node_id)
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"Retrieved {len(all_results)} unique documents")
        return all_results
    
    def format_results_for_context(self, results: List[NodeWithScore]) -> str:
        """
        Format retrieved results into a context string for LLM.
        
        Args:
            results: List of NodeWithScore objects
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for idx, result in enumerate(results, 1):
            node = result.node
            score = result.score
            
            # Extract metadata
            url = node.metadata.get('url', 'Unknown')
            title = node.metadata.get('title', 'Unknown')
            
            context_part = f"""
[Document {idx}] (Relevance: {score:.3f})
Title: {title}
URL: {url}

{node.text}

---
"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def get_retrieval_stats(self, results: List[NodeWithScore]) -> Dict:
        """Get statistics about retrieved results."""
        if not results:
            return {
                "count": 0,
                "avg_score": 0,
                "min_score": 0,
                "max_score": 0
            }
        
        scores = [r.score for r in results]
        
        return {
            "count": len(results),
            "avg_score": sum(scores) / len(scores),
            "min_score": min(scores),
            "max_score": max(scores),
            "unique_sources": len(set(r.node.metadata.get('url', '') for r in results))
        }