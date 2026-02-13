"""
Embedding generation using Hugging Face models.
"""

from typing import List
from sentence_transformers import SentenceTransformer
from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from config import settings
from utils import logger


class EmbeddingGenerator:
    """Generate embeddings for text chunks."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize embedding generator.
        
        Args:
            model_name: Hugging Face model name (default from settings)
        """
        self.model_name = model_name or settings.embedding_model
        logger.info(f"Loading embedding model: {self.model_name}")
        
        # Initialize HuggingFace embedding model for LlamaIndex
        self.embed_model = HuggingFaceEmbedding(
            model_name=self.model_name
        )
        
        logger.info("Embedding model loaded successfully")
    
    def get_embed_model(self) -> BaseEmbedding:
        """
        Get the LlamaIndex embedding model.
        
        Returns:
            HuggingFaceEmbedding instance
        """
        return self.embed_model
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        # Use the embed model's batch method
        embeddings = []
        batch_size = 32
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = [self.embed_model.get_text_embedding(text) for text in batch]
            embeddings.extend(batch_embeddings)
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query string
            
        Returns:
            Embedding vector
        """
        return self.embed_model.get_query_embedding(query)