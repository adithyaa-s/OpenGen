"""
Centralized configuration management using Pydantic Settings.
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM Configuration
    google_api_key: str
    ollama_base_url: str = "http://localhost:11434"
    
    # Milvus Lite Configuration
    # NOTE: Field name must NOT be milvus_uri — pydantic-settings would expose it
    # as MILVUS_URI which pymilvus hijacks at import time.
    opengen_db_path: str = "./milvus_opengen.db"
    milvus_collection_name: str = "documentation_vectors"
    
    # Embedding Configuration
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384  # For bge-small-en-v1.5
    
    # Model Names
    orchestrator_model: str = "gemini-2.0-flash-exp"
    coder_model: str = "qwen2.5-coder:3b"
    
    # Scraping Configuration
    max_depth: int = 3
    max_pages: int = 100
    request_timeout: int = 30
    user_agent: str = "OpenGenBot/1.0 (Documentation Scraper)"
    
    # Chunking Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()