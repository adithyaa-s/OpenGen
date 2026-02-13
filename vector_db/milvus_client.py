"""
Milvus Lite vector database client.

Uses only LlamaIndex's MilvusVectorStore — no pymilvus ORM imports needed.
Milvus Lite stores everything in a local .db file, no Docker/server required.
"""

import os
from typing import List, Dict, Optional

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core import Document
from llama_index.vector_stores.milvus import MilvusVectorStore

from config import settings
from utils import logger
from .embeddings import EmbeddingGenerator


class MilvusClient:
    """Milvus Lite client — wraps LlamaIndex MilvusVectorStore."""

    def __init__(self):
        self.uri = settings.opengen_db_path          # e.g. "./milvus_opengen.db"
        self.collection_name = settings.milvus_collection_name
        self.dimension = settings.embedding_dimension

        self.embedding_generator = EmbeddingGenerator()
        self.vector_store: Optional[MilvusVectorStore] = None
        self.index: Optional[VectorStoreIndex] = None

        logger.info(f"Milvus Lite — db file: {self.uri}")

    def _make_vector_store(self, overwrite: bool = False) -> MilvusVectorStore:
        """Create a MilvusVectorStore pointed at the local .db file."""
        return MilvusVectorStore(
            uri=self.uri,
            collection_name=self.collection_name,
            dim=self.dimension,
            overwrite=overwrite,
        )

    def load_documents(self, documents: List[Document]) -> VectorStoreIndex:
        """
        Embed + store documents in Milvus Lite and return the index.
        Overwrites any existing collection so each scrape is fresh.
        """
        logger.info(f"Indexing {len(documents)} chunks into Milvus Lite…")

        self.vector_store = self._make_vector_store(overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

        self.index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=self.embedding_generator.get_embed_model(),
            show_progress=True,
        )

        logger.info("Indexing complete.")
        return self.index

    def get_index(self) -> Optional[VectorStoreIndex]:
        """
        Load an existing index from the .db file without re-embedding.
        Returns None if the db file doesn't exist yet.
        """
        if self.index is not None:
            return self.index

        if not os.path.exists(self.uri):
            logger.warning(f"No db file found at {self.uri} — run scrape first.")
            return None

        logger.info(f"Loading existing index from {self.uri}…")
        self.vector_store = self._make_vector_store(overwrite=False)

        self.index = VectorStoreIndex.from_vector_store(
            self.vector_store,
            embed_model=self.embedding_generator.get_embed_model(),
        )
        return self.index

    def get_stats(self) -> Dict:
        """Return basic info about the current db file."""
        exists = os.path.exists(self.uri)
        size_mb = round(os.path.getsize(self.uri) / 1024 / 1024, 2) if exists else 0
        return {
            "exists": exists,
            "uri": self.uri,
            "collection": self.collection_name,
            "size_mb": size_mb,
        }

    def close(self):
        """No-op — Milvus Lite needs no explicit disconnect."""
        logger.info("Milvus Lite closed.")