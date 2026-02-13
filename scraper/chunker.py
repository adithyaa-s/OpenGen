"""
Smart document chunking for optimal retrieval.
"""

from typing import List, Dict
import re
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Document


class DocChunker:
    """Intelligent document chunking for vector storage."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Overlap between chunks for context preservation
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def chunk_document(self, doc_data: Dict) -> List[Document]:
        """
        Chunk a parsed document into smaller pieces.
        
        Args:
            doc_data: Parsed document data from DocParser
            
        Returns:
            List of LlamaIndex Document objects
        """
        content = doc_data['content']
        url = doc_data['url']
        title = doc_data['title']
        
        # Create base document
        base_doc = Document(
            text=content,
            metadata={
                "url": url,
                "title": title,
                "source": "documentation"
            }
        )
        
        # Split into chunks
        chunks = self.splitter.get_nodes_from_documents([base_doc])
        
        # Enhance chunks with code blocks if they're nearby
        enhanced_chunks = self._enhance_with_code_blocks(
            chunks, 
            doc_data.get('code_blocks', [])
        )
        
        return enhanced_chunks
    
    def _enhance_with_code_blocks(self, chunks: List, code_blocks: List[Dict]) -> List:
        """
        Add relevant code blocks to chunks that reference them.
        
        Args:
            chunks: Text chunks
            code_blocks: Extracted code blocks
            
        Returns:
            Enhanced chunks
        """
        for chunk in chunks:
            # Check if chunk references code
            if self._mentions_code(chunk.text):
                # Add code blocks to metadata
                chunk.metadata['has_code_reference'] = True
        
        return chunks
    
    def _mentions_code(self, text: str) -> bool:
        """Check if text mentions code/examples."""
        code_indicators = [
            'example', 'code', 'function', 'method', 'class',
            'usage', 'syntax', '```', 'import', 'const', 'let',
            'def ', 'function(', 'class '
        ]
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in code_indicators)
    
    def chunk_multiple_documents(self, docs_data: List[Dict]) -> List[Document]:
        """
        Chunk multiple documents at once.
        
        Args:
            docs_data: List of parsed document data
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        for doc_data in docs_data:
            chunks = self.chunk_document(doc_data)
            all_chunks.extend(chunks)
        
        return all_chunks