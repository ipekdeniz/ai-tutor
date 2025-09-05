from typing import List, Optional, cast
from llama_index.core.schema import Document, TextNode
from llama_index.core.node_parser import SentenceSplitter
import logging

logger = logging.getLogger(__name__)


class ChunkingService:
    """
    LlamaIndex-powered chunking service
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize LlamaIndex SentenceSplitter (Node Parser) with simple tokenizer
        self.node_parser = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n\n",
            paragraph_separator="\n\n\n",
            secondary_chunking_regex=r"[^,.;。？！]+[,.;。？！]?",
            tokenizer=lambda text: text.split()  # Simple whitespace tokenizer
        )
    
    def chunk_document(self, text: str, metadata: Optional[dict] = None) -> List[TextNode]:
        """
        Chunk text using LlamaIndex and return TextNodes directly
        """
        if not text.strip():
            return []
        
        try:
            logger.info(f"Starting LlamaIndex chunking: {len(text)} characters")
            
            # Create LlamaIndex Document
            document = Document(text=text)
            if metadata:
                document.metadata = metadata
            
            # Parse document into nodes using LlamaIndex
            base_nodes = self.node_parser.get_nodes_from_documents([document])
            nodes = cast(List[TextNode], base_nodes)
            
            # Add chunk metadata
            for i, node in enumerate(nodes):
                if node.metadata is None:
                    node.metadata = {}
                
                node.metadata.update({
                    "chunk_index": i,
                    "chunk_size": len(node.text),
                    "total_chunks": len(nodes),
                    "chunking_method": "llama_index_sentence_splitter"
                })
                
                # Merge with original metadata
                if metadata:
                    node.metadata.update(metadata)
            
            logger.info(f"LlamaIndex chunking completed: {len(nodes)} nodes created")
            return nodes
            
        except Exception as e:
            logger.error(f"LlamaIndex chunking failed: {str(e)}")
            raise RuntimeError(f"Chunking failed: {str(e)}")
    
    @staticmethod
    def get_text_content(nodes: List[TextNode]) -> List[str]:
        """
        Extract text content from TextNodes for embedding generation
        """
        return [node.get_content() for node in nodes]
    
    @staticmethod
    def prepare_nodes_for_vector_store(nodes: List[TextNode]) -> List[dict]:
        """
        Convert TextNodes to dictionary format for vector store
        """
        node_dicts = []
        
        for node in nodes:
            node_dict = {
                'chunk_id': node.node_id,
                'content': node.get_content(),
                'metadata': node.metadata or {},
                'node_type': node.class_name(),
                'relationships': {k: v.node_id for k, v in (node.relationships or {}).items()},
            }
            
            # Add start/end indices if available
            if hasattr(node, 'start_char_idx') and node.start_char_idx is not None:
                node_dict['start_index'] = node.start_char_idx
            if hasattr(node, 'end_char_idx') and node.end_char_idx is not None:
                node_dict['end_index'] = node.end_char_idx
            
            node_dicts.append(node_dict)
        
        return node_dicts