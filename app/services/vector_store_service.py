import chromadb
from chromadb.config import Settings
import logging
from typing import List, Dict, Optional, Any
import uuid
from datetime import datetime

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    def __init__(self, collection_name: str = "documents", persist_directory: str = "./chroma_db", 
                 index_config=None):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.index_config = index_config
        self.client = None
        self.collection = None
        self._initialize_client()
    
    def _initialize_client(self):
        """
        Initialize ChromaDB client
        """
        try:
            # Create ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Create or get collection
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
                logger.info(f"Existing collection found: {self.collection_name}")
            except ValueError:
                # Create collection if it doesn't exist - use index config
                metadata = {"hnsw:space": "cosine"}
                if self.index_config:
                    metadata.update(self.index_config.to_chroma_metadata())
                
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata=metadata
                )
                logger.info(f"New collection created: {self.collection_name}")
            
            logger.info("ChromaDB initialized successfully")
            
        except Exception as e:
            logger.error(f"ChromaDB initialization error: {str(e)}")
            raise RuntimeError(f"Could not initialize vector store: {str(e)}")
    
    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> List[str]:
        """
        Add chunks and their embeddings to vector store
        """
        if not chunks or not embeddings:
            raise ValueError("Chunks and embeddings cannot be empty")
        
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must be equal")
        
        try:
            # Generate IDs
            chunk_ids = []
            documents = []
            metadatas = []
            
            for i, chunk in enumerate(chunks):
                # Generate unique ID - include filename and timestamp
                base_chunk_id = chunk.get('chunk_id', f"chunk_{i:04d}")
                filename = chunk.get('metadata', {}).get('filename', 'unknown')
                timestamp = int(datetime.now().timestamp() * 1000)  # milliseconds
                
                # Format: filename_timestamp_originalid_uuid
                unique_chunk_id = f"{filename}_{timestamp}_{base_chunk_id}_{uuid.uuid4().hex[:8]}"
                chunk_ids.append(unique_chunk_id)
                
                # Document content
                documents.append(chunk['content'])
                
                # Prepare metadata
                metadata = chunk.get('metadata', {})
                metadata.update({
                    'chunk_id': unique_chunk_id,
                    'start_index': chunk.get('start_index', 0),
                    'end_index': chunk.get('end_index', 0),
                    'created_at': datetime.now().isoformat(),
                    'chunk_length': len(chunk['content'])
                })
                metadatas.append(metadata)
            
            # Add to ChromaDB
            self.collection.add(
                ids=chunk_ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            logger.info(f"{len(chunk_ids)} chunks added to vector store")
            return chunk_ids
            
        except Exception as e:
            logger.error(f"Chunk addition error: {str(e)}")
            raise RuntimeError(f"Failed to add to vector store: {str(e)}")
    
    def search_similar(self, query_embedding: List[float], limit: int = 5, 
                      filter_metadata: Optional[Dict] = None) -> List[Dict]:
        """
        Search for chunks similar to query embedding
        """
        try:
            # Prepare search parameters
            search_params = {
                "query_embeddings": [query_embedding],
                "n_results": limit
            }
            
            # Add metadata filter if exists
            if filter_metadata:
                search_params["where"] = filter_metadata
            
            # Perform search
            results = self.collection.query(**search_params)
            
            # Format results
            formatted_results = []
            
            if results['ids'] and results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    result = {
                        'id': results['ids'][0][i],
                        'content': results['documents'][0][i],
                        'score': 1 - results['distances'][0][i],  # Convert cosine distance to similarity
                        'metadata': results['metadatas'][0][i] if results['metadatas'][0] else {}
                    }
                    formatted_results.append(result)
            
            logger.info(f"Search completed: {len(formatted_results)} results found")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search error: {str(e)}")
            raise RuntimeError(f"Vector store search failed: {str(e)}")
    
    def get_collection_stats(self) -> Dict:
        """
        Returns collection statistics
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"Statistics retrieval error: {str(e)}")
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "error": str(e)
            }
    
    def reset_collection(self):
        """
        Clears the collection (use carefully!)
        """
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Collection reset: {self.collection_name}")
        except Exception as e:
            logger.error(f"Collection reset error: {str(e)}")
            raise RuntimeError(f"Collection could not be reset: {str(e)}")