import logging
import time

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import ChromaVectorStore
from app.utils.file_utils import FileUtils

logger = logging.getLogger(__name__)

class DocumentService:
    """
    Service that manages document processing business logic
    """
    
    def __init__(self, embedding_service: EmbeddingService, vector_store: ChromaVectorStore):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
    
    async def process_and_store_document(
        self, 
        filename: str, 
        file_content: bytes,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> dict:
        """
        Process PDF file and save to vector store
        """
        start_time = time.time()
        
        try:
            logger.info(f"Document processing started: {filename}")
            
            # 1. Extract text from PDF
            text = FileUtils.extract_text_from_pdf(file_content)
            
            if not text.strip():
                raise ValueError("No text extracted from PDF")
            
            logger.info(f"Text extracted: {len(text)} characters")
            
            # 2. Split text into chunks using LlamaIndex
            chunking_service = ChunkingService(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            metadata = {
                "filename": filename,
                "file_type": "pdf",
                "upload_source": "api",
                "file_size": len(file_content)
            }
            
            nodes = chunking_service.chunk_document(text, metadata=metadata)
            
            if not nodes:
                raise ValueError("No chunks created from document")
            
            logger.info(f"Chunking completed: {len(nodes)} nodes created")
            
            # 3. Generate embeddings
            chunk_texts = chunking_service.get_text_content(nodes)
            embeddings = self.embedding_service.generate_embeddings(chunk_texts)
            
            if len(embeddings) != len(nodes):
                raise ValueError("Embedding count doesn't match chunk count")
            
            logger.info(f"Embeddings generated: {len(embeddings)} embeddings")
            
            # 4. Save to vector store
            chunk_dicts = chunking_service.prepare_nodes_for_vector_store(nodes)
            saved_ids = self.vector_store.add_chunks(chunk_dicts, embeddings)
            
            processing_time = time.time() - start_time
            
            logger.info(
                f"Document processed successfully: {filename}, "
                f"{len(saved_ids)} chunks saved, "
                f"time: {processing_time:.2f}s"
            )
            
            return {
                "document_id": filename,
                "chunks_created": len(saved_ids),
                "processing_time": processing_time,
                "text_length": len(text),
                "saved_chunk_ids": saved_ids
            }
            
        except Exception as e:
            logger.error(f"Document processing error for {filename}: {str(e)}")
            raise
    
    def get_document_statistics(self) -> dict:
        """
        Calculates document statistics
        """
        try:
            stats = self.vector_store.get_collection_stats()
            
            # Calculate unique filenames
            try:
                all_data = self.vector_store.collection.get(include=["metadatas"])
                
                unique_filenames = set()
                if all_data and all_data.get('metadatas'):
                    for metadata in all_data['metadatas']:
                        if metadata and 'filename' in metadata:
                            unique_filenames.add(metadata['filename'])
                
                total_documents = len(unique_filenames)
                
            except Exception as e:
                logger.warning(f"Document count calculation failed: {str(e)}")
                total_documents = 0
            
            return {
                "total_documents": total_documents,
                "total_chunks": stats.get("document_count", 0),
                "collection_name": stats.get("collection_name", "unknown")
            }
            
        except Exception as e:
            logger.error(f"Statistics calculation error: {str(e)}")
            raise
    
    def reset_document_store(self) -> dict:
        """
        Deletes all documents
        """
        try:
            self.vector_store.reset_collection()
            logger.warning("Document store reset!")
            
            return {"message": "All documents deleted"}
            
        except Exception as e:
            logger.error(f"Reset error: {str(e)}")
            raise
    
    def get_service_health(self) -> dict:
        """
        Checks service health status
        """
        health_status = {
            "embedding_service": self.embedding_service is not None,
            "vector_store": self.vector_store is not None,
            "status": "healthy" if all([
                self.embedding_service, 
                self.vector_store
            ]) else "unhealthy"
        }
        
        if self.embedding_service:
            health_status.update(self.embedding_service.get_model_info())
        
        if self.vector_store:
            health_status.update(self.vector_store.get_collection_stats())
        
        return health_status