import logging
import time
from typing import List, Dict, Any, Optional

from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import ChromaVectorStore
from app.services.ollama_service import OllamaService
logger = logging.getLogger(__name__)


class RAGService:
    """
    Retrieval-Augmented Generation service that combines vector search with LLM
    """
    
    def __init__(self, 
                 embedding_service: EmbeddingService, 
                 vector_store: ChromaVectorStore, 
                 ollama_service: OllamaService):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.ollama_service = ollama_service
    
    def query(self, 
              question: str, 
              num_results: int = 5, 
              similarity_threshold: float = 0.3) -> Dict[str, Any]:
        """
        Process a question using RAG: retrieve relevant context and generate answer
        """
        start_time = time.time()
        
        try:
            logger.info(f"Processing RAG query: '{question[:100]}...'")
            
            # 1. Generate embedding for the question
            question_embedding = self.embedding_service.generate_single_embedding(question)
            
            # 2. Search for similar chunks in vector store
            search_results = self.vector_store.search_similar(
                query_embedding=question_embedding,
                limit=num_results
            )
            
            if not search_results:
                logger.warning("No similar documents found in vector store")
                return {
                    "answer": "I don't have any relevant documents to answer this question.",
                    "question": question,
                    "context_used": [],
                    "processing_time": time.time() - start_time,
                    "num_results_found": 0
                }
            
            # 3. Filter results by similarity threshold
            relevant_results = [
                result for result in search_results 
                if result.get('score', 0) >= similarity_threshold
            ]
            
            if not relevant_results:
                logger.warning(f"No results above siçilarity threshold {similarity_threshold}")
                return {
                    "answer": "I found some documents but they don't seem relevant enough to answer your question.",
                    "question": question,
                    "context_used": [],
                    "processing_time": time.time() - start_time,
                    "num_results_found": len(search_results),
                    "similarity_scores": [r.get('score', 0) for r in search_results]
                }
            
            # 4. Extract context from relevant chunks
            context_chunks = []
            sources = []
            
            for result in relevant_results:
                content = result.get('content', '')
                metadata = result.get('metadata', {})
                score = result.get('score', 0)
                
                if content.strip():
                    context_chunks.append(content)
                    sources.append({
                        "filename": metadata.get('filename', 'Unknown'),
                        "chunk_id": result.get('id'),
                        "similarity_score": score,
                        "content_preview": content[:200] + "..." if len(content) > 200 else content
                    })
            
            logger.info(f"Found {len(context_chunks)} relevant chunks for context")
            
            # 5. Generate answer using LLM with context
            answer = self.ollama_service.generate_response(
                prompt=question,
                context=context_chunks
            )
            
            processing_time = time.time() - start_time
            
            logger.info(f"RAG query completed in {processing_time:.2f}s")
            
            return {
                "answer": answer,
                "question": question,
                "context_used": context_chunks,
                "sources": sources,
                "processing_time": processing_time,
                "num_results_found": len(search_results),
                "num_relevant_results": len(relevant_results),
                "similarity_threshold_used": similarity_threshold
            }
            
        except Exception as e:
            logger.error(f"RAG query error: {str(e)}")
            raise RuntimeError(f"Failed to process question: {str(e)}")
    
    def chat(self, 
             messages: List[Dict[str, str]], 
             use_context: bool = True,
             num_context_results: int = 3) -> Dict[str, Any]:
        """
        Handle chat conversation with optional context retrieval
        """
        start_time = time.time()
        
        try:
            logger.info("Processing chat request")
            
            # Get the last user message for context retrieval
            last_user_message = None
            for message in reversed(messages):
                if message.get("role") == "user":
                    last_user_message = message.get("content", "")
                    break
            
            context_chunks = []
            sources = []
            
            if use_context and last_user_message:
                logger.info(f"Searching for context with query: '{last_user_message[:100]}...'")
                
                # Generate embedding for the last user message
                question_embedding = self.embedding_service.generate_single_embedding(last_user_message)
                
                # Search for context
                search_results = self.vector_store.search_similar(
                    query_embedding=question_embedding,
                    limit=num_context_results
                )
                
                logger.info(f"Found {len(search_results)} search results")
                
                # Extract relevant context (lowered threshold for chat)
                all_scores = []
                for result in search_results:
                    score = result.get('score', 0)
                    all_scores.append(score)
                    logger.info(f"Result score: {score}")
                    
                    if score >= 0.1:  # Very low threshold for debugging
                        content = result.get('content', '')
                        metadata = result.get('metadata', {})
                        
                        if content.strip():
                            context_chunks.append(content)
                            sources.append({
                                "filename": metadata.get('filename', 'Unknown'),
                                "similarity_score": score,
                                "content_preview": content[:100] + "..." if len(content) > 100 else content
                            })
                
                logger.info(f"Using {len(context_chunks)} context chunks")
                if context_chunks:
                    logger.info(f"First context preview: {context_chunks[0][:200]}...")
            
            # Generate response using chat completion
            answer = self.ollama_service.chat_completion(
                messages=messages,
                context=context_chunks if context_chunks else None
            )
            
            processing_time = time.time() - start_time
            
            return {
                "answer": answer,
                "context_used": len(context_chunks) > 0,
                "sources": sources,
                "processing_time": processing_time,
                "debug_info": {
                    "last_user_message": last_user_message,
                    "num_search_results": len(search_results) if use_context and last_user_message else 0,
                    "num_context_chunks": len(context_chunks),
                    "similarity_scores": [s.get("similarity_score", 0) for s in sources],
                    "all_search_scores": all_scores if use_context and last_user_message else []
                }
            }
            
        except Exception as e:
            logger.error(f"Chat error: {str(e)}")
            raise RuntimeError(f"Failed to process chat: {str(e)}")
    
    def get_service_health(self) -> Dict[str, Any]:
        """
        Check health of all RAG components
        """
        try:
            embedding_health = {
                "embedding_service": self.embedding_service is not None,
                "model_loaded": self.embedding_service.model is not None if self.embedding_service else False
            }
            
            vector_store_health = self.vector_store.get_collection_stats()
            
            ollama_health = self.ollama_service.get_service_health()
            
            all_healthy = (
                embedding_health["embedding_service"] and 
                embedding_health["model_loaded"] and
                vector_store_health.get("document_count", 0) > 0 and
                ollama_health["status"] == "healthy"
            )
            
            return {
                "status": "healthy" if all_healthy else "partial",
                "embedding_service": embedding_health,
                "vector_store": vector_store_health,
                "ollama_service": ollama_health,
                "rag_ready": all_healthy
            }
            
        except Exception as e:
            logger.error(f"RAG health check error: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }