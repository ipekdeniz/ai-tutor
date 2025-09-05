from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import logging

from app.services.rag_service import RAGService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import ChromaVectorStore
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

router = APIRouter()

# Global services
rag_service: Optional[RAGService] = None


class QueryRequest(BaseModel):
    question: str
    num_results: Optional[int] = 5
    similarity_threshold: Optional[float] = 0.3


class ChatMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    use_context: Optional[bool] = True
    num_context_results: Optional[int] = 3


class QueryResponse(BaseModel):
    answer: str
    question: str
    sources: List[Dict[str, Any]]
    processing_time: float
    num_results_found: int
    num_relevant_results: int


class ChatResponse(BaseModel):
    answer: str
    context_used: bool
    sources: List[Dict[str, Any]]
    processing_time: float
    debug_info: Optional[Dict[str, Any]] = None


def initialize_rag_services(vector_store: ChromaVectorStore):
    """
    Initialize RAG services with existing vector store
    """
    global rag_service
    
    try:
        logger.info("Initializing RAG services...")
        
        # Initialize embedding service
        embedding_service = EmbeddingService()
        logger.info("Embedding service initialized")
        
        # Initialize Ollama service
        ollama_service = OllamaService()
        logger.info("Ollama service initialized")
        
        # Check Ollama model availability
        if not ollama_service.check_model_availability():
            logger.warning("Ollama model not available, but service will continue")
        
        # Initialize RAG service
        rag_service = RAGService(embedding_service, vector_store, ollama_service)
        logger.info("RAG service initialized successfully")
        
        return rag_service
        
    except Exception as e:
        logger.error(f"RAG services initialization failed: {str(e)}")
        raise RuntimeError(f"Failed to initialize RAG services: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question and get an answer based on uploaded documents
    """
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not available")
    
    try:
        result = rag_service.query(
            question=request.question,
            num_results=request.num_results,
            similarity_threshold=request.similarity_threshold
        )
        
        return QueryResponse(
            answer=result["answer"],
            question=result["question"],
            sources=result.get("sources", []),
            processing_time=result["processing_time"],
            num_results_found=result["num_results_found"],
            num_relevant_results=result.get("num_relevant_results", 0)
        )
        
    except Exception as e:
        logger.error(f"Query processing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


@router.post("/chat", response_model=ChatResponse)
async def chat_with_documents(request: ChatRequest):
    """
    Chat with the assistant using document context
    """
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not available")
    
    try:
        # Convert Pydantic models to dicts
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        
        result = rag_service.chat(
            messages=messages,
            use_context=request.use_context,
            num_context_results=request.num_context_results
        )
        
        return ChatResponse(
            answer=result["answer"],
            context_used=result["context_used"],
            sources=result.get("sources", []),
            processing_time=result["processing_time"],
            debug_info=result.get("debug_info")
        )
        
    except Exception as e:
        logger.error(f"Chat processing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


@router.get("/health")
async def get_rag_health():
    """
    Check RAG system health
    """
    if not rag_service:
        return {
            "status": "unhealthy",
            "error": "RAG service not initialized"
        }
    
    try:
        health = rag_service.get_service_health()
        return health
        
    except Exception as e:
        logger.error(f"RAG health check error: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


@router.get("/ollama/info")
async def get_ollama_info():
    """
    Get Ollama model information
    """
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not available")
    
    try:
        model_info = rag_service.ollama_service.get_model_info()
        return model_info
        
    except Exception as e:
        logger.error(f"Ollama info error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get Ollama info: {str(e)}")


@router.post("/test-query")
async def test_query():
    """
    Test query endpoint for debugging
    """
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not available")
    
    try:
        test_question = "What is this document about?"
        
        result = rag_service.query(
            question=test_question,
            num_results=3,
            similarity_threshold=0.1  # Lower threshold for testing
        )
        
        return {
            "test_question": test_question,
            "result": result,
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"Test query error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Test query failed: {str(e)}")


@router.get("/debug/vector-store")
async def debug_vector_store():
    """
    Debug vector store contents
    """
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not available")
    
    try:
        # Get vector store stats
        stats = rag_service.vector_store.get_collection_stats()
        
        # Try to get some sample data
        try:
            all_data = rag_service.vector_store.collection.get(
                include=["metadatas", "documents"],
                limit=5
            )
            
            sample_chunks = []
            if all_data and all_data.get('ids'):
                for i, chunk_id in enumerate(all_data['ids'][:5]):
                    metadata = all_data.get('metadatas', [{}])[i] if i < len(all_data.get('metadatas', [])) else {}
                    document = all_data.get('documents', [''])[i] if i < len(all_data.get('documents', [])) else ''
                    
                    sample_chunks.append({
                        "chunk_id": chunk_id,
                        "filename": metadata.get('filename', 'Unknown'),
                        "content_preview": document[:200] + "..." if len(document) > 200 else document,
                        "metadata": metadata
                    })
        except Exception as e:
            sample_chunks = [{"error": f"Could not fetch sample data: {str(e)}"}]
        
        return {
            "vector_store_stats": stats,
            "sample_chunks": sample_chunks,
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"Vector store debug error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Vector store debug failed: {str(e)}")