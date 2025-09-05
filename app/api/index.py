from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
import logging

from app.services.index_manager_service import IndexManager, IndexConfig, IndexType, DistanceMetric

logger = logging.getLogger(__name__)

router = APIRouter()

# Global index manager
index_manager = None


class IndexOptimizationResponse(BaseModel):
    status: str
    duration: Optional[float] = None
    document_count: Optional[int] = None
    strategy: Optional[Dict] = None
    error: Optional[str] = None


class IndexInfoResponse(BaseModel):
    index_type: str
    distance_metric: str
    hnsw_parameters: Dict
    collection_stats: Dict
    last_optimization: Optional[float] = None
    optimization_history: Optional[Dict] = None


class PerformanceMetrics(BaseModel):
    total_queries: int
    average_query_time_ms: float
    queries_per_second: float
    total_time_seconds: float
    success_rate: float


class OptimizationSuggestion(BaseModel):
    type: str
    suggestion: str
    priority: str


def initialize_index_manager(vs):
    """
    Initialize index manager
    """
    global index_manager
    try:
        if vs is None:
            raise ValueError("Vector store cannot be None")
        
        # Create optimized config
        config = IndexConfig(
            index_type=IndexType.HNSW,
            distance_metric=DistanceMetric.COSINE,
            hnsw_m=16,
            hnsw_ef_construction=200,
            hnsw_ef_search=50
        )
        
        index_manager = IndexManager(vs, config)
        logger.info("Index manager initialized successfully")
        
    except Exception as e:
        logger.error(f"Index manager initialization error: {str(e)}")
        raise RuntimeError(f"Could not initialize index manager: {str(e)}")


@router.post("/optimize", response_model=IndexOptimizationResponse)
async def optimize_index():
    """
    Perform index optimization
    """
    try:
        if not index_manager:
            raise HTTPException(
                status_code=500,
                detail="Index manager not initialized"
            )
        
        logger.info("Starting index optimization...")
        result = index_manager.optimize_index()
        
        return IndexOptimizationResponse(**result)
        
    except Exception as e:
        logger.error(f"Index optimization error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Index optimization failed: {str(e)}"
        )


@router.get("/info", response_model=IndexInfoResponse)
async def get_index_info():
    """
    Return index information
    """
    try:
        if not index_manager:
            raise HTTPException(
                status_code=500,
                detail="Index manager not initialized"
            )
        
        info = index_manager.get_index_info()
        return IndexInfoResponse(**info)
        
    except Exception as e:
        logger.error(f"Index info retrieval error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve index info: {str(e)}"
        )


@router.post("/benchmark", response_model=PerformanceMetrics)
async def benchmark_search_performance(test_queries: int = 100):
    """
    Benchmark search performance
    """
    try:
        if not index_manager:
            raise HTTPException(
                status_code=500,
                detail="Index manager not initialized"
            )
        
        # Get sample embeddings from embedding service
        from app.api.documents import embedding_service
        
        if not embedding_service:
            raise HTTPException(
                status_code=500,
                detail="Embedding service not ready"
            )
        
        # Sample texts for test queries
        test_texts = [
            "What is artificial intelligence?",
            "How does machine learning work?",
            "Explain neural networks",
            "What is deep learning?",
            "How to implement RAG system?"
        ]
        
        # Generate test embeddings
        test_embeddings = embedding_service.generate_embeddings(test_texts)
        
        if not test_embeddings:
            raise HTTPException(
                status_code=400,
                detail="Could not generate test embeddings"
            )
        
        # Perform benchmark
        metrics = index_manager.benchmark_search_performance(
            test_embeddings, 
            test_queries
        )
        
        if "error" in metrics:
            raise HTTPException(
                status_code=500,
                detail=metrics["error"]
            )
        
        return PerformanceMetrics(**metrics)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Benchmark error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Benchmark failed: {str(e)}"
        )


@router.get("/suggestions", response_model=List[OptimizationSuggestion])
async def get_optimization_suggestions():
    """
    Return index optimization suggestions
    """
    try:
        if not index_manager:
            raise HTTPException(
                status_code=500,
                detail="Index manager not initialized"
            )
        
        suggestions = index_manager.suggest_optimizations()
        
        return [OptimizationSuggestion(**suggestion) for suggestion in suggestions]
        
    except Exception as e:
        logger.error(f"Suggestions retrieval error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve suggestions: {str(e)}"
        )


@router.get("/health")
async def index_service_health():
    """
    Check index service health status
    """
    return {
        "index_manager": index_manager is not None,
        "status": "healthy" if index_manager else "unhealthy"
    }