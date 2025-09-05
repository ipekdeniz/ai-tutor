import logging
from typing import Dict, List, Optional, Any
from enum import Enum
import time

logger = logging.getLogger(__name__)


class IndexType(Enum):
    HNSW = "hnsw"
    FLAT = "flat"
    IVF = "ivf"


class DistanceMetric(Enum):
    COSINE = "cosine"
    L2 = "l2"
    IP = "ip"  # Inner Product


class IndexConfig:
    """
    Index configuration settings
    """
    def __init__(
        self,
        index_type: IndexType = IndexType.HNSW,
        distance_metric: DistanceMetric = DistanceMetric.COSINE,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 50,
        batch_size: int = 1000,
        enable_metadata_indexing: bool = True
    ):
        self.index_type = index_type
        self.distance_metric = distance_metric
        self.hnsw_m = hnsw_m  # HNSW connection count
        self.hnsw_ef_construction = hnsw_ef_construction  # Number of candidates during construction
        self.hnsw_ef_search = hnsw_ef_search  # Number of candidates during search
        self.batch_size = batch_size
        self.enable_metadata_indexing = enable_metadata_indexing
    
    def to_chroma_metadata(self) -> Dict[str, Any]:
        """
        Convert to ChromaDB metadata format
        """
        metadata = {}
        
        if self.index_type == IndexType.HNSW:
            metadata.update({
                "hnsw:space": self.distance_metric.value,
                "hnsw:M": self.hnsw_m,
                "hnsw:ef_construction": self.hnsw_ef_construction,
                "hnsw:ef_search": self.hnsw_ef_search
            })
        
        return metadata


class IndexManager:
    """
    Vector index management and optimization
    """
    
    def __init__(self, vector_store, config: IndexConfig = None):
        self.vector_store = vector_store
        self.config = config or IndexConfig()
        self.index_stats = {}
    
    def optimize_index(self) -> Dict[str, Any]:
        """
        Optimizes the index
        """
        start_time = time.time()
        
        try:
            logger.info("Starting index optimization...")
            
            # Get collection stats
            stats = self.vector_store.get_collection_stats()
            doc_count = stats.get("document_count", 0)
            
            if doc_count == 0:
                return {
                    "status": "skipped",
                    "reason": "No documents to optimize",
                    "duration": 0
                }
            
            # Determine optimization strategy
            optimization_strategy = self._determine_optimization_strategy(doc_count)
            
            # Update index parameters
            if optimization_strategy["update_params"]:
                self._update_index_parameters(doc_count)
            
            # Batch processing with reindexing (if necessary)
            if optimization_strategy["reindex"]:
                self._perform_reindexing()
            
            optimization_time = time.time() - start_time
            
            self.index_stats = {
                "last_optimization": time.time(),
                "document_count": doc_count,
                "optimization_time": optimization_time,
                "strategy_used": optimization_strategy
            }
            
            logger.info(f"Index optimization completed: {optimization_time:.2f}s")
            
            return {
                "status": "completed",
                "duration": optimization_time,
                "document_count": doc_count,
                "strategy": optimization_strategy
            }
            
        except Exception as e:
            logger.error(f"Index optimization error: {str(e)}")
            return {
                "status": "failed",
                "error": str(e),
                "duration": time.time() - start_time
            }
    
    def _determine_optimization_strategy(self, doc_count: int) -> Dict[str, bool]:
        """
        Determines optimization strategy based on document count
        """
        if doc_count < 1000:
            return {
                "update_params": False,
                "reindex": False,
                "reason": "Small dataset, no optimization needed"
            }
        elif doc_count < 10000:
            return {
                "update_params": True,
                "reindex": False,
                "reason": "Medium dataset, parameter tuning"
            }
        else:
            return {
                "update_params": True,
                "reindex": True,
                "reason": "Large dataset, full optimization"
            }
    
    def _update_index_parameters(self, doc_count: int):
        """
        Updates index parameters based on document count
        """
        try:
            # Dynamic parameter settings
            if doc_count > 10000:
                self.config.hnsw_m = 32
                self.config.hnsw_ef_construction = 400
                self.config.hnsw_ef_search = 100
            elif doc_count > 5000:
                self.config.hnsw_m = 24
                self.config.hnsw_ef_construction = 300
                self.config.hnsw_ef_search = 75
            
            logger.info(f"Index parameters updated: M={self.config.hnsw_m}, "
                       f"ef_construction={self.config.hnsw_ef_construction}")
            
        except Exception as e:
            logger.error(f"Parameter update error: {str(e)}")
    
    def _perform_reindexing(self):
        """
        Performs reindexing (for large datasets)
        """
        try:
            logger.info("Starting reindexing...")
            
            # This operation is done automatically in ChromaDB
            # Manual control may be needed in the future
            
            logger.info("Reindexing completed")
            
        except Exception as e:
            logger.error(f"Reindexing error: {str(e)}")
    
    def get_index_info(self) -> Dict[str, Any]:
        """
        Returns index information
        """
        collection_stats = self.vector_store.get_collection_stats()
        
        return {
            "index_type": self.config.index_type.value,
            "distance_metric": self.config.distance_metric.value,
            "hnsw_parameters": {
                "M": self.config.hnsw_m,
                "ef_construction": self.config.hnsw_ef_construction,
                "ef_search": self.config.hnsw_ef_search
            },
            "collection_stats": collection_stats,
            "last_optimization": self.index_stats.get("last_optimization"),
            "optimization_history": self.index_stats
        }
    
    def benchmark_search_performance(self, query_embeddings: List[List[float]], 
                                   test_queries: int = 100) -> Dict[str, float]:
        """
        Benchmarks search performance
        """
        if not query_embeddings:
            return {"error": "No query embeddings provided"}
        
        try:
            logger.info(f"Starting search performance test: {test_queries} queries")
            
            total_time = 0
            successful_queries = 0
            
            for i in range(min(test_queries, len(query_embeddings))):
                start_time = time.time()
                
                try:
                    # Test search
                    results = self.vector_store.search_similar(
                        query_embeddings[i], 
                        limit=5
                    )
                    
                    if results:
                        successful_queries += 1
                    
                    query_time = time.time() - start_time
                    total_time += query_time
                    
                except Exception as e:
                    logger.warning(f"Test query {i} failed: {str(e)}")
                    continue
            
            if successful_queries == 0:
                return {"error": "No successful queries"}
            
            avg_query_time = total_time / successful_queries
            queries_per_second = 1.0 / avg_query_time if avg_query_time > 0 else 0
            
            performance_metrics = {
                "total_queries": successful_queries,
                "average_query_time_ms": avg_query_time * 1000,
                "queries_per_second": queries_per_second,
                "total_time_seconds": total_time,
                "success_rate": successful_queries / test_queries
            }
            
            logger.info(f"Performance test completed: {avg_query_time*1000:.2f}ms average")
            
            return performance_metrics
            
        except Exception as e:
            logger.error(f"Performance test error: {str(e)}")
            return {"error": str(e)}
    
    def suggest_optimizations(self) -> List[Dict[str, str]]:
        """
        Provides performance improvement suggestions
        """
        suggestions = []
        
        try:
            stats = self.vector_store.get_collection_stats()
            doc_count = stats.get("document_count", 0)
            
            # Document count based suggestions
            if doc_count > 50000:
                suggestions.append({
                    "type": "parameter_tuning",
                    "suggestion": "Increase HNSW M parameter to 64 for large datasets",
                    "priority": "high"
                })
            
            if doc_count > 10000 and self.config.hnsw_ef_search < 100:
                suggestions.append({
                    "type": "search_quality",
                    "suggestion": "Increase ef_search parameter to 100 for search quality",
                    "priority": "medium"
                })
            
            if self.config.distance_metric == DistanceMetric.L2:
                suggestions.append({
                    "type": "distance_metric",
                    "suggestion": "Try using cosine distance for text similarity",
                    "priority": "medium"
                })
            
            # General suggestions
            suggestions.append({
                "type": "maintenance",
                "suggestion": "Perform regular index optimization",
                "priority": "low"
            })
            
        except Exception as e:
            logger.error(f"Suggestion generation error: {str(e)}")
        
        return suggestions