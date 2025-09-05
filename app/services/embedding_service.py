import logging
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import os

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """
        Load local embedding model - COMPLETELY OFFLINE
        """
        try:
            # Use only local snapshot
            local_model_path = "./models/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
            
            if not os.path.exists(local_model_path):
                raise FileNotFoundError(f"Local model not found: {local_model_path}")
            
            if not os.path.exists(f"{local_model_path}/config.json"):
                raise FileNotFoundError(f"Model config file not found: {local_model_path}/config.json")
            
            logger.info(f"Loading local embedding model: {local_model_path}")
            
            # Load completely offline
            self.model = SentenceTransformer(
                local_model_path, 
                device='cpu'  # Use CPU
            )
            
            logger.info("Embedding model loaded successfully (OFFLINE)")
            
        except Exception as e:
            logger.error(f"Could not load embedding model: {str(e)}")
            raise RuntimeError(f"Could not initialize embedding service: {str(e)}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for texts
        """
        if not self.model:
            raise RuntimeError("Embedding model not loaded")
        
        if not texts:
            return []
        
        try:
            # Filter empty texts
            valid_texts = [text for text in texts if text.strip()]
            
            if not valid_texts:
                return []
            
            logger.info(f"Creating embeddings for {len(valid_texts)} texts...")
            
            # Generate embeddings
            embeddings = self.model.encode(
                valid_texts,
                convert_to_numpy=True,
                show_progress_bar=True
            )
            
            # Convert numpy array to Python list
            embeddings_list = embeddings.tolist()
            
            logger.info(f"Embeddings created successfully: {len(embeddings_list)} items")
            
            return embeddings_list
            
        except Exception as e:
            logger.error(f"Embedding generation error: {str(e)}")
            raise RuntimeError(f"Could not generate embeddings: {str(e)}")
    
    def generate_single_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        """
        if not text.strip():
            raise ValueError("Text cannot be empty")
        
        embeddings = self.generate_embeddings([text])
        return embeddings[0] if embeddings else []
    
    def get_model_info(self) -> dict:
        """
        Return model information
        """
        return {
            "model_name": self.model_name,
            "is_loaded": self.model is not None,
            "embedding_dimension": self.model.get_sentence_embedding_dimension() if self.model else None
        }