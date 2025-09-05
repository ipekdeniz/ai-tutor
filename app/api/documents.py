from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional
import logging

from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import ChromaVectorStore
from app.utils.file_utils import FileUtils

logger = logging.getLogger(__name__)

router = APIRouter()

# Global services
document_service = None


class DocumentUploadResponse(BaseModel):
    message: str
    document_id: str
    chunks_created: int
    processing_time: Optional[float] = None


class DocumentStats(BaseModel):
    total_documents: int
    total_chunks: int
    collection_name: str


def initialize_services():
    """
    Initialize services
    """
    global document_service
    
    try:
        logger.info("Initializing document services...")
        
        # Initialize embedding service
        embedding_service = EmbeddingService()
        logger.info("Embedding service ready")
        
        # Initialize vector store
        vector_store = ChromaVectorStore()
        logger.info("Vector store ready")
        
        # Initialize document service
        document_service = DocumentService(embedding_service, vector_store)
        logger.info("Document service ready")
        
        logger.info("All document services initialized successfully")
        
        return vector_store  # For index manager
        
    except Exception as e:
        logger.error(f"Service initialization error: {str(e)}")
        raise RuntimeError(f"Could not initialize document services: {str(e)}")


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process PDF document
    """
    try:
        if not document_service:
            raise HTTPException(
                status_code=500, 
                detail="Document services not ready"
            )
        
        # Filename validation
        if not FileUtils.validate_filename(file.filename):
            raise HTTPException(status_code=400, detail="Invalid filename")
        
        # Read file
        content = await file.read()
        
        # File validation
        if not FileUtils.validate_pdf_file(file.filename, content):
            raise HTTPException(status_code=400, detail="Invalid PDF file")
        
        # File size check
        if not FileUtils.validate_file_size(content, max_size_mb=50.0):
            raise HTTPException(status_code=400, detail="File too large (max 50MB)")
        
        # Document processing
        result = await document_service.process_and_store_document(
            filename=file.filename,
            file_content=content
        )
        
        return DocumentUploadResponse(
            message="Document successfully uploaded and processed",
            document_id=result["document_id"],
            chunks_created=result["chunks_created"],
            processing_time=result["processing_time"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document upload error: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Document processing error: {str(e)}"
        )


@router.get("/stats", response_model=DocumentStats)
async def get_document_stats():
    """
    Return document statistics
    """
    try:
        if not document_service:
            raise HTTPException(
                status_code=500, 
                detail="Document services not ready"
            )
        
        stats = document_service.get_document_statistics()
        
        return DocumentStats(
            total_documents=stats["total_documents"],
            total_chunks=stats["total_chunks"],
            collection_name=stats["collection_name"]
        )
        
    except Exception as e:
        logger.error(f"Stats retrieval error: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Could not retrieve statistics: {str(e)}"
        )


@router.delete("/reset")
async def reset_document_store():
    """
    WARNING: Deletes all documents!
    """
    try:
        if not document_service:
            raise HTTPException(
                status_code=500, 
                detail="Document services not ready"
            )
        
        result = document_service.reset_document_store()
        return result
        
    except Exception as e:
        logger.error(f"Reset error: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Reset failed: {str(e)}"
        )


@router.get("/health")
async def document_service_health():
    """
    Check document services health status
    """
    try:
        if not document_service:
            return {
                "status": "unhealthy",
                "document_service": False
            }

        health_data = document_service.get_service_health()
        return health_data

    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        return {
            "status": "error",
            "document_service": False,
            "error": str(e)
        }