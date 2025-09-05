from fastapi import APIRouter, HTTPException
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/collection-debug")
async def debug_collection():
    """
    Debug what's in the ChromaDB collection
    """
    try:
        from app.api.documents import vector_store
        
        if not vector_store:
            raise HTTPException(status_code=500, detail="Vector store not ready")
        
        # Get all data
        all_data = vector_store.collection.get(
            include=["metadatas", "documents"]
        )
        
        if not all_data or not all_data.get('ids'):
            return {
                "total_chunks": 0,
                "unique_filenames": [],
                "sample_data": []
            }
        
        # Find unique filenames
        unique_filenames = set()
        sample_data = []
        
        ids = all_data.get('ids', [])
        metadatas = all_data.get('metadatas', [])
        documents = all_data.get('documents', [])
        
        for i, chunk_id in enumerate(ids):
            metadata = metadatas[i] if i < len(metadatas) else {}
            document = documents[i] if i < len(documents) else ""
            
            if metadata and 'filename' in metadata:
                unique_filenames.add(metadata['filename'])
            
            # Show first 5 examples
            if len(sample_data) < 5:
                sample_data.append({
                    "chunk_id": chunk_id,
                    "filename": metadata.get('filename', 'N/A') if metadata else 'N/A',
                    "content_preview": document[:100] + "..." if len(document) > 100 else document
                })
        
        return {
            "total_chunks": len(ids),
            "total_documents": len(unique_filenames),
            "unique_filenames": list(unique_filenames),
            "sample_data": sample_data,
            "filename_counts": {
                filename: sum(1 for m in metadatas if m and m.get('filename') == filename)
                for filename in unique_filenames
            }
        }
        
    except Exception as e:
        logger.error(f"Debug error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Debug error: {str(e)}")


@router.get("/chunk-ids")
async def debug_chunk_ids():
    """
    Check how chunk IDs are generated
    """
    try:
        from app.services.chunking_service import ChunkingService
        
        # Test text
        test_text = "This is a test text. Second sentence. Third sentence."
        metadata = {"filename": "test.pdf"}
        
        chunking_service = ChunkingService(chunk_size=50, chunk_overlap=10)
        nodes = chunking_service.chunk_document(test_text, metadata=metadata)
        
        chunk_info = []
        for node in nodes:
            chunk_info.append({
                "chunk_id": node.node_id,
                "content": node.get_content(),
                "metadata": node.metadata,
                "node_type": node.class_name(),
                "start_index": getattr(node, 'start_char_idx', None),
                "end_index": getattr(node, 'end_char_idx', None)
            })
        
        return {
            "test_text": test_text,
            "chunks_created": len(nodes),
            "chunk_details": chunk_info,
            "chunking_method": "llama_index_sentence_splitter"
        }
        
    except Exception as e:
        logger.error(f"Chunk ID debug error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chunk ID debug error: {str(e)}")