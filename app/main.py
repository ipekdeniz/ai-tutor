from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI
from app.api import health, documents, index, debug, chat

# Disable ChromaDB telemetry completely
os.environ["ANONYMIZED_TELEMETRY"] = "False"


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()  # This ensures logs go to console
    ]
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        from app.api.documents import initialize_services
        from app.api.index import initialize_index_manager
        
        # Initialize document services and get vector_store
        vs = initialize_services()
        print("✅ Document services initialized successfully")
        
        # Initialize index manager
        initialize_index_manager(vs)
        print("✅ Index manager initialized successfully")
        
        # Initialize RAG services
        from app.api.chat import initialize_rag_services
        initialize_rag_services(vs)
        print("✅ RAG services initialized successfully")
        
    except Exception as e:
        print(f"❌ Service initialization error: {str(e)}")
        raise
    
    yield
    
    # Shutdown
    print("🔄 Application shutting down...")


app = FastAPI(
    title="AI Assistant Service",
    description="AI Assistant Service API with RAG capabilities",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])
app.include_router(index.router, prefix="/api/v1/index", tags=["indexing"])
app.include_router(chat.router, prefix="/api/v1/chat", tags=["chat"])
app.include_router(debug.router, prefix="/api/v1/debug", tags=["debug"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)