"""
Document Sync API Endpoints
REST API for document lifecycle management:
- Sync documents with hash-based change detection
- Upsert only changed chunks
- Auto-delete removed files
- CRUD operations for documents
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging
import os

from scripts.document_sync import get_hash_manager, get_sync_pipeline
from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Document Sync API", version="1.0.0")

# Configuration
DATA_PATH = os.getenv("DATA_PATH", "data/")
VECTOR_DB_PATH = os.getenv("DB_FAISS_PATH", "vector_db/db_faiss")
HASH_DB_PATH = "data/document_hashes.json"


# Request/Response Models
class SyncRequest(BaseModel):
    force_rebuild: bool = False
    data_path: Optional[str] = None


class SyncResponse(BaseModel):
    success: bool
    message: str
    stats: Dict[str, Any]


class DeleteRequest(BaseModel):
    file_path: str


class DeleteResponse(BaseModel):
    success: bool
    message: str
    deleted_doc_ids: List[str]


class DocumentStatusResponse(BaseModel):
    total_files: int
    total_chunks: int
    file_list: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    hash_db_exists: bool
    vector_db_exists: bool
    data_directory_exists: bool


# Endpoints

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        hash_db_exists=os.path.exists(HASH_DB_PATH),
        vector_db_exists=os.path.exists(VECTOR_DB_PATH),
        data_directory_exists=os.path.exists(DATA_PATH)
    )


@app.post("/sync", response_model=SyncResponse)
async def sync_documents(request: SyncRequest, background_tasks: BackgroundTasks):
    """
    Sync documents with vector database
    Only upserts changed chunks based on hash comparison
    """
    try:
        data_path = request.data_path or DATA_PATH
        
        # Get sync pipeline
        pipeline = get_sync_pipeline(VECTOR_DB_PATH, data_path)
        
        # Run sync
        stats = pipeline.sync_documents(force_rebuild=request.force_rebuild)
        
        return SyncResponse(
            success=True,
            message="Document sync completed successfully",
            stats=stats
        )
    except Exception as e:
        logger.error(f"Sync failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sync/background")
async def sync_documents_background(request: SyncRequest, background_tasks: BackgroundTasks):
    """
    Sync documents in background
    Returns immediately, runs sync in background
    """
    def run_sync():
        try:
            data_path = request.data_path or DATA_PATH
            pipeline = get_sync_pipeline(VECTOR_DB_PATH, data_path)
            pipeline.sync_documents(force_rebuild=request.force_rebuild)
            logger.info("Background sync completed")
        except Exception as e:
            logger.error(f"Background sync failed: {e}")
    
    background_tasks.add_task(run_sync)
    
    return JSONResponse(
        content={
            "success": True,
            "message": "Background sync started"
        }
    )


@app.delete("/documents", response_model=DeleteResponse)
async def delete_document(request: DeleteRequest):
    """
    Delete document and its vectors from system
    """
    try:
        hash_manager = get_hash_manager()
        
        # Delete from hash database
        deleted_doc_ids = hash_manager.delete_by_file_path(request.file_path)
        
        if not deleted_doc_ids:
            return DeleteResponse(
                success=False,
                message=f"No documents found for file: {request.file_path}",
                deleted_doc_ids=[]
            )
        
        # Note: FAISS doesn't support deletion easily
        # In production, use a vector DB with delete support
        logger.warning(f"Vector deletion not fully supported in FAISS. Hash records deleted: {deleted_doc_ids}")
        
        return DeleteResponse(
            success=True,
            message=f"Document deleted from hash database. Vector deletion requires vector DB with delete support.",
            deleted_doc_ids=deleted_doc_ids
        )
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/status", response_model=DocumentStatusResponse)
async def get_document_status():
    """
    Get status of all documents in the system
    """
    try:
        hash_manager = get_hash_manager()
        
        # Get all file paths
        file_paths = hash_manager.get_all_file_paths()
        
        # Get chunks for each file
        file_list = []
        total_chunks = 0
        
        for file_path in file_paths:
            chunks = hash_manager.get_chunks_for_file(file_path)
            file_info = {
                "file_path": file_path,
                "file_name": os.path.basename(file_path),
                "num_chunks": len(chunks),
                "last_modified": chunks[0].last_modified if chunks else None
            }
            file_list.append(file_info)
            total_chunks += len(chunks)
        
        return DocumentStatusResponse(
            total_files=len(file_paths),
            total_chunks=total_chunks,
            file_list=file_list
        )
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/{file_name}")
async def get_document_chunks(file_name: str):
    """
    Get all chunks for a specific file
    """
    try:
        hash_manager = get_hash_manager()
        
        # Find file by name
        file_path = None
        for fp in hash_manager.get_all_file_paths():
            if os.path.basename(fp) == file_name:
                file_path = fp
                break
        
        if not file_path:
            raise HTTPException(status_code=404, detail=f"File not found: {file_name}")
        
        chunks = hash_manager.get_chunks_for_file(file_path)
        
        return {
            "file_name": file_name,
            "file_path": file_path,
            "num_chunks": len(chunks),
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "page_number": chunk.page_number,
                    "content_hash": chunk.content_hash,
                    "last_modified": chunk.last_modified
                }
                for chunk in chunks
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get chunks failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rebuild")
async def rebuild_vector_db(background_tasks: BackgroundTasks):
    """
    Force complete rebuild of vector database
    Deletes existing DB and rebuilds from scratch
    """
    def run_rebuild():
        try:
            # Delete existing vector DB
            if os.path.exists(VECTOR_DB_PATH):
                import shutil
                shutil.rmtree(VECTOR_DB_PATH)
                logger.info(f"Deleted existing vector DB at {VECTOR_DB_PATH}")
            
            # Load documents
            docs = load_pdfs(DATA_PATH, use_hi_res=True, convert_tables=True)
            
            # Create new vector DB
            embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
            vector_db = FAISS.from_documents(docs, embeddings)
            vector_db.save_local(VECTOR_DB_PATH)
            
            # Rebuild hash database
            hash_manager = get_hash_manager()
            hash_manager.hashes.clear()
            
            for doc in docs:
                doc_id = f"{doc.metadata.get('source', 'unknown')}_{doc.metadata.get('chunk_id', 'unknown')}"
                hash_manager.register_document(
                    doc_id=doc_id,
                    content=doc.page_content,
                    file_path=doc.metadata.get('source', ''),
                    chunk_id=doc.metadata.get('chunk_id'),
                    page_number=doc.metadata.get('page'),
                    metadata=doc.metadata
                )
            
            logger.info("Vector database rebuild completed")
        except Exception as e:
            logger.error(f"Rebuild failed: {e}")
    
    background_tasks.add_task(run_rebuild)
    
    return JSONResponse(
        content={
            "success": True,
            "message": "Vector database rebuild started in background"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
