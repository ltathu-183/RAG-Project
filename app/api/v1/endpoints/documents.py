import os
import aiofiles
from typing import List, Annotated
from pydantic import WithJsonSchema
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from app.api.deps import get_document_service, get_queue_manager
from app.services.document_service import DocumentService
from app.core.queue_manager import QueueManager
from app.core.logger import logger

router = APIRouter()

SwaggerUploadFile = Annotated[UploadFile, WithJsonSchema({"type": "string", "format": "binary"})]

@router.get("/")
async def list_documents(document_service: DocumentService = Depends(get_document_service)):
    return {"total": len(await document_service.list_documents()), "documents": await document_service.list_documents()}

@router.post("/upload")
async def upload_documents(
    files: List[SwaggerUploadFile] = File(..., description="Chọn nhiều file PDF/TXT"),
    queue_manager: QueueManager = Depends(get_queue_manager),
    document_service: DocumentService = Depends(get_document_service)
):
    allowed = (".pdf", ".txt")
    saved = []
    for file in files:
        if not file.filename.lower().endswith(allowed):
            raise HTTPException(400, f"Tệp {file.filename} không hỗ trợ. Chỉ nhận .pdf/.txt")
        path = os.path.join(document_service.data_path, file.filename)
        with open(path, "wb") as buf:
            buf.write(await file.read())
        saved.append(file.filename)
        document_service.metadata.upsert_document(file.filename, "uploaded")
    
    added = await queue_manager.add_files(saved)
    return {"message": f"Đã upload {len(saved)} file. {len(added)} file vào queue.", "queued": added}