import hashlib
import os
import uuid
from typing import Annotated, List

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import WithJsonSchema

from app.api.deps import get_document_service, get_queue_manager
from app.core.config import settings
from app.core.queue_manager import QueueManager
from app.governance.audit import AuditLogger
from app.services.document_service import DocumentService

router = APIRouter()
SwaggerUploadFile = Annotated[UploadFile, WithJsonSchema({"type": "string", "format": "binary"})]


@router.get("/")
async def list_documents(document_service: DocumentService = Depends(get_document_service)):
    documents = await document_service.list_documents()
    return {"total": len(documents), "documents": documents}


@router.post("/upload")
async def upload_documents(files: List[SwaggerUploadFile] = File(...), queue_manager: QueueManager = Depends(get_queue_manager), document_service: DocumentService = Depends(get_document_service)):
    allowed = (".pdf", ".txt", ".xlsx", ".csv", ".html")
    saved, duplicates = [], []
    audit = AuditLogger(settings.AUDIT_LOG_PATH)
    for file in files:
        filename = os.path.basename(file.filename or "")
        if not filename or not filename.lower().endswith(allowed):
            raise HTTPException(400, f"Unsupported file type: {filename}")
        content = await file.read()
        if not content:
            raise HTTPException(400, f"Empty document: {filename}")
        content_hash = hashlib.sha256(content).hexdigest()
        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, content_hash))
        prior = document_service.metadata.find_indexed_by_hash(content_hash)
        if prior:
            duplicates.append({"filename": filename, "document_id": prior.get("document_id")})
            audit.emit("ingestion", document_id=prior.get("document_id"), content_hash=content_hash, status="duplicate")
            continue
        path = os.path.join(document_service.data_path, filename)
        async with aiofiles.open(path, "wb") as buffer:
            await buffer.write(content)
        document_service.metadata.register_document(filename, document_id, content_hash, source=filename)
        saved.append(filename)
        audit.emit("ingestion", document_id=document_id, content_hash=content_hash, status="uploaded")
    added = await queue_manager.add_files(saved)
    return {"message": f"Uploaded {len(saved)} file(s); queued {len(added)}.", "queued": added, "duplicates": duplicates}
