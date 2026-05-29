import os
import asyncio
import hashlib
from typing import AsyncGenerator
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import aiofiles
from app.core.logger import logger
from app.core.config import settings
from app.core.metadata_db import MetadataStore

class DocumentService:
    def __init__(self, data_path: str = None, metadata_db_path: str = None):
        self.data_path = data_path or settings.DATA_PATH
        os.makedirs(self.data_path, exist_ok=True)
        self.metadata = MetadataStore(db_path=metadata_db_path or f"{settings.METADATA_PATH}/metadata.db")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )

    def _compute_file_hash_sync(self, file_path: str) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192): h.update(chunk)
        return h.hexdigest()

    async def process_single_file_stream(self, filename: str) -> AsyncGenerator[Document, None]:
        file_path = os.path.join(self.data_path, filename)
        if not os.path.exists(file_path): raise FileNotFoundError(file_path)
        logger.info(f"Streaming: {filename}")
        loop = asyncio.get_running_loop()
        file_hash = await loop.run_in_executor(None, self._compute_file_hash_sync, file_path)

        if filename.lower().endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    doc = Document(page_content=text.strip(), metadata={"source": filename, "page": page_idx})
                    for chunk in self.splitter.split_documents([doc]):
                        chunk.metadata["doc_id"] = hashlib.sha256(f"{file_hash}:{chunk.page_content}".encode()).hexdigest()
                        yield chunk
        else:
            async with aiofiles.open(file_path, "r", encoding="utf-8") as f:
                part_idx = 0
                while chunk_text := await f.read(1024 * 1024):
                    doc = Document(page_content=chunk_text, metadata={"source": filename, "part": part_idx})
                    for chunk in self.splitter.split_documents([doc]):
                        chunk.metadata["doc_id"] = hashlib.sha256(f"{file_hash}:{chunk.page_content}".encode()).hexdigest()
                        yield chunk
                    part_idx += 1

    async def list_documents(self) -> list[str]:
        if not os.path.exists(self.data_path): return []
        return [f for f in os.listdir(self.data_path) if f.lower().endswith((".pdf", ".txt"))]