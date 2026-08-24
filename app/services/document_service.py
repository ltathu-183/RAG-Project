import os
import asyncio
import hashlib
from typing import AsyncGenerator, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import aiofiles
from app.core.logger import logger
from app.core.config import settings
from app.core.metadata_db import MetadataStore
from app.services.docling_parser import get_parser


# ── Section-boundary separators for financial docs ───────────────────────────
# Tried in order; RecursiveCharacterTextSplitter stops at the first that fits.
FINANCIAL_SEPARATORS = [
    # SEC section headings
    r"\nItem ", r"\nPART ",
    # Common financial statement headers
    r"\nCONSOLIDATED ", r"\nCONDENSED ",
    # Double blank lines
    r"\n\n",
    # Single newline, then word boundary
    r"\n", " ", "",
]


class DocumentService:
    def __init__(self, data_path: str = None, metadata_db_path: str = None, ocr_mode: str = "False"):
        self.data_path = data_path or settings.DATA_PATH
        os.makedirs(self.data_path, exist_ok=True)
        self.ocr_mode = ocr_mode
        default_metadata = (os.path.join(os.path.dirname(data_path), "metadata.db")
                            if data_path is not None else f"{settings.METADATA_PATH}/metadata.db")
        self.metadata = MetadataStore(db_path=metadata_db_path or default_metadata)
        # Section-aware splitter for financial documents
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=FINANCIAL_SEPARATORS,
        )

    # ── Hashing ───────────────────────────────────────────────────────────────

    def _compute_file_hash_sync(self, file_path: str) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                h.update(chunk)
        return h.hexdigest()

    # ── Main ingestion entry-point ────────────────────────────────────────────

    async def process_single_file_stream(
        self, filename: str
    ) -> AsyncGenerator[Document, None]:
        """
        Stream LangChain Document chunks for a single file.

        Uses DoclingFinancialParser when available (table-aware, section-aware,
        financial metadata extraction). Falls back to pypdf for plain text
        extraction when Docling is not installed or fails.
        """
        file_path = os.path.join(self.data_path, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)

        logger.info(f"Streaming: {filename}")
        loop = asyncio.get_running_loop()
        file_hash = await loop.run_in_executor(
            None, self._compute_file_hash_sync, file_path
        )
        document_meta = self.metadata.get_document(filename) or {}

        if filename.lower().endswith(".pdf"):
            async for chunk in self._process_pdf(file_path, filename, file_hash, loop):
                chunk.metadata.update({k: document_meta[k] for k in
                    ("document_id", "owner", "roles", "groups", "classification", "source")
                    if document_meta.get(k) is not None})
                yield chunk
        else:
            async for chunk in self._process_text(file_path, filename, file_hash):
                chunk.metadata.update({k: document_meta[k] for k in
                    ("document_id", "owner", "roles", "groups", "classification", "source")
                    if document_meta.get(k) is not None})
                yield chunk

    # ── PDF processing ────────────────────────────────────────────────────────

    async def _process_pdf(
        self,
        file_path: str,
        filename: str,
        file_hash: str,
        loop: asyncio.AbstractEventLoop,
    ) -> AsyncGenerator[Document, None]:
        """Try Docling first, fall back to pypdf."""

        # ── Docling path ──
        docling_result = await loop.run_in_executor(
            None, self._try_docling_parse, file_path, filename
        )

        if docling_result is not None:
            async for chunk in self._chunks_from_docling(
                docling_result, filename, file_hash
            ):
                yield chunk
            return

        # ── pypdf fallback ──
        logger.warning(
            f"{filename}: Docling unavailable or failed — falling back to pypdf. "
            "Tables will not be extracted."
        )
        async for chunk in self._chunks_from_pypdf(file_path, filename, file_hash):
            yield chunk

    def _try_docling_parse(self, file_path: str, filename: str):
        try:
            from app.services.docling_parser import (
                get_parser,
                DOCLING_AVAILABLE,
            )

            if not DOCLING_AVAILABLE:
                return None
            parser = get_parser(
                ocr_mode=self.ocr_mode
            )

            result = parser.parse_file(
                file_path=file_path,
                ocr_mode=self.ocr_mode,
            )

            if result is None:
                return None

            fin_meta = parser.detect_financial_metadata(
                result.get("text", ""),
                filename,
            )

            result["financial_metadata"] = fin_meta

            return result

        except Exception as e:
            logger.exception(
                f"Docling parse failed for {filename}: {e}"
            )
            return None

    async def _chunks_from_docling(
        self,
        docling_result: dict,
        filename: str,
        file_hash: str,
    ) -> AsyncGenerator[Document, None]:
        """
        Yield chunks from a successful Docling parse.

        Produces two kinds of chunks:
        1. Text chunks — section-aware prose
        2. Table chunks — one chunk per extracted table
        """
        fin_meta = docling_result.get("financial_metadata")
        base_meta = fin_meta.to_dict() if fin_meta else {}
        base_meta["source"] = filename

        # ── Text chunks ──
        full_text = docling_result.get("text", "")
        if full_text.strip():
            doc = Document(
                page_content=full_text,
                metadata={**base_meta, "chunk_type": "text"},
            )
            for chunk in self.splitter.split_documents([doc]):
                chunk.metadata["doc_id"] = hashlib.sha256(
                    f"{file_hash}:{chunk.page_content}".encode()
                ).hexdigest()
                yield chunk

        # ── Table chunks — one per table, embedded as markdown ──
        for t_idx, table in enumerate(docling_result.get("tables", [])):
            md = table.get("markdown") or table.get("html") or ""
            if not md.strip():
                continue
            table_text = f"[Table {t_idx + 1} from {filename}]\n{md}"
            meta = {
                **base_meta,
                "chunk_type": "table",
                "table_index": t_idx,
            }
            chunk = Document(page_content=table_text, metadata=meta)
            chunk.metadata["doc_id"] = hashlib.sha256(
                f"{file_hash}:table:{t_idx}:{md}".encode()
            ).hexdigest()
            yield chunk

    async def _chunks_from_pypdf(
        self,
        file_path: str,
        filename: str,
        file_hash: str,
    ) -> AsyncGenerator[Document, None]:
        """Page-by-page pypdf extraction (original behaviour)."""
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text or not text.strip():
                continue
            doc = Document(
                page_content=text.strip(),
                metadata={
                    "source": filename,
                    "page": page_idx,
                    "chunk_type": "text",
                },
            )
            for chunk in self.splitter.split_documents([doc]):
                chunk.metadata["doc_id"] = hashlib.sha256(
                    f"{file_hash}:{chunk.page_content}".encode()
                ).hexdigest()
                yield chunk

    # ── Plain-text processing ─────────────────────────────────────────────────

    async def _process_text(
        self,
        file_path: str,
        filename: str,
        file_hash: str,
    ) -> AsyncGenerator[Document, None]:
        """Stream plain text files in 1 MB parts."""
        async with aiofiles.open(file_path, "r", encoding="utf-8") as f:
            part_idx = 0
            while chunk_text := await f.read(1024 * 1024):
                doc = Document(
                    page_content=chunk_text,
                    metadata={
                        "source": filename,
                        "part": part_idx,
                        "chunk_type": "text",
                    },
                )
                for chunk in self.splitter.split_documents([doc]):
                    chunk.metadata["doc_id"] = hashlib.sha256(
                        f"{file_hash}:{chunk.page_content}".encode()
                    ).hexdigest()
                    yield chunk
                part_idx += 1

    # ── Listing ───────────────────────────────────────────────────────────────

    async def list_documents(self) -> list[str]:
        if not os.path.exists(self.data_path):
            return []
        allowed = (".pdf", ".txt", ".xlsx", ".csv", ".html")
        return [f for f in os.listdir(self.data_path) if f.lower().endswith(allowed)]
