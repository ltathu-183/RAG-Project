import asyncio
import glob
import json
import os
import shutil
from datetime import datetime, timezone
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings
from app.core.logger import logger
from app.core.metadata_db import MetadataStore
from app.governance.access import AccessScope, is_authorized

settings = get_settings()
MANIFEST = "manifest.json"


class IncompatibleIndexError(RuntimeError):
    pass


class VectorService:
    def __init__(self, embedding_model: str = None, db_path: str = None, embeddings=None, metadata_db_path: str = None):
        self.db_path = db_path or settings.VECTOR_DB_PATH
        self.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        default_metadata = (os.path.join(os.path.dirname(db_path), "metadata.db")
                            if db_path is not None else f"{settings.METADATA_PATH}/metadata.db")
        self.metadata = MetadataStore(metadata_db_path or default_metadata)
        self._write_lock = asyncio.Lock()
        self._dirty = False
        self._save_task = None
        os.makedirs(self.db_path, exist_ok=True)
        self._snapshot_counter = self._load_latest_version()
        self.embeddings = embeddings
        self.vector_db: Optional[FAISS] = None
        self._initialized = False

    def _get_embeddings(self):
        if self.embeddings is None:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={"device": settings.EMBEDDING_DEVICE},
                encode_kwargs={"normalize_embeddings": True, "batch_size": settings.EMBEDDING_BATCH_SIZE},
            )
        return self.embeddings

    def _load_latest_version(self) -> int:
        values = []
        for path in glob.glob(f"{self.db_path}_v*"):
            suffix = path.rsplit("_v", 1)[-1]
            if suffix.isdigit():
                values.append(int(suffix))
        return max(values, default=0)

    def _manifest(self) -> dict:
        index = getattr(self.vector_db, "index", None)
        store = getattr(self.vector_db, "docstore", None)
        docs = getattr(store, "_dict", {}) if store else {}
        if not isinstance(docs, dict):
            docs = {}
        dimension = getattr(index, "d", None)
        chunk_count = getattr(index, "ntotal", len(docs))
        dimension = dimension if isinstance(dimension, int) else None
        chunk_count = chunk_count if isinstance(chunk_count, int) else len(docs)
        return {
            "schema_version": 1,
            "index_version": self._snapshot_counter,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": self.embedding_model,
            "embedding_dimension": dimension,
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "index_type": type(index).__name__ if index is not None else "unknown",
            "chunk_count": chunk_count,
            "document_count": len({d.metadata.get("document_id") or d.metadata.get("source") for d in docs.values()}),
        }

    async def initialize(self, docs: List[Document]):
        if not docs:
            return
        loop = asyncio.get_running_loop()
        self.vector_db = await loop.run_in_executor(None, FAISS.from_documents, docs, self._get_embeddings())
        for doc in docs:
            if doc_id := doc.metadata.get("doc_id"):
                self.metadata.record_chunk(doc_id, doc.metadata.get("source", ""), doc.metadata.get("content_hash", ""))
        self._initialized = True
        self._dirty = True
        self._schedule_save()

    async def add_documents(self, docs: List[Document]) -> int:
        if not docs:
            return 0
        async with self._write_lock:
            new = [d for d in docs if d.metadata.get("doc_id") and not self.metadata.is_chunk_indexed(d.metadata["doc_id"])]
            if not new:
                return 0
            if not self._initialized:
                await self.initialize(new)
                return len(new)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.vector_db.add_documents, new)
            for doc in new:
                self.metadata.record_chunk(doc.metadata["doc_id"], doc.metadata.get("source", ""), doc.metadata.get("content_hash", ""))
            self._dirty = True
            self._schedule_save()
            return len(new)

    def _schedule_save(self, delay: float = 30.0):
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
        self._save_task = asyncio.create_task(self._debounced_save(delay))

    async def _debounced_save(self, delay: float):
        await asyncio.sleep(delay)
        if self._dirty:
            await self._atomic_save()

    async def _atomic_save(self):
        async with self._write_lock:
            if not self._dirty or not self.vector_db:
                return
            self._snapshot_counter += 1
            final_path = f"{self.db_path}_v{self._snapshot_counter}"
            staging = f"{final_path}.staging"
            if os.path.exists(staging):
                shutil.rmtree(staging)
            os.makedirs(staging)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.vector_db.save_local, staging)
            manifest = self._manifest()
            with open(os.path.join(staging, MANIFEST), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staging, final_path)
            pointer = os.path.join(self.db_path, "current_version.txt")
            tmp = f"{pointer}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(str(self._snapshot_counter))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, pointer)
            versions = sorted((int(p.rsplit("_v", 1)[-1]), p) for p in glob.glob(f"{self.db_path}_v*") if p.rsplit("_v", 1)[-1].isdigit())
            for _, old in versions[:-2]:
                shutil.rmtree(old, ignore_errors=True)
            self._dirty = False
            logger.info("Snapshot v%s saved", self._snapshot_counter)

    def _validate_manifest(self, path: str) -> dict:
        manifest_path = os.path.join(path, MANIFEST)
        if not os.path.isfile(manifest_path):
            raise IncompatibleIndexError(f"Snapshot lacks {MANIFEST}: {path}")
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("embedding_model") != self.embedding_model:
            raise IncompatibleIndexError(
                f"Snapshot embedding model {manifest.get('embedding_model')!r} != configured {self.embedding_model!r}"
            )
        return manifest

    async def load_local(self) -> bool:
        pointer = os.path.join(self.db_path, "current_version.txt")
        candidates = []
        if os.path.isfile(pointer):
            with open(pointer, encoding="utf-8") as handle:
                selected = handle.read().strip()
            if selected.isdigit():
                candidates.append(int(selected))
        candidates.extend(v for v in range(self._load_latest_version(), 0, -1) if v not in candidates)
        incompatible = None
        for version in candidates:
            target = f"{self.db_path}_v{version}"
            if not all(os.path.isfile(os.path.join(target, name)) for name in ("index.faiss", "index.pkl", MANIFEST)):
                continue
            try:
                self._validate_manifest(target)
                loop = asyncio.get_running_loop()
                self.vector_db = await loop.run_in_executor(None, lambda: FAISS.load_local(target, self._get_embeddings(), allow_dangerous_deserialization=True))
                self._initialized = True
                self._snapshot_counter = version
                return True
            except IncompatibleIndexError as exc:
                incompatible = exc
        if incompatible:
            raise incompatible
        return False

    async def search_with_scores(self, query: str, top_k: int = 3, score_threshold: float = 0.75, scope: AccessScope | None = None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not 1 <= top_k <= settings.MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {settings.MAX_TOP_K}")
        if not self.is_ready():
            return []
        loop = asyncio.get_running_loop()
        fetch_k = max(top_k * 5, top_k)
        results = await loop.run_in_executor(None, self.vector_db.similarity_search_with_score, query.strip(), fetch_k)
        deleted = set(self.metadata.get_deleted_ids())
        filtered = []
        for doc, distance in results:
            if doc.metadata.get("doc_id") in deleted or not is_authorized(doc.metadata, scope):
                continue
            if float(distance) <= score_threshold:
                filtered.append((doc, float(distance)))
            if len(filtered) == top_k:
                break
        return filtered

    async def search(self, query: str, top_k: int = 3, score_threshold: float = 0.75, scope: AccessScope | None = None):
        return [doc for doc, _ in await self.search_with_scores(query, top_k, score_threshold, scope)]

    async def flush(self):
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
            try:
                await self._save_task
            except asyncio.CancelledError:
                pass
        if self._dirty:
            await self._atomic_save()

    def is_ready(self):
        return self._initialized and self.vector_db is not None
