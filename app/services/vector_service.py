import asyncio, os, glob, shutil
from typing import List, Optional, Tuple
from langchain_core.documents import Document 
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from app.core.logger import logger
from app.core.config import get_settings
from app.core.metadata_db import MetadataStore

settings = get_settings()

class VectorService:
    def __init__(self, embedding_model: str = None, db_path: str = None):
        self.db_path = db_path or settings.VECTOR_DB_PATH
        self.metadata = MetadataStore(db_path=f"{settings.METADATA_PATH}/metadata.db")
        self._write_lock = asyncio.Lock()
        self._dirty = False
        self._save_task = None
        self._snapshot_counter = self._load_latest_version()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model or settings.EMBEDDING_MODEL,
            model_kwargs={"device": settings.EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32}
        )
        self.vector_db: Optional[FAISS] = None
        self._initialized = False
        os.makedirs(self.db_path, exist_ok=True)

    def _load_latest_version(self) -> int:
        vers = glob.glob(f"{self.db_path}_v*")
        if not vers: return 0
        nums = [int(v.split("_v")[-1]) for v in vers if v.split("_v")[-1].isdigit()]
        return max(nums) if nums else 0

    async def initialize(self, docs: List[Document]):
        if not docs: return
        loop = asyncio.get_running_loop()
        self.vector_db = await loop.run_in_executor(None, FAISS.from_documents, docs, self.embeddings)
        for d in docs:
            if doc_id := d.metadata.get("doc_id"): self.metadata.record_chunk(doc_id, d.metadata.get("source",""), "")
        self._initialized = True

    async def add_documents(self, docs: List[Document]) -> int:
        if not docs: return 0
        async with self._write_lock:
            if not self._initialized:
                await self.initialize(docs); return len(docs)
            new = [d for d in docs if not self.metadata.is_chunk_indexed(d.metadata.get("doc_id",""))]
            if not new: return 0
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.vector_db.add_documents, new)
            for d in new:
                if doc_id := d.metadata.get("doc_id"): self.metadata.record_chunk(doc_id, d.metadata.get("source",""), "")
            self._dirty = True; self._schedule_save()
            return len(new)

    def _schedule_save(self, delay=30.0):
        if self._save_task and not self._save_task.done(): self._save_task.cancel()
        self._save_task = asyncio.create_task(self._debounced_save(delay))

    async def _debounced_save(self, delay):
        await asyncio.sleep(delay)
        if self._dirty: await self._atomic_save()

    async def _atomic_save(self):
        async with self._write_lock:
            if not self._dirty or not self.vector_db: return
            self._snapshot_counter += 1
            vp = f"{self.db_path}_v{self._snapshot_counter}"
            pf = os.path.join(self.db_path, "current_version.txt")
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.vector_db.save_local, vp)
            tmp = f"{pf}.tmp"
            with open(tmp, "w") as f: f.write(str(self._snapshot_counter))
            os.replace(tmp, pf)
            for v in range(1, self._snapshot_counter-1):
                old = f"{self.db_path}_v{v}"
                if os.path.exists(old): shutil.rmtree(old, ignore_errors=True)
            self._dirty = False
            logger.info(f"Snapshot v{self._snapshot_counter} saved")

    async def load_local(self) -> bool:
        pf = os.path.join(self.db_path, "current_version.txt")
        ver = "0"
        if os.path.exists(pf):
            with open(pf) as f: ver = f.read().strip()
        tgt = f"{self.db_path}_v{ver}" if ver != "0" else self.db_path
        if not os.path.exists(os.path.join(tgt, "index.faiss")): return False
        loop = asyncio.get_running_loop()
        self.vector_db = await loop.run_in_executor(None, lambda: FAISS.load_local(tgt, self.embeddings, allow_dangerous_deserialization=True))
        self._initialized = True
        return True

    async def search(self, query: str, top_k: int = 3, score_threshold: float = 0.75):
        if not self.vector_db or not self._initialized: 
            return []
        
        loop = asyncio.get_running_loop()
        
        results_with_scores = await loop.run_in_executor(
            None, 
            self.vector_db.similarity_search_with_score, 
            query, 
            top_k * 3
        )
        
        deleted = self.metadata.get_deleted_ids()
        
        filtered = []
        for doc, score in results_with_scores:
            if doc.metadata.get("doc_id") in deleted:
                continue
            if score <= score_threshold: 
                filtered.append(doc)                
            if len(filtered) >= top_k:
                break
                
        return filtered

    async def flush(self):
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
            try: await self._save_task
            except asyncio.CancelledError: pass
        if self._dirty: await self._atomic_save()

    def is_ready(self): return self._initialized and self.vector_db is not None