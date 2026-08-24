import asyncio
from typing import List
from langchain_core.documents import Document
from app.core.logger import logger
from app.core.config import settings

class DocumentWorker:
    def __init__(self, queue_manager, document_service, vector_service):
        self.queue_manager = queue_manager
        self.document_service = document_service
        self.vector_service = vector_service
        self._running = False
        self._tasks = []
        self._metrics = {"processed": 0, "skipped": 0, "errors": 0, "chunks_indexed": 0}

    async def start(self):
        if self._running: return
        self._running = True
        logger.info(f"Starting {settings.WORKER_MAX_CONCURRENCY} workers...")
        self._tasks = [asyncio.create_task(self._loop(i)) for i in range(settings.WORKER_MAX_CONCURRENCY)]
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _loop(self, worker_id: int):
        logger.info(f"Worker {worker_id} started")
        batch: List[Document] = []
        BATCH = 100
        filename = None  # Fix: initialize before try block to avoid UnboundLocalError
        while self._running:
            try:
                filename = await self.queue_manager.pop_file()
                if not filename:
                    await self.queue_manager.wait_for_item(timeout=15.0)
                    continue
                logger.info(f"[W{worker_id}] Processing: {filename}")
                self.document_service.metadata.upsert_document(filename, "processing")
                document_chunks = 0
                async for doc in self.document_service.process_single_file_stream(filename):
                    document_chunks += 1
                    batch.append(doc)
                    if len(batch) >= BATCH:
                        added = await self.vector_service.add_documents(batch)
                        self._metrics["chunks_indexed"] += added
                        batch.clear()
                if document_chunks == 0:
                    raise ValueError("document produced no indexable text")
                if batch:
                    added = await self.vector_service.add_documents(batch)
                    self._metrics["chunks_indexed"] += added
                    batch.clear()
                self.document_service.metadata.upsert_document(filename, "indexed")
                await self.queue_manager.mark_completed(filename)
                self._metrics["processed"] += 1
            except asyncio.CancelledError:
                if batch: await self.vector_service.add_documents(batch)
                await self.vector_service.flush()
                logger.info(f"Worker {worker_id} drained & stopped")
                break
            except Exception as e:
                logger.exception(f"[W{worker_id}] Error: {e}")
                self._metrics["errors"] += 1
                if filename:
                    # Fix: always track failed files properly + mark_failed to prevent infinite retry loops
                    self.document_service.metadata.upsert_document(filename, "failed", str(e))
                    await self.queue_manager.mark_failed(
                        filename, str(e), max_retries=settings.MAX_RETRIES,
                        base_delay_min=settings.RETRY_BASE_DELAY_MIN,
                    )
                batch.clear()
                await asyncio.sleep(min(settings.WORKER_INTERVAL_SECONDS, 30))

    async def stop(self):
        logger.info("Stopping workers...")
        self._running = False
        for t in self._tasks: t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.vector_service.flush()
        logger.info(f"Final metrics: {self._metrics}")
