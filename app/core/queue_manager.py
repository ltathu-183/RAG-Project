import json
import os
import asyncio
import aiofiles
import time
from typing import List, Optional
from app.core.logger import logger


class QueueManager:
    def __init__(self, queue_file: str):
        self.queue_file = queue_file
        self._lock = asyncio.Lock()
        self._wake_up = asyncio.Semaphore(0)  
        self._ensure_queue_file()

    def _ensure_queue_file(self):
        if not os.path.exists(self.queue_file):
            os.makedirs(os.path.dirname(self.queue_file) or ".", exist_ok=True)
            with open(self.queue_file, "w", encoding="utf-8") as f:
                json.dump({"pending": [], "processing": {}, "failed": [], "retry_queue": {}}, f, indent=2)

    async def _load_queue(self) -> dict:
        if not os.path.exists(self.queue_file):
            return {"pending": [], "processing": {}, "failed": [], "retry_queue": {}}
        async with aiofiles.open(self.queue_file, "r", encoding="utf-8") as f:
            content = await f.read()
            return json.loads(content) if content else {}

    async def _save_atomic(self, data: dict):
        tmp = f"{self.queue_file}.tmp"
        async with aiofiles.open(tmp, "w", encoding="utf-8") as f:
            await f.write(json.dumps(data, indent=2, ensure_ascii=False))
        os.replace(tmp, self.queue_file)

    async def recover_orphaned_tasks(self):
        async with self._lock:
            queue = await self._load_queue()
            if not queue.get("processing"):
                return
            orphaned = list(queue["processing"].keys())
            logger.warning(f"Recovering {len(orphaned)} orphaned tasks from crash")
            for fn in orphaned:
                queue["pending"].append(fn)
                queue["processing"].pop(fn, None)
            await self._save_atomic(queue)

    async def add_files(self, filenames: List[str]) -> List[str]:
        async with self._lock:
            queue = await self._load_queue()
            added = [f for f in filenames if f not in queue["pending"] and f not in queue["processing"]]
            queue["pending"].extend(added)
            await self._save_atomic(queue)
            for _ in added:
                self._wake_up.release()
            return added

    async def pop_file(self) -> Optional[str]:
        async with self._lock:
            queue = await self._load_queue()
            now = time.time()

            for fn, info in list(queue.get("retry_queue", {}).items()):
                if info.get("next_retry_at", 0) <= now:
                    queue["pending"].append(fn)
                    del queue["retry_queue"][fn]

            if not queue["pending"]:
                return None

            fn = queue["pending"].pop(0)
            queue["processing"][fn] = {"started_at": now}
            await self._save_atomic(queue)
            return fn

    async def mark_completed(self, filename: str):
        async with self._lock:
            queue = await self._load_queue()
            queue["processing"].pop(filename, None)
            queue["retry_queue"].pop(filename, None)
            await self._save_atomic(queue)

    async def mark_failed(self, filename: str, error: str, max_retries: int = 3, base_delay_min: int = None):
        base_delay = base_delay_min or 5
        async with self._lock:
            queue = await self._load_queue()
            info = queue.get("retry_queue", {}).pop(filename, {"attempts": 0})
            attempts = info.get("attempts", 0) + 1

            if attempts < max_retries:
                delay = base_delay * (2 ** (attempts - 1))
                queue["retry_queue"][filename] = {
                    "attempts": attempts,
                    "next_retry_at": time.time() + (delay * 60),
                    "last_error": error
                }
                logger.warning(f"Retry {attempts}/{max_retries} for {filename} in {delay}m")
            else:
                queue["failed"].append({
                    "filename": filename, "error": error,
                    "attempts": attempts, "final_retry_at": time.time()
                })
                logger.error(f"Permanently failed: {filename}")
            await self._save_atomic(queue)

    async def get_stats(self) -> dict:
        queue = await self._load_queue()
        return {
            "pending": len(queue["pending"]),
            "processing": len(queue["processing"]),
            "failed": len(queue["failed"]),
            "delayed_retry": len(queue.get("retry_queue", {}))
        }

    async def wait_for_item(self, timeout: float = 30.0):
        try:
            await asyncio.wait_for(self._wake_up.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            pass