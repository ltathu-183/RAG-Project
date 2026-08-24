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
            loaded = json.loads(content) if content else {}
            defaults = {"pending": [], "processing": {}, "failed": [], "retry_queue": {}}
            defaults.update(loaded)
            return defaults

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
                if fn not in queue["pending"] and fn not in queue.get("retry_queue", {}):
                    queue["pending"].append(fn)
                queue["processing"].pop(fn, None)
            await self._save_atomic(queue)

    async def add_files(self, filenames: List[str]) -> List[str]:
        async with self._lock:
            queue = await self._load_queue()
            active = set(queue["pending"]) | set(queue["processing"]) | set(queue.get("retry_queue", {}))
            failed_names = {item.get("filename") for item in queue.get("failed", [])}
            added = []
            for filename in filenames:
                if filename not in active and filename not in failed_names and filename not in added:
                    added.append(filename)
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
                    if fn not in queue["pending"] and fn not in queue["processing"]:
                        queue["pending"].append(fn)

            if not queue["pending"]:
                return None

            fn = queue["pending"].pop(0)
            retry_info = queue.get("retry_queue", {}).pop(fn, {})
            queue["processing"][fn] = {"started_at": now, "attempts": retry_info.get("attempts", 0)}
            await self._save_atomic(queue)
            return fn

    async def retry_failed(self, filename: str) -> bool:
        """Explicitly requeue a poison document after an operator intervention."""
        async with self._lock:
            queue = await self._load_queue()
            matches = [x for x in queue["failed"] if x.get("filename") == filename]
            if not matches or filename in queue["pending"] or filename in queue["processing"]:
                return False
            queue["failed"] = [x for x in queue["failed"] if x.get("filename") != filename]
            queue["pending"].append(filename)
            await self._save_atomic(queue)
            self._wake_up.release()
            return True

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
            processing_info = queue["processing"].pop(filename, {})
            info = queue.get("retry_queue", {}).pop(filename, {"attempts": processing_info.get("attempts", 0)})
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
