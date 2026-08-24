import json
import time
import pytest
from app.core.queue_manager import QueueManager


@pytest.mark.asyncio
async def test_duplicate_jobs_are_prevented_across_states(tmp_path):
    queue = QueueManager(str(tmp_path / "queue.json"))
    assert await queue.add_files(["a.txt", "a.txt"]) == ["a.txt"]
    assert await queue.pop_file() == "a.txt"
    assert await queue.add_files(["a.txt"]) == []


@pytest.mark.asyncio
async def test_retry_then_poison_document(tmp_path):
    queue = QueueManager(str(tmp_path / "queue.json"))
    await queue.add_files(["bad.txt"]); await queue.pop_file()
    await queue.mark_failed("bad.txt", "parse failed", max_retries=2, base_delay_min=1)
    state = json.loads((tmp_path / "queue.json").read_text())
    state["retry_queue"]["bad.txt"]["next_retry_at"] = time.time() - 1
    (tmp_path / "queue.json").write_text(json.dumps(state))
    assert await queue.pop_file() == "bad.txt"
    await queue.mark_failed("bad.txt", "parse failed", max_retries=2, base_delay_min=1)
    stats = await queue.get_stats()
    assert stats["failed"] == 1 and stats["delayed_retry"] == 0
    assert await queue.add_files(["bad.txt"]) == []
    assert await queue.retry_failed("bad.txt")


@pytest.mark.asyncio
async def test_recovery_does_not_duplicate_pending_job(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"pending": ["a.txt"], "processing": {"a.txt": {}}, "failed": [], "retry_queue": {}}))
    queue = QueueManager(str(path)); await queue.recover_orphaned_tasks()
    state = json.loads(path.read_text())
    assert state["pending"] == ["a.txt"] and state["processing"] == {}
