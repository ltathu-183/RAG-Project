import pytest
from app.core.queue_manager import QueueManager

@pytest.mark.asyncio
async def test_orphan_recovery_after_crash(tmp_path):
    qm = QueueManager(queue_file=str(tmp_path / "queue.json"))
    # Giả lập crash: file kẹt trong processing
    await qm.add_files(["test.pdf"])
    await qm.pop_file()  # Chuyển sang processing
    # Simulate crash & restart
    await qm.recover_orphaned_tasks()
    stats = await qm.get_stats()
    assert stats["processing"] == 0
    assert stats["pending"] == 1  # Đã được đẩy về pending