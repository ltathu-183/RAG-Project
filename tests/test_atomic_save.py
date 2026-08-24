import pytest
import os
from unittest.mock import Mock

from app.services.vector_service import VectorService


@pytest.mark.asyncio
async def test_pointer_file_survives_interrupt(tmp_path):
    vs = VectorService(db_path=str(tmp_path / "vector_db"))

    fake_db = Mock()
    fake_db.save_local = Mock()

    vs.vector_db = fake_db
    vs._dirty = True
    vs._snapshot_counter = 1

    await vs._atomic_save()

    ptr = os.path.join(vs.db_path, "current_version.txt")

    assert os.path.exists(ptr)

    with open(ptr) as f:
        assert f.read().strip() == "2"