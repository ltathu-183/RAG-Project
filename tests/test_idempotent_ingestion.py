import pytest
from app.services.document_service import DocumentService
from app.services.vector_service import VectorService

@pytest.mark.asyncio
async def test_duplicate_upload_does_not_increase_chunks(tmp_path):
    ds = DocumentService(data_path=str(tmp_path / "data"))
    vs = VectorService(db_path=str(tmp_path / "vector_db"))
    # Giả lập upload cùng file 2 lần
    docs1 = await ds.process_single_file_stream("sample.txt")
    docs2 = await ds.process_single_file_stream("sample.txt")
    added1 = await vs.add_documents(list(docs1))
    added2 = await vs.add_documents(list(docs2))
    assert added1 > 0
    assert added2 == 0  # Idempotent: lần 2 không thêm chunk mới