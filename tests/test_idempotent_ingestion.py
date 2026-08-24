import pytest

from app.services.document_service import DocumentService
from app.services.vector_service import VectorService
from langchain_core.embeddings import FakeEmbeddings


@pytest.mark.asyncio
async def test_duplicate_upload_does_not_increase_chunks(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    sample_file = data_dir / "sample.txt"
    sample_file.write_text(
        "Revenue increased to $100 million.",
        encoding="utf-8"
    )

    ds = DocumentService(data_path=str(data_dir))
    vs = VectorService(db_path=str(tmp_path / "vector_db"), embeddings=FakeEmbeddings(size=8))

    docs1 = [
        doc async for doc in ds.process_single_file_stream("sample.txt")
    ]

    docs2 = [
        doc async for doc in ds.process_single_file_stream("sample.txt")
    ]

    added1 = await vs.add_documents(docs1)
    added2 = await vs.add_documents(docs2)

    assert added1 > 0
    assert added2 == 0
