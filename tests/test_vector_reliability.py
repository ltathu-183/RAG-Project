import json
import pytest
from langchain_core.documents import Document

from app.governance.access import AccessScope
from app.services.vector_service import IncompatibleIndexError, VectorService


class FakeIndex:
    def __init__(self, results=None): self.results = results or []
    def similarity_search_with_score(self, query, k): return self.results[:k]


@pytest.mark.asyncio
async def test_empty_index_and_query_boundaries(tmp_path):
    service = VectorService(db_path=str(tmp_path / "vectors"), embeddings=object())
    assert await service.search("valid") == []
    with pytest.raises(ValueError): await service.search("   ")
    with pytest.raises(ValueError): await service.search("valid", top_k=0)
    with pytest.raises(ValueError): await service.search("valid", top_k=10_000)


@pytest.mark.asyncio
async def test_threshold_missing_metadata_and_authorization(tmp_path):
    service = VectorService(db_path=str(tmp_path / "vectors"), embeddings=object())
    public = Document(page_content="public", metadata={"doc_id": "p"})
    restricted = Document(page_content="secret", metadata={"doc_id": "r", "roles": ["risk"], "classification": "internal"})
    service.vector_db = FakeIndex([(restricted, 0.1), (public, 0.2)])
    service._initialized = True
    result = await service.search_with_scores("query", top_k=2, score_threshold=0.15, scope=AccessScope())
    assert result == []
    risk = AccessScope.build("u", ["risk"], [], 1)
    result = await service.search_with_scores("query", top_k=2, score_threshold=0.15, scope=risk)
    assert [doc.page_content for doc, _ in result] == ["secret"]


@pytest.mark.asyncio
async def test_incomplete_snapshot_is_skipped(tmp_path):
    root = tmp_path / "vectors"; root.mkdir(); (root / "current_version.txt").write_text("2")
    (tmp_path / "vectors_v2").mkdir()
    service = VectorService(db_path=str(root), embeddings=object())
    assert not await service.load_local()


@pytest.mark.asyncio
async def test_incompatible_embedding_manifest_is_rejected(tmp_path):
    root = tmp_path / "vectors"; root.mkdir(); (root / "current_version.txt").write_text("1")
    snapshot = tmp_path / "vectors_v1"; snapshot.mkdir()
    for name in ("index.faiss", "index.pkl"): (snapshot / name).write_bytes(b"placeholder")
    (snapshot / "manifest.json").write_text(json.dumps({"embedding_model": "different-model"}))
    service = VectorService(embedding_model="expected-model", db_path=str(root), embeddings=object())
    with pytest.raises(IncompatibleIndexError): await service.load_local()
