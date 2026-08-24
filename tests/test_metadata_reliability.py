import sqlite3
from app.core.metadata_db import MetadataStore


def test_wal_and_content_hash_deduplication(tmp_path):
    path = tmp_path / "metadata.db"; store = MetadataStore(str(path))
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert store.register_document("a.txt", "doc-a", "same-hash")
    store.upsert_document("a.txt", "indexed")
    assert not store.register_document("b.txt", "doc-b", "same-hash")


def test_document_acl_round_trip(tmp_path):
    store = MetadataStore(str(tmp_path / "metadata.db"))
    store.register_document("a.txt", "doc-a", "hash", owner="alice", roles=["risk"], groups=["review"], classification="confidential")
    row = store.get_document("a.txt")
    assert row["roles"] == ["risk"] and row["groups"] == ["review"]
    assert row["owner"] == "alice" and row["classification"] == "confidential"
