import os
import sqlite3
import time
from typing import List, Optional
from app.core.logger import logger


class MetadataStore:
    def __init__(self, db_path: str = "metadata.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    filename TEXT PRIMARY KEY,
                    document_id TEXT,
                    content_hash TEXT,
                    owner TEXT DEFAULT 'system',
                    roles TEXT DEFAULT '["public"]',
                    groups_json TEXT DEFAULT '[]',
                    classification TEXT DEFAULT 'public',
                    source TEXT,
                    status TEXT DEFAULT 'uploaded',
                    uploaded_at REAL,
                    processed_at REAL,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT,
                    content_hash TEXT,
                    indexed_at REAL,
                    deleted_at REAL,
                    FOREIGN KEY(filename) REFERENCES documents(filename)
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename);
                CREATE INDEX IF NOT EXISTS idx_chunks_deleted ON chunks(deleted_at);
            """)
            existing = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
            additions = {
                "document_id": "TEXT", "content_hash": "TEXT", "owner": "TEXT DEFAULT 'system'",
                "roles": "TEXT DEFAULT '[\"public\"]'", "groups_json": "TEXT DEFAULT '[]'",
                "classification": "TEXT DEFAULT 'public'", "source": "TEXT"
            }
            for column, sql_type in additions.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {column} {sql_type}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)")
        logger.info("✓ Metadata DB initialized (SQLite WAL)")

    def upsert_document(self, filename: str, status: str, error: str = None):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO documents (filename, status, uploaded_at, error)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    status=excluded.status,
                    error=excluded.error,
                    processed_at=CASE WHEN excluded.status='indexed' THEN ? ELSE processed_at END
            """, (filename, status, time.time(), error, time.time()))

    def register_document(self, filename: str, document_id: str, content_hash: str,
                          owner: str = "system", roles: Optional[List[str]] = None,
                          groups: Optional[List[str]] = None, classification: str = "public",
                          source: Optional[str] = None) -> bool:
        """Register provenance and return False when the bytes were already indexed."""
        import json
        with self._get_conn() as conn:
            duplicate = conn.execute(
                "SELECT 1 FROM documents WHERE content_hash=? AND status='indexed' LIMIT 1", (content_hash,)
            ).fetchone()
            conn.execute("""
                INSERT INTO documents
                    (filename, document_id, content_hash, owner, roles, groups_json,
                     classification, source, status, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'uploaded', ?)
                ON CONFLICT(filename) DO UPDATE SET
                    document_id=excluded.document_id, content_hash=excluded.content_hash,
                    owner=excluded.owner, roles=excluded.roles, groups_json=excluded.groups_json,
                    classification=excluded.classification, source=excluded.source,
                    status='uploaded', error=NULL
            """, (filename, document_id, content_hash, owner, json.dumps(roles or ["public"]),
                  json.dumps(groups or []), classification, source or filename, time.time()))
            return duplicate is None

    def get_document(self, filename: str) -> Optional[dict]:
        import json
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM documents WHERE filename=?", (filename,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["roles"] = json.loads(item.pop("roles") or "[]")
            item["groups"] = json.loads(item.pop("groups_json") or "[]")
            return item

    def find_indexed_by_hash(self, content_hash: str) -> Optional[dict]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash=? AND status='indexed' LIMIT 1", (content_hash,)
            ).fetchone()
            return dict(row) if row else None

    def record_chunk(self, doc_id: str, filename: str, content_hash: str):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO chunks (doc_id, filename, content_hash, indexed_at)
                VALUES (?, ?, ?, ?)
            """, (doc_id, filename, content_hash, time.time()))

    def soft_delete_chunk(self, doc_id: str):
        with self._get_conn() as conn:
            conn.execute("UPDATE chunks SET deleted_at=? WHERE doc_id=?", (time.time(), doc_id))

    def get_deleted_ids(self) -> List[str]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT doc_id FROM chunks WHERE deleted_at IS NOT NULL").fetchall()
            return [r["doc_id"] for r in rows]

    def is_chunk_indexed(self, doc_id: str) -> bool:
        with self._get_conn() as conn:
            res = conn.execute("SELECT 1 FROM chunks WHERE doc_id=? AND deleted_at IS NULL", (doc_id,)).fetchone()
            return res is not None
