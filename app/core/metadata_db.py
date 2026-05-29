import os
import sqlite3
import time
from typing import List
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