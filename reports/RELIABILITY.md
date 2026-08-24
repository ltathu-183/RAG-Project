# Reliability audit

## Audited architecture

`POST /documents/upload` persists bytes, records SQLite metadata, and appends a filename to an atomically replaced JSON queue. On application startup, processing jobs are returned to pending. Local workers parse and chunk documents, add new chunk IDs to FAISS, and update SQLite. FAISS snapshots are staged, committed by directory rename, then selected by an atomically replaced pointer. Retrieval embeds the query, searches FAISS, removes soft-deleted and unauthorized chunks, applies an L2-distance threshold, and optionally sends grounded context to Gemini.

## Verified mechanisms and corrections

| Mechanism | Audit result | Protection |
|---|---|---|
| Async ingestion | File I/O and queue operations are async; parsing/embedding use executors. API returns after queueing, not indexing. | Existing code plus queue tests |
| SHA-256 idempotency | Chunk IDs are stable for identical bytes/content. Upload now checks a persisted content hash before queueing a second filename. | `test_idempotent_ingestion.py`, `test_wal_and_content_hash_deduplication` |
| Queue recovery | Processing jobs are recovered. Recovery now avoids duplicating an already-pending/retrying job. | Queue reliability tests |
| Retry/backoff | Exponential delayed retry exists. Failed jobs become poison records and require explicit operator requeue. | `test_retry_then_poison_document` |
| SQLite WAL | Every connection requests WAL and `synchronous=NORMAL`. | Metadata test |
| Atomic snapshots | Snapshot content and manifest are staged, directory-renamed, then pointer-swapped. The previous two versions remain. | Atomic save plus restart/incomplete-snapshot tests to extend |
| Snapshot recovery | Loader skips incomplete snapshots and tries committed versions newest-first. It rejects embedding-model mismatch. | Code path; integration coverage remains a priority |
| Empty parse | A document producing zero chunks fails and enters retry policy. | Worker behavior; direct worker test remains |
| Graceful stop | Workers are cancelled, partial batch is indexed, then snapshots flush. | Existing lifecycle code |

## Important limitations

- FAISS mutation and SQLite chunk registration are not a single transaction. A crash between them can leave a vector without metadata or metadata without a committed snapshot; retries reduce duplicates but do not provide cross-store atomicity.
- A worker can commit early batches before a later parse failure. Retry is idempotent at chunk level, but document ingestion is not all-or-nothing.
- JSON queue coordination is process-local. Multiple API processes must not share it.
- `allow_dangerous_deserialization=True` means snapshots must be treated as trusted local artifacts.
- PDF parser fallback can silently lose tables; scanned-document behavior depends on optional Docling/OCR configuration.

These limitations prevent an evidence-based production-ready claim.
