# Enterprise RAG Ingestion & Retrieval Pipeline

## Overview

This backend RAG system is designed for asynchronous ingestion, incremental indexing, and stable retrieval workflows.

The architecture focuses on operational reliability:

* crash recovery
* atomic persistence
* idempotent ingestion
* offline-first embeddings
* non-blocking processing
* graceful lifecycle handling

The system is suitable for internal deployments, production pilots, and startup-scale workloads.

---

## System Scope & Constraints

* **Input/Output Format:** The system operates strictly on a **Text-in / Text-out** model. The chatbot interface accepts plain text queries and returns text responses structured in Markdown.
* **Document Processing Scope:** 
  * Supported: Text-based PDFs (digitally native documents with selectable text) and standard `.txt` files.
  * Not Supported: Scanned PDFs, images, and audio/video files. The system currently lacks an OCR (Optical Character Recognition) engine.
* **Session State:** The `/chat` endpoint is **Stateless**. Each request is handled independently; multi-turn conversation memory is currently not persisted in the database.

---

# System Architecture

```mermaid
flowchart TD

    %% =========================
    %% Upload & Ingestion Layer
    %% =========================

    A[Client] --> B[POST /documents/upload]

    B --> C[Async File Persistence]

    C --> C1[Save File to Disk]
    C --> C2[Register Metadata in SQLite]
    C --> C3[Immediate API Response]

    C --> D[Atomic Queue Manager]

    D --> D1[JSON Persistent Queue]
    D --> D2[Semaphore Event Wakeup]
    D --> D3[Retry + Backoff Policy]

    %% =========================
    %% Worker Processing Layer
    %% =========================

    D --> E[Async Worker Pool]

    E --> E1[Stream File]
    E1 --> E2[Chunk Documents]
    E2 --> E3[Generate Local Embeddings]
    E3 --> E4[Batch Vector Accumulation]

    %% =========================
    %% Vector Storage Layer
    %% =========================

    E4 --> F[FAISS Vector Index]

    F --> F1[Snapshot Versioning]
    F --> F2[Atomic Pointer Swap]
    F --> F3[Crash-Safe Persistence]

    %% =========================
    %% Metadata Layer
    %% =========================

    F --> G[SQLite Metadata Store]

    G --> G1[Document State Tracking]
    G --> G2[Soft Delete Management]
    G --> G3[Recovery Coordination]

    %% =========================
    %% Retrieval Pipeline
    %% =========================

    H[Client Query] --> I[POST /chat]

    I --> J[FAISS Similarity Search]

    J --> K[Score Threshold Filtering]

    K --> L[Context Assembly]

    L --> M[LLM Generation]

    M --> N[Response]
```


---

## Architectural Decisions & Model Selection

### 1. Local Offline Embedding Model
* **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~420MB)
* **Justification:** Chosen for its lightweight footprint, making it ideal for **CPU-only** inference in local or containerized enterprise environments. It provides robust multilingual support (English/Vietnamese), critical for handling mixed-language corporate documentation without relying on external API quotas or incurring variable costs.

### 2. Local Vector Storage
* **Engine:** FAISS (Facebook AI Similarity Search)
* **Justification:** At the target scale (<5,000 documents), a dedicated, distributed vector database (like Milvus or Qdrant) introduces unnecessary network overhead, configuration complexity, and resource costs. FAISS operates as a fast, file-based, in-memory index with sub-millisecond retrieval latencies at this scale.

### 3. Generation Layer
* **Engine:** Gemini API (e.g., Gemini 1.5 Flash)
* **Justification:** A hybrid approach was chosen: keep sensitive data ingestion and retrieval strictly localized for maximum privacy, but offload text synthesis to Gemini. This leverages its expansive context window and high reasoning capability, minimizing hallucinations far better than a small 8B local LLM running inefficiently on host CPUs.

---

# Detailed Ingestion Flow

## 1. Upload Stage

Uploaded files are written asynchronously to disk while metadata is immediately synchronized into SQLite. Processing task is inserted into the persistent queue

The API returns a response instantly without waiting for indexing completion.

This architecture prevents long-running indexing operations from blocking API responsiveness.

## 2. Queue Management

The ingestion queue is implemented as an atomic JSON-based queue coordinated with `asyncio.Semaphore`.

Features:

* lost-wakeup prevention
* exponential retry backoff
* non-blocking queue progression
* crash-safe persistence

---

## 3. Worker Pool

Multiple asynchronous workers process documents concurrently.

Key characteristics:

* streaming page/chunk processing
* stable memory consumption
* batch accumulation (`100 chunks/batch`)
* reduced lock contention

---

## 4. Vector Indexing

Embeddings are generated locally using `HuggingFaceEmbeddings`.

FAISS persistence uses snapshot versioning:

```text
vector_db/
├── current -> _v12/
├── _v11/
└── _v12/
```

Index updates use atomic pointer swaps to prevent corruption during crashes or power loss.

---

## 5. Metadata Layer

SQLite WAL mode is used for operational metadata tracking.

Tracked entities include:

* `doc_id`
* ingestion state
* retry state
* soft-delete state
* indexing timestamps

Metadata remains fully isolated from the vector storage layer.

---

## 6. Graceful Shutdown

Shutdown behavior includes:

* draining active workers
* flushing pending batches
* persisting FAISS snapshots
* safely cancelling background tasks

This prevents data loss during deployment restarts or container termination.

---

# Core Features

## Local Offline Embeddings

The system does not depend on OpenAI or Gemini embedding APIs.

Advantages:

* predictable latency
* no quota limitations
* lower operational cost
* fully offline deployment support

---

## Automatic Crash Recovery

During startup:

```python
recover_orphaned_tasks()
```

Any document stuck in `processing` state is automatically returned to `pending`.

---

## Atomic Persistence

FAISS updates use:

* snapshot versioning
* atomic filesystem replacement (`os.replace`)
* immutable snapshot directories

This guarantees consistency even during unexpected shutdowns.

---

## Idempotent Ingestion

Document identity:

```python
doc_id = sha256(content)
```

Duplicate uploads do not create duplicated vector entries.

---

## Non-Blocking Architecture

The ingestion system is fully asynchronous:

* streaming IO
* event-driven workers
* batched indexing
* async file handling

The event loop remains responsive under load.

---

## Retrieval Quality Control

Retrieval quality is improved using:

* score threshold filtering
* metadata-based soft-delete exclusion
* chunk relevance filtering

This reduces noisy context and hallucination risk.

---

## Graceful Lifecycle Handling

The application safely handles:

* `SIGTERM`
* deployment restarts
* container shutdowns
* interrupted indexing sessions

---

# Local Development Setup

## Clone Repository

```bash
git clone <repo-url>
cd rag-project
```

---

## Create Virtual Environment

### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Environment

```bash
cp .env.example .env
```

Update the required environment variables before starting the application.

---

## Start Development Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

---

# Environment Configuration

| Variable                 | Default                                                       | Description                              |
| ------------------------ | ------------------------------------------------------------- | ---------------------------------------- |
| `DEBUG`                  | `False`                                                       | Enable debug logging and permissive CORS |
| `EMBEDDING_MODEL`        | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local embedding model                    |
| `EMBEDDING_DEVICE`       | `cpu`                                                         | `cpu` or `cuda`                          |
| `CHUNK_SIZE`             | `1000`                                                        | Text chunk size                          |
| `CHUNK_OVERLAP`          | `200`                                                         | Chunk overlap size                       |
| `WORKER_MAX_CONCURRENCY` | `2`                                                           | Number of ingestion workers              |
| `MAX_RETRIES`            | `3`                                                           | Maximum retry attempts                   |
| `SCORE_THRESHOLD`        | `0.75`                                                        | Similarity filtering threshold           |
| `GEMINI_API_KEY`         | `""`                                                          | Used only for `/chat` generation         |

---

# API Endpoints

| Method | Endpoint                   | Description                    |
| ------ | -------------------------- | ------------------------------ |
| `GET`  | `/api/v1/health`           | System health check            |
| `GET`  | `/api/v1/documents`        | List uploaded documents        |
| `POST` | `/api/v1/documents/upload` | Upload PDF/TXT documents       |
| `GET`  | `/api/v1/documents/stats`  | Queue and ingestion statistics |
| `POST` | `/api/v1/chat`             | RAG retrieval + LLM generation |

---

# Docker Deployment

## Build and Start

```bash
docker compose up -d --build
```

---

## View Logs

```bash
docker compose logs -f rag-api
```

---

## Stop Containers

```bash
docker compose down
```

Persistent mounted volumes:

```text
data/
vector_db/
metadata/
logs/
```

Data remains intact across container restarts.

---

# Operational Reliability

## Crash Recovery

If the server terminates unexpectedly:

* queued tasks are restored automatically
* interrupted files return to `pending`
* workers resume processing after restart

---

## Consistency Guarantees

SQLite metadata and FAISS snapshots are synchronized using shared `doc_id` references.

Idempotency guarantees prevent duplicate chunks during retries.

---

## Scalability

Current architecture is optimized for:

* fewer than 5,000 files
* fewer than 100 uploads/day

Migration paths:

| Current    | Future Scale               |
| ---------- | -------------------------- |
| JSON Queue | Redis Streams              |
| FAISS      | Qdrant / Weaviate          |
| SQLite WAL | Distributed Metadata Store |

Business logic remains unchanged during migration.

---

## Memory Stability

Streaming ingestion and batched indexing maintain predictable memory usage.

The system never loads the entire dataset into memory simultaneously.

---

# Project Structure

```text
app/
├── api/
│   ├── deps.py
│   └── v1/
│       └── endpoints/
│           ├── documents.py
│           ├── health.py
│           └── chat.py
│
├── core/
│   ├── config.py
│   ├── logger.py
│   ├── metadata_db.py
│   └── queue_manager.py
│
├── services/
│   ├── document_service.py
│   ├── vector_service.py
│   └── llm_service.py
│
├── workers/
│   └── document_worker.py
│
└── main.py

data/          # Uploaded files
vector_db/     # FAISS snapshots
metadata/      # SQLite metadata
logs/          # Application logs
```

---

# Technical Notes

* FAISS does not efficiently support physical deletion.
  The system uses metadata-driven soft delete filtering.

* Snapshot versioning retains the latest two index versions.
  Older snapshots are cleaned automatically.

* `doc_id` is generated from chunk content and file hash.

* Embedding batch size (`32`) is optimized for CPU inference workloads.

* The current queue implementation is suitable for pilot-scale workloads.
  Large-scale production systems should migrate to Redis Streams or a native WAL queue.

---

# Design Principles

The system is designed around:

* operational stability
* fault tolerance
* separation of concerns
* deterministic recovery
* maintainable architecture
* incremental scalability

Suitable deployment targets include:

* internal AI platforms
* enterprise knowledge systems
* private on-premise deployments
* offline RAG infrastructure
