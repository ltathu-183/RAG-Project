# 🚀 AI Research Assistant – Offline RAG System

A **local Retrieval-Augmented Generation (RAG) system** designed for secure document intelligence and research assistance.  
The system enables users to **upload PDF documents and ask questions**, with answers generated using a **local LLM** and **semantic document retrieval**.

The entire pipeline runs **offline**, ensuring **data privacy, zero API costs, and reproducible deployment**.

---

# 📚 Project Overview

This project implements an **end-to-end RAG architecture** that integrates:

- Document ingestion and parsing
- Text chunking and embedding generation
- Semantic vector search
- Re-ranking for improved retrieval accuracy
- Local LLM inference
- Interactive user interface
- System logging and evaluation

The system is designed to **reduce hallucinations and improve answer relevance** by grounding LLM responses in retrieved document context.

---

# 🧠 System Architecture

The RAG pipeline consists of the following stages:

```
User Question
      │
      ▼
Vector Search (FAISS)
      │
      ▼
Initial Document Retrieval (Top-K)
      │
      ▼
Re-ranking (Cross-Encoder)
      │
      ▼
Context Construction
      │
      ▼
Local LLM Generation (Llama 3)
      │
      ▼
Final Answer + Source Documents
```

---

# 📥 Document Ingestion Pipeline

The ingestion pipeline processes raw PDF files and prepares them for retrieval.

### Steps

1. Load PDF documents
2. Parse document layout
3. Extract text
4. Split documents into chunks
5. Generate embeddings
6. Store embeddings in a vector database

Libraries used:

- LangChain
- Unstructured
- FAISS

Example workflow:

```python
loader = UnstructuredPDFLoader(file_path)
documents = loader.load()

chunks = text_splitter.split_documents(documents)

vector_db = FAISS.from_documents(chunks, embedding_model)
```

---

# 🔎 Semantic Retrieval

Semantic search is implemented using **vector embeddings** stored in FAISS.

Steps:

1. Convert user query into embedding
2. Perform nearest neighbor search
3. Retrieve Top-K relevant chunks

```
similarity_search(query, k=top_k)
```

These chunks form the **initial context candidates**.

---

# 🎯 Re-ranking (Precision Optimization)

Initial retrieval results are refined using **cross-encoder re-ranking**.

Purpose:

- Improve relevance
- Reduce hallucinations
- Select the most informative context

Workflow:

```
Initial Top-K Results
        │
        ▼
Cross-Encoder Scoring
        │
        ▼
Top-N Re-ranked Documents
```

Re-ranking score example:

```
re_rank_score ∈ [0,1]
```

Only the **highest scoring chunks** are passed to the language model.

---

# 🤖 Local LLM Inference

The system generates answers using a **locally deployed large language model**.

Model:

```
Llama 3
```

Deployment:

```
Ollama
```

Advantages:

- Fully offline inference
- No API costs
- Sensitive documents remain local
- Reproducible environment

Prompt template:

```
SYSTEM:
Use ONLY the provided context to answer the question.

CONTEXT:
{retrieved_documents}

QUESTION:
{user_query}

ANSWER:
```

---

# 🖥 Interactive User Interface

A **Streamlit dashboard** provides an interface for:

- Uploading documents
- Asking questions
- Viewing AI responses
- Inspecting retrieved document sources
- Monitoring retrieval scores

Features:

- Chat-style interface
- Source transparency
- Retrieval debugging
- Re-rank score display

---

# 📊 System Evaluation

The system includes **logging and evaluation tools** to monitor performance.

Metrics tracked:

- Retrieval logs
- Re-rank scores
- Query latency
- LLM response time

Example logged fields:

```
query
retrieved_documents
rerank_scores
response
processing_time
model_used
```

A **Gold Dataset** in **RAG_Evaluation.xlsx** is used to benchmark system accuracy.
The final evaluation is saved in Evaluation_Report_Pro.xlsx with an average score of 4.0
---

# ⚙️ Configuration Parameters

Several parameters control the RAG system behavior.

| Parameter | Description |
|----------|-------------|
| Temperature | LLM creativity level |
| top_k_initial | number of retrieved chunks |
| top_n_rerank | number of chunks after re-ranking |

Example configuration:

```
Temperature: 0.1
Top-K Retrieval: 10
Top-N Re-rank: 3
```

---

# 📦 Deployment

The system is containerized using **Docker** for reproducible deployment.

Example workflow:

```
docker build -t rag-ai .
docker run -p 8501:8501 rag-ai
```

Benefits:

- consistent runtime environment
- simplified setup
- portable deployment

---

# 🧰 Technology Stack

Core technologies used:

### AI / ML

- LangChain
- FAISS
- Cross-Encoder Re-ranking
- Llama 3

### Backend

- FastAPI

### Interface

- Streamlit

### Document Processing

- Unstructured
- PDF parsing

### Infrastructure

- Docker
- Python

---

# 📂 Project Structure

```
rag-ai-assistant/
│
├── app.py
├── api.py
│
├── data/
│   └── pdf_documents
│
├── scripts/
│   ├── data_loader.py
│   ├── vector_store.py
│   ├── re_ranker.py
│   └── logger.py
│
├── vector_db/
│   └── db_faiss
│
├── Dockerfile
├── requirements.txt
│
└── README.md
```

---

# 🚀 Key Concepts Demonstrated

This project demonstrates experience with:

- Retrieval-Augmented Generation (RAG)
- Vector search and embeddings
- Semantic document retrieval
- Re-ranking for LLM accuracy
- Local LLM deployment
- LLM prompt engineering
- AI system evaluation
- Interactive ML applications
- Containerized AI deployment

---

# 🔮 Possible Improvements

Future development directions include:

- hybrid search (BM25 + embeddings)
- advanced chunking strategies
- document layout-aware parsing
- vector database scaling
- automated evaluation pipelines
- multi-document reasoning
- support for additional file formats