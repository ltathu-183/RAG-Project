from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import os
import shutil
from dotenv import load_dotenv

from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store

from langchain_ollama import OllamaLLM

load_dotenv()

app = FastAPI(title="RAG AI Engine API", version="2.0")

# CONFIG

DATA_PATH = os.getenv("DATA_PATH", "data/")
DB_FAISS_PATH = os.getenv("DB_FAISS_PATH", "vector_db/db_faiss")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

os.makedirs(DATA_PATH, exist_ok=True)

# GLOBAL RESOURCES

vector_db = None
llm = None


# REQUEST MODELS

class QueryRequest(BaseModel):
    prompt: str
    top_k: int = 3


# STARTUP EVENT

@app.on_event("startup")
def startup_event():
    global vector_db, llm

    print("Starting RAG Engine...")

    llm = OllamaLLM(model=MODEL_NAME)

    docs = load_pdfs(DATA_PATH)

    if docs:
        vector_db = get_vector_store(docs, EMBED_MODEL, DB_FAISS_PATH)
        print(f"Loaded {len(docs)} document chunks")
    else:
        print("No documents found in data folder")


# ROOT

@app.get("/")
def read_root():
    return {"status": "RAG Engine is running"}


# UPLOAD DOCUMENT

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_db

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    file_path = os.path.join(DATA_PATH, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Re-index documents
    docs = load_pdfs(DATA_PATH)
    vector_db = get_vector_store(docs, EMBED_MODEL, DB_FAISS_PATH)

    return {
        "message": f"{file.filename} uploaded successfully",
        "total_documents": len(docs)
    }


# LIST DOCUMENTS

@app.get("/documents")
def list_documents():
    files = os.listdir(DATA_PATH)

    return {
        "total": len(files),
        "documents": files
    }


# ASK QUESTION

@app.post("/ask")
async def ask_question(request: QueryRequest):

    if vector_db is None:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed. Please upload documents first."
        )

    # Retrieval
    search_results = vector_db.similarity_search(
        f"query: {request.prompt}",
        k=request.top_k
    )

    context = "\n\n".join(
        [doc.page_content for doc in search_results]
    )

    # Prompt
    prompt = f"""
Bạn là trợ lý AI chỉ được phép trả lời dựa trên tài liệu.

Ngữ cảnh:
{context}

Câu hỏi:
{request.prompt}

Trả lời:
"""

    response = llm.invoke(prompt)

    return {
        "question": request.prompt,
        "answer": response,
        "sources": [
            {
                "file": doc.metadata.get("source"),
                "snippet": doc.page_content[:200]
            }
            for doc in search_results
        ]
    }