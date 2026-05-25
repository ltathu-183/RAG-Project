from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import os
import shutil
import asyncio
import json
from dotenv import load_dotenv

from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store
from scripts.re_ranker import re_rank_results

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

    # Retrieval with re-ranking
    initial_docs = vector_db.similarity_search(request.prompt, k=request.top_k * 2)
    refined_docs = re_rank_results(request.prompt, initial_docs, top_n=request.top_k)

    context = "\n\n".join(
        [f"[{d.metadata.get('source', 'Unknown')}]: {d.page_content}" for d in refined_docs]
    )

    # Prompt
    prompt = f"""
Você é assistente AI que só pode responder com base nos documentos.

Contexto:
{context}

Pergunta:
{request.prompt}

Resposta:
"""

    response = llm.invoke(prompt)

    return {
        "question": request.prompt,
        "answer": response,
        "sources": [
            {
                "file": doc.metadata.get("source"),
                "snippet": doc.page_content[:200],
                "rerank_score": doc.metadata.get('re_rank_score', 0)
            }
            for doc in refined_docs
        ]
    }

# STREAMING ASK QUESTION

@app.post("/ask-stream")
async def ask_question_stream(request: QueryRequest):
    """Streaming endpoint for real-time response generation"""
    
    if vector_db is None:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed. Please upload documents first."
        )

    async def generate_response():
        try:
            # Send initial status
            yield f"data: {json.dumps({'type': 'status', 'message': 'Retrieving documents...'})}\n\n"
            
            # Async retrieval
            loop = asyncio.get_event_loop()
            initial_docs = await loop.run_in_executor(
                None, vector_db.similarity_search, request.prompt, request.top_k * 2
            )
            
            yield f"data: {json.dumps({'type': 'status', 'message': 'Re-ranking results...'})}\n\n"
            
            # Re-ranking
            refined_docs = await loop.run_in_executor(
                None, re_rank_results, request.prompt, initial_docs, request.top_k
            )
            
            context = "\n\n".join(
                [f"[{d.metadata.get('source', 'Unknown')}]: {d.page_content}" for d in refined_docs]
            )
            
            prompt = f"""
Você é assistente AI que só pode responder com base nos documentos.

Contexto:
{context}

Pergunta:
{request.prompt}

Resposta:
"""
            
            yield f"data: {json.dumps({'type': 'status', 'message': 'Generating response...'})}\n\n"
            
            # Stream LLM response (if supported)
            # For now, we'll simulate streaming by sending chunks
            response = await loop.run_in_executor(None, llm.invoke, prompt)
            
            # Send response in chunks
            words = response.split()
            chunk_size = 5
            
            for i in range(0, len(words), chunk_size):
                chunk = " ".join(words[i:i+chunk_size])
                yield f"data: {json.dumps({'type': 'content', 'content': chunk + ' '})}\n\n"
                await asyncio.sleep(0.1)  # Simulate streaming delay
            
            # Send final metadata
            sources = [
                {
                    "file": doc.metadata.get("source"),
                    "snippet": doc.page_content[:200],
                    "rerank_score": doc.metadata.get('re_rank_score', 0)
                }
                for doc in refined_docs
            ]
            
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(
        generate_response(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*"
        }
    )

# GPU MONITORING ENDPOINT

@app.get("/gpu-info")
async def get_gpu_info():
    """Get GPU information for monitoring"""
    from scripts.vector_store import get_gpu_info
    
    gpu_info = get_gpu_info()
    
    # Add system info
    import psutil
    system_info = {
        "cpu_count": psutil.cpu_count(),
        "memory_total": psutil.virtual_memory().total / 1e9,
        "memory_available": psutil.virtual_memory().available / 1e9,
        "disk_usage": psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:').percent
    }
    
    return {
        "gpu": gpu_info,
        "system": system_info,
        "model": MODEL_NAME,
        "embedding_model": EMBED_MODEL
    }

# HEALTH CHECK ENDPOINT

@app.get("/health")
async def health_check():
    """Enhanced health check with system status"""
    
    health_status = {
        "status": "healthy",
        "components": {
            "vector_db": bool(vector_db),
            "llm": bool(llm),
            "data_path": os.path.exists(DATA_PATH),
            "vector_db_path": os.path.exists(os.path.join(DB_FAISS_PATH, "index.faiss"))
        }
    }
    
    # Check if all components are healthy
    if not all(health_status["components"].values()):
        health_status["status"] = "unhealthy"
        return health_status, 503
    
    return health_status