import time
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from app.api.deps import get_vector_service, get_llm_service
from app.services.vector_service import VectorService
from app.services.llm_service import LLMService
from app.core.logger import logger
from app.core.config import get_settings
from app.observability.langfuse_tracer import get_tracer
from app.observability.prometheus_middleware import (
    track_dense_retriever_query, track_sparse_retriever_query, 
    track_rrf_fusion, track_reranker_query, track_llm_call,
    record_retriever_docs
)

router = APIRouter()
settings = get_settings()

class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    score_threshold: float = 0.75
    session_id: str = None

@router.post("/")
async def chat(
    req: ChatRequest,
    vector_service: VectorService = Depends(get_vector_service),
    llm_service: LLMService = Depends(get_llm_service)
):
    """RAG chat endpoint with distributed tracing and metrics."""
    
    tracer = get_tracer()
    pipeline_start = time.time()
    trace_id = tracer.start_trace(req.query, req.session_id)
    
    try:
        if not vector_service.is_ready():
            raise HTTPException(status_code=503, detail="Vector DB chưa sẵn sàng. Vui lòng upload tài liệu trước.")

        # 1. Retrieval with tracing
        retrieval_start = time.time()
        chunks = await vector_service.search(req.query, top_k=req.top_k, score_threshold=req.score_threshold)
        retrieval_latency = (time.time() - retrieval_start) * 1000
        
        record_retriever_docs("hybrid", len(chunks) if chunks else 0)
        
        if settings.LANGFUSE_ENABLED:
            tracer.span_dense_retriever(
                query=req.query,
                top_k=req.top_k,
                latency_ms=retrieval_latency,
                results_count=len(chunks) if chunks else 0,
                embedding_model=settings.EMBEDDING_MODEL
            )
        
        if not chunks:
            final_latency = (time.time() - pipeline_start) * 1000
            if settings.LANGFUSE_ENABLED:
                tracer.end_trace(final_latency, "No relevant documents found")
            return {"answer": "Không tìm thấy thông tin phù hợp trong tài liệu.", "sources": []}

        # 2. Assemble context
        context = "\n\n".join([f"[{i+1}] {d.page_content}" for i, d in enumerate(chunks)])
        prompt = f"""Bạn là trợ lý AI. Hãy trả lời câu hỏi dựa trên ngữ cảnh sau:
NGỮ CẢNH:
{context}

CÂU HỎI: {req.query}
TRẢ LỜI:"""

        # 3. LLM Generation with tracing
        llm_start = time.time()
        with track_llm_call("gemini-2.5-flash"):
            answer = await llm_service.generate(prompt)
        llm_latency = (time.time() - llm_start) * 1000
        
        if settings.LANGFUSE_ENABLED:
            tracer.span_llm_generation(
                model="gemini-2.5-flash",
                prompt=prompt,
                response=answer,
                latency_ms=llm_latency,
                input_tokens=len(prompt.split()),  # Rough estimation
                output_tokens=len(answer.split())
            )
        
        final_latency = (time.time() - pipeline_start) * 1000
        if settings.LANGFUSE_ENABLED:
            tracer.end_trace(final_latency, answer)
        
        return {
            "answer": answer,
            "sources": [c.metadata.get("source", "unknown") for c in chunks],
            "latency_ms": final_latency
        }
        
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        if settings.LANGFUSE_ENABLED:
            tracer.end_trace((time.time() - pipeline_start) * 1000, f"Error: {str(e)}")
        raise