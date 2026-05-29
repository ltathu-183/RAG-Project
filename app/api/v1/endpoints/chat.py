from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from app.api.deps import get_vector_service, get_llm_service
from app.services.vector_service import VectorService
from app.services.llm_service import LLMService
from app.core.logger import logger

router = APIRouter()

class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    score_threshold: float = 0.75

@router.post("/")
async def chat(
    req: ChatRequest,
    vector_service: VectorService = Depends(get_vector_service),
    llm_service: LLMService = Depends(get_llm_service)
):
    if not vector_service.is_ready():
        raise HTTPException(status_code=503, detail="Vector DB chưa sẵn sàng. Vui lòng upload tài liệu trước.")

    # 1. Retrieval (đã filter score + soft-delete bên trong vector_service)
    chunks = await vector_service.search(req.query, top_k=req.top_k, score_threshold=req.score_threshold)
    if not chunks:
        return {"answer": "Không tìm thấy thông tin phù hợp trong tài liệu.", "sources": []}

    # 2. Assemble context
    context = "\n\n".join([f"[{i+1}] {d.page_content}" for i, d in enumerate(chunks)])
    prompt = f"""Bạn là trợ lý AI. Hãy trả lời câu hỏi dựa trên ngữ cảnh sau:
NGỮ CẢNH:
{context}

CÂU HỎI: {req.query}
TRẢ LỜI:"""

    # 3. LLM Generation
    answer = await llm_service.generate(prompt)
    
    return {
        "answer": answer,
        "sources": [c.metadata.get("source", "unknown") for c in chunks]
    }