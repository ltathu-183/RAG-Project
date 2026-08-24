import time
import uuid
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Literal, Optional, List
from app.api.deps import get_vector_service, get_llm_service
from app.services.vector_service import VectorService
from app.services.llm_service import LLMService
from app.services.financial_prompts import (
    FINANCIAL_ANALYSIS_SYSTEM_PROMPT,
    get_financial_prompt,
)
from app.core.logger import logger
from app.core.config import get_settings
from app.governance.access import AccessScope
from app.governance.audit import AuditLogger
from app.observability.langfuse_tracer import get_tracer
from app.observability.prometheus_middleware import (
    track_llm_call,
    record_retriever_docs,
)

router = APIRouter()
settings = get_settings()

# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    score_threshold: float = 0.75
    session_id: Optional[str] = None
    # Optional: request a specific financial analysis mode.
    # One of: metric_extraction | segment_analysis | risk_assessment |
    #         cash_flow | financial_ratios | debt_and_liquidity | earnings_quality
    analysis_type: Optional[str] = None
    user_id: str = "anonymous"
    roles: List[str] = ["public"]
    groups: List[str] = []
    max_classification: int = 0
        # auto | on | off
    ocr_mode: Literal[
        "auto",
        "on",
        "off"
    ] = "auto"


class CitationSource(BaseModel):
    filename: str
    page:     Optional[int]   = None
    section:  Optional[str]   = None
    table:    Optional[int]   = None
    company:  Optional[str]   = None
    period:   Optional[str]   = None   # e.g. "FY2023" or "Q2 2024"
    chunk_type: str           = "text"


class ChatResponse(BaseModel):
    answer:     str
    sources:    List[CitationSource]
    latency_ms: float
    request_id: str
    retrieval_latency_ms: float
    generation_latency_ms: Optional[float] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_citation(metadata: dict) -> CitationSource:
    """
    Convert a chunk's metadata dict into a structured CitationSource.
    Works whether the chunk came from Docling (rich metadata) or pypdf (sparse).
    """
    # Build a human-readable period string
    fiscal_year = metadata.get("fiscal_year")
    quarter     = metadata.get("quarter")
    if fiscal_year and quarter:
        period = f"Q{quarter} FY{fiscal_year}"
    elif fiscal_year:
        period = f"FY{fiscal_year}"
    else:
        period = None

    return CitationSource(
        filename   = metadata.get("source", "unknown"),
        page       = metadata.get("page") or metadata.get("page_number"),
        section    = metadata.get("section"),
        table      = metadata.get("table_index"),
        company    = metadata.get("company_name") or metadata.get("company_ticker"),
        period     = period,
        chunk_type = metadata.get("chunk_type", "text"),
    )


def _build_prompt(
    query: str,
    chunks: list,
    analysis_type: Optional[str],
) -> str:
    """
    Assemble the LLM prompt.

    Uses domain-specific financial templates when analysis_type is given,
    otherwise falls back to a general financial analyst system prompt.
    Each context block includes its citation so the model can reference it.
    """
    # Build numbered context with citation hints
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        m = chunk.metadata
        label_parts = [f"[{i}]"]
        if m.get("source"):
            label_parts.append(m["source"])
        if m.get("page") is not None or m.get("page_number") is not None:
            page = m.get("page") or m.get("page_number")
            label_parts.append(f"p.{page}")
        if m.get("section"):
            label_parts.append(m["section"])
        if m.get("chunk_type") == "table":
            label_parts.append(f"Table {m.get('table_index', '?')}")

        context_parts.append(f"{'  '.join(label_parts)}\n{chunk.page_content}")

    context = "\n\n".join(context_parts)

    if analysis_type:
        # Domain-specific template
        return (
            FINANCIAL_ANALYSIS_SYSTEM_PROMPT
            + "\n\n"
            + get_financial_prompt(analysis_type, context)
            + f"\n\nUser question: {query}"
        )

    # General financial analyst prompt
    return (
        FINANCIAL_ANALYSIS_SYSTEM_PROMPT
        + f"""

Document excerpts (cite by [number] when referencing):
{context}

Question: {query}

Instructions:
- Answer precisely using only the provided excerpts.
- Cite the source number(s) for every factual claim, e.g. [1], [2].
- If the answer involves a number or percentage, state it exactly as given.
- If the information is not present, say so clearly.

Answer:"""
    )


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    vector_service: VectorService = Depends(get_vector_service),
    llm_service:    LLMService    = Depends(get_llm_service),
):
    """Financial RAG chat with citation-level grounding."""

    tracer        = get_tracer()
    pipeline_start = time.time()
    request_id = str(uuid.uuid4())
    audit = AuditLogger(settings.AUDIT_LOG_PATH)
    trace_id      = tracer.start_trace(req.query, req.session_id)

    try:
        if not vector_service.is_ready():
            raise HTTPException(
                status_code=503,
                detail="Vector DB not ready. Upload documents first.",
            )

        # ── Retrieval ─────────────────────────────────────────────────────────
        retrieval_start = time.time()
        scope = AccessScope.build(req.user_id, req.roles, req.groups, req.max_classification)
        scored_chunks = await vector_service.search_with_scores(
            req.query,
            top_k=req.top_k,
            score_threshold=req.score_threshold,
            scope=scope,
        )
        chunks = [item[0] for item in scored_chunks]
        retrieval_latency = (time.time() - retrieval_start) * 1000
        audit.emit("retrieval", request_id=request_id, user_id=req.user_id, roles=req.roles,
                   chunk_ids=[c.metadata.get("doc_id") for c in chunks],
                   document_ids=[c.metadata.get("document_id") for c in chunks],
                   distances=[score for _, score in scored_chunks], status="success")

        record_retriever_docs("dense", len(chunks) if chunks else 0)

        if settings.LANGFUSE_ENABLED:
            tracer.span_dense_retriever(
                query=req.query,
                top_k=req.top_k,
                latency_ms=retrieval_latency,
                results_count=len(chunks) if chunks else 0,
                embedding_model=settings.EMBEDDING_MODEL,
            )

        if not chunks:
            final_latency = (time.time() - pipeline_start) * 1000
            if settings.LANGFUSE_ENABLED:
                tracer.end_trace(final_latency, "No relevant documents found")
            return ChatResponse(
                answer="Insufficient evidence in the indexed documents.",
                sources=[],
                latency_ms=final_latency,
                request_id=request_id,
                retrieval_latency_ms=retrieval_latency,
            )

        # ── Prompt assembly ───────────────────────────────────────────────────
        prompt = _build_prompt(req.query, chunks, req.analysis_type)

        # ── LLM generation ────────────────────────────────────────────────────
        llm_start = time.time()
        with track_llm_call("gemini-2.5-flash"):
            answer = await llm_service.generate(prompt)
        llm_latency = (time.time() - llm_start) * 1000
        audit.emit("generation", request_id=request_id,
                   source_chunk_ids=[c.metadata.get("doc_id") for c in chunks],
                   model="gemini-2.5-flash", status="success")

        if settings.LANGFUSE_ENABLED:
            tracer.span_llm_generation(
                model="gemini-2.5-flash",
                prompt=prompt,
                response=answer,
                latency_ms=llm_latency,
                input_tokens=len(prompt) // 4,
                output_tokens=len(answer) // 4,
            )

        final_latency = (time.time() - pipeline_start) * 1000
        if settings.LANGFUSE_ENABLED:
            tracer.end_trace(final_latency, answer)

        # ── Build structured citations ────────────────────────────────────────
        sources = [_build_citation(c.metadata) for c in chunks]

        return ChatResponse(
            answer=answer,
            sources=sources,
            latency_ms=final_latency,
            request_id=request_id,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=llm_latency,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {e}")
        if settings.LANGFUSE_ENABLED:
            tracer.end_trace((time.time() - pipeline_start) * 1000, f"Error: {e}")
        raise
