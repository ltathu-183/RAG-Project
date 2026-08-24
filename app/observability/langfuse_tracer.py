import logging
"""
Langfuse distributed tracing integration for RAG pipeline.

Traces the complete pipeline:
Query → Dense Retriever → Sparse Retriever → RRF Fusion → Reranker → LLM → Response

Tracks:
- Token usage (input/output per component)
- Latency breakdown (dense, sparse, fusion, reranker, generation)
- Cost analysis (based on model pricing)
- Prompt versions and model configurations
"""

import os
import json
from typing import Optional, Dict, Any, List
from datetime import datetime
from dataclasses import dataclass, asdict


@dataclass
class TraceConfig:
    """Configuration for Langfuse tracing."""
    enabled: bool = True
    public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    host: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")


logger = logging.getLogger(__name__)

class LangfuseTracer:
    """Distributed tracer using Langfuse for RAG pipeline observability."""
    
    def __init__(self, config: Optional[TraceConfig] = None):
        self.config = config or TraceConfig()
        self.trace_id: Optional[str] = None
        self.span_stack: List[str] = []
        
        # Try to import langfuse if available
        try:
            from langfuse import Langfuse
            self.langfuse = Langfuse(
                public_key=self.config.public_key,
                secret_key=self.config.secret_key,
                host=self.config.host
            ) if self.config.enabled and self.config.public_key else None
        except ImportError:
            self.langfuse = None
    
    def start_trace(self, user_query: str, session_id: Optional[str] = None) -> str:
        """Start a new trace for a RAG query."""
        self.trace_id = f"trace-{datetime.now().isoformat()}"
        
        if self.langfuse:
            try:
                self.langfuse.trace(
                    name="rag-query",
                    trace_id=self.trace_id,
                    input={"query": user_query, "session_id": session_id},
                    metadata={
                        "component": "rag_pipeline",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to start trace: {e}")
        
        return self.trace_id
    
    def span_dense_retriever(self, query: str, top_k: int, latency_ms: float, 
                            results_count: int, embedding_model: str):
        """Trace dense retriever (Qdrant) execution."""
        span_data = {
            "name": "dense-retriever-query",
            "input": {"query": query, "top_k": top_k},
            "output": {"results_count": results_count},
            "metadata": {
                "latency_ms": latency_ms,
                "embedding_model": embedding_model,
                "vector_db": "qdrant"
            },
            "timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                self.langfuse.span(
                    trace_id=self.trace_id,
                    name="dense-retriever",
                    input=span_data["input"],
                    output=span_data["output"],
                    metadata=span_data["metadata"]
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record dense retriever span: {e}")
        
        return span_data
    
    def span_sparse_retriever(self, query: str, top_k: int, latency_ms: float,
                             results_count: int):
        """Trace sparse retriever (BM25) execution."""
        span_data = {
            "name": "sparse-retriever-query",
            "input": {"query": query, "top_k": top_k},
            "output": {"results_count": results_count},
            "metadata": {
                "latency_ms": latency_ms,
                "algorithm": "bm25"
            },
            "timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                self.langfuse.span(
                    trace_id=self.trace_id,
                    name="sparse-retriever",
                    input=span_data["input"],
                    output=span_data["output"],
                    metadata=span_data["metadata"]
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record sparse retriever span: {e}")
        
        return span_data
    
    def span_rrf_fusion(self, latency_ms: float, k_parameter: int,
                       final_results_count: int):
        """Trace RRF fusion execution."""
        span_data = {
            "name": "rrf-fusion",
            "input": {"k_parameter": k_parameter},
            "output": {"final_results_count": final_results_count},
            "metadata": {
                "latency_ms": latency_ms,
                "algorithm": "reciprocal_rank_fusion"
            },
            "timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                self.langfuse.span(
                    trace_id=self.trace_id,
                    name="rrf-fusion",
                    input=span_data["input"],
                    output=span_data["output"],
                    metadata=span_data["metadata"]
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record RRF fusion span: {e}")
        
        return span_data
    
    def span_reranker(self, query: str, latency_ms: float, input_docs: int,
                     output_docs: int, model: str):
        """Trace reranker execution."""
        span_data = {
            "name": "reranker",
            "input": {"query": query, "documents_count": input_docs},
            "output": {"reranked_count": output_docs},
            "metadata": {
                "latency_ms": latency_ms,
                "model": model,
                "algorithm": "cross-encoder"
            },
            "timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                self.langfuse.span(
                    trace_id=self.trace_id,
                    name="reranker",
                    input=span_data["input"],
                    output=span_data["output"],
                    metadata=span_data["metadata"]
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record reranker span: {e}")
        
        return span_data
    
    def span_llm_generation(self, model: str, prompt: str, response: str,
                           latency_ms: float, input_tokens: int, 
                           output_tokens: int, temperature: float = 0.7):
        """Trace LLM generation execution."""
        span_data = {
            "name": "llm-generation",
            "input": {
                "prompt": prompt[:500],  # Truncate for readability
                "prompt_length": len(prompt)
            },
            "output": {
                "response": response[:500],
                "response_length": len(response)
            },
            "metadata": {
                "model": model,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "temperature": temperature
            },
            "timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                self.langfuse.span(
                    trace_id=self.trace_id,
                    name="llm-generation",
                    input=span_data["input"],
                    output=span_data["output"],
                    metadata=span_data["metadata"]
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record LLM generation span: {e}")
        
        return span_data
    
    def end_trace(self, total_latency_ms: float, final_response: str,
                 evaluation_metrics: Optional[Dict[str, float]] = None):
        """End the current trace with summary metrics."""
        trace_data = {
            "trace_id": self.trace_id,
            "total_latency_ms": total_latency_ms,
            "response_summary": final_response[:200],
            "evaluation_metrics": evaluation_metrics or {},
            "end_timestamp": datetime.now().isoformat()
        }
        
        if self.langfuse and self.trace_id:
            try:
                # Update trace with final metrics
                self.langfuse.trace(
                    trace_id=self.trace_id,
                    output=trace_data
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to end trace: {e}")
        
        return trace_data
    
    def record_evaluation(self, trace_id: str, metrics: Dict[str, float]):
        """Record evaluation metrics for a completed trace."""
        if self.langfuse:
            try:
                self.langfuse.score(
                    trace_id=trace_id,
                    name="rag_quality",
                    value=metrics.get("overall_score", 0.0),
                    comment=json.dumps(metrics)
                )
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to record evaluation: {e}")
    
    def flush(self):
        """Flush any pending traces to Langfuse."""
        if self.langfuse:
            try:
                self.langfuse.flush()
            except Exception as e:
                logger.warning(f"[Langfuse] Failed to flush: {e}")


# Global tracer instance
_global_tracer: Optional[LangfuseTracer] = None


def get_tracer() -> LangfuseTracer:
    """Get or create global tracer instance."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = LangfuseTracer()
    return _global_tracer


def init_tracer(config: Optional[TraceConfig] = None) -> LangfuseTracer:
    """Initialize global tracer with custom config."""
    global _global_tracer
    _global_tracer = LangfuseTracer(config)
    return _global_tracer
