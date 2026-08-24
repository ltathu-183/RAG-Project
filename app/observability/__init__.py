"""
Observability module for RAG platform.

Provides:
- Prometheus metrics collection
- Langfuse distributed tracing
- Grafana dashboard definitions
"""

from app.observability.prometheus_middleware import (
    PrometheusMiddleware,
    track_dense_retriever_query,
    track_sparse_retriever_query,
    track_rrf_fusion,
    track_reranker_query,
    track_llm_call,
    record_retrieval_error,
    record_llm_error,
    record_llm_tokens,
    record_retriever_docs,
    record_evaluation_score,
    record_benchmark_result,
    get_metrics
)

from app.observability.langfuse_tracer import (
    LangfuseTracer,
    TraceConfig,
    get_tracer,
    init_tracer
)

from app.observability.grafana_dashboards import (
    get_system_dashboard,
    get_retriever_dashboard,
    get_llm_dashboard,
    get_evaluation_dashboard,
    export_dashboards_json
)

__all__ = [
    # Prometheus
    "PrometheusMiddleware",
    "track_dense_retriever_query",
    "track_sparse_retriever_query",
    "track_rrf_fusion",
    "track_reranker_query",
    "track_llm_call",
    "record_retrieval_error",
    "record_llm_error",
    "record_llm_tokens",
    "record_retriever_docs",
    "record_evaluation_score",
    "record_benchmark_result",
    "get_metrics",
    # Langfuse
    "LangfuseTracer",
    "TraceConfig",
    "get_tracer",
    "init_tracer",
    # Grafana
    "get_system_dashboard",
    "get_retriever_dashboard",
    "get_llm_dashboard",
    "get_evaluation_dashboard",
    "export_dashboards_json",
]
