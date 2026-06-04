"""
Prometheus metrics collection middleware for FastAPI.

Tracks:
- Request count and latency
- CPU and memory usage
- Retriever performance metrics
- LLM call metrics
"""

import time
import psutil
from typing import Callable
from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    CollectorRegistry, generate_latest
)
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from contextlib import contextmanager


# Create registry for metrics
registry = CollectorRegistry()

# HTTP Request Metrics
http_requests_total = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status'],
    registry=registry
)

http_request_duration_seconds = Histogram(
    'http_request_duration_seconds',
    'HTTP request latency in seconds',
    ['method', 'endpoint'],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=registry
)

http_request_size_bytes = Summary(
    'http_request_size_bytes',
    'HTTP request size in bytes',
    ['method', 'endpoint'],
    registry=registry
)

http_response_size_bytes = Summary(
    'http_response_size_bytes',
    'HTTP response size in bytes',
    ['method', 'endpoint'],
    registry=registry
)

# System Metrics
system_cpu_usage_percent = Gauge(
    'system_cpu_usage_percent',
    'CPU usage percentage',
    registry=registry
)

system_memory_usage_percent = Gauge(
    'system_memory_usage_percent',
    'Memory usage percentage',
    registry=registry
)

system_memory_usage_bytes = Gauge(
    'system_memory_usage_bytes',
    'Memory usage in bytes',
    registry=registry
)

system_memory_available_bytes = Gauge(
    'system_memory_available_bytes',
    'Available memory in bytes',
    registry=registry
)

# Retriever Metrics
retriever_query_duration_seconds = Histogram(
    'retriever_query_duration_seconds',
    'Retriever query latency in seconds',
    ['retriever_type'],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
    registry=registry
)

retriever_documents_retrieved = Histogram(
    'retriever_documents_retrieved',
    'Number of documents retrieved',
    ['retriever_type'],
    buckets=(1, 3, 5, 10, 20, 50),
    registry=registry
)

# Dense Retriever Metrics
dense_retriever_latency_ms = Histogram(
    'dense_retriever_latency_ms',
    'Dense retriever (Qdrant) latency in milliseconds',
    buckets=(10, 25, 50, 100, 250, 500),
    registry=registry
)

dense_retriever_queries = Counter(
    'dense_retriever_queries_total',
    'Total dense retriever queries',
    registry=registry
)

# Sparse Retriever Metrics
sparse_retriever_latency_ms = Histogram(
    'sparse_retriever_latency_ms',
    'Sparse retriever (BM25) latency in milliseconds',
    buckets=(1, 5, 10, 25, 50, 100),
    registry=registry
)

sparse_retriever_queries = Counter(
    'sparse_retriever_queries_total',
    'Total sparse retriever queries',
    registry=registry
)

# RRF Fusion Metrics
rrf_fusion_latency_ms = Histogram(
    'rrf_fusion_latency_ms',
    'RRF fusion latency in milliseconds',
    buckets=(1, 2, 5, 10, 25),
    registry=registry
)

rrf_fusion_total = Counter(
    'rrf_fusion_total',
    'Total RRF fusions performed',
    registry=registry
)

# Reranker Metrics
reranker_latency_ms = Histogram(
    'reranker_latency_ms',
    'Reranker latency in milliseconds',
    buckets=(50, 100, 250, 500, 1000),
    registry=registry
)

reranker_queries = Counter(
    'reranker_queries_total',
    'Total reranker queries',
    registry=registry
)

# LLM Metrics
llm_generation_latency_ms = Histogram(
    'llm_generation_latency_ms',
    'LLM generation latency in milliseconds',
    ['model'],
    buckets=(100, 250, 500, 1000, 2000, 5000),
    registry=registry
)

llm_tokens_used = Counter(
    'llm_tokens_used',
    'Total tokens used in LLM calls',
    ['model', 'token_type'],
    registry=registry
)

llm_calls_total = Counter(
    'llm_calls_total',
    'Total LLM calls made',
    ['model'],
    registry=registry
)

# Evaluation Metrics
evaluation_ragas_score = Gauge(
    'evaluation_ragas_score',
    'Current RAGAS evaluation score',
    ['metric'],
    registry=registry
)

evaluation_benchmark_results = Gauge(
    'evaluation_benchmark_results',
    'Benchmark comparison results',
    ['baseline_type', 'metric'],
    registry=registry
)

# Error Metrics
retrieval_errors = Counter(
    'retrieval_errors_total',
    'Total retrieval errors',
    ['retriever_type', 'error_type'],
    registry=registry
)

llm_errors = Counter(
    'llm_errors_total',
    'Total LLM call errors',
    ['model', 'error_type'],
    registry=registry
)


class PrometheusMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware for collecting Prometheus metrics."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and collect metrics."""
        method = request.method
        endpoint = request.url.path
        
        # Record system metrics
        self._update_system_metrics()
        
        # Record request latency
        start_time = time.time()
        response = await call_next(request)
        duration = time.time() - start_time
        
        http_request_duration_seconds.labels(
            method=method,
            endpoint=endpoint
        ).observe(duration)
        
        http_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status=response.status_code
        ).inc()
        
        return response
    
    @staticmethod
    def _update_system_metrics():
        """Update system resource metrics."""
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=0.1)
            system_cpu_usage_percent.set(cpu_percent)
            
            # Memory metrics
            mem = psutil.virtual_memory()
            system_memory_usage_percent.set(mem.percent)
            system_memory_usage_bytes.set(mem.used)
            system_memory_available_bytes.set(mem.available)
        except Exception:
            pass


# Context managers for tracking specific operations

@contextmanager
def track_dense_retriever_query():
    """Track dense retriever (Qdrant) performance."""
    start_time = time.time()
    try:
        yield
    finally:
        duration = (time.time() - start_time) * 1000
        dense_retriever_latency_ms.observe(duration)
        dense_retriever_queries.inc()


@contextmanager
def track_sparse_retriever_query():
    """Track sparse retriever (BM25) performance."""
    start_time = time.time()
    try:
        yield
    finally:
        duration = (time.time() - start_time) * 1000
        sparse_retriever_latency_ms.observe(duration)
        sparse_retriever_queries.inc()


@contextmanager
def track_rrf_fusion():
    """Track RRF fusion performance."""
    start_time = time.time()
    try:
        yield
    finally:
        duration = (time.time() - start_time) * 1000
        rrf_fusion_latency_ms.observe(duration)
        rrf_fusion_total.inc()


@contextmanager
def track_reranker_query():
    """Track reranker performance."""
    start_time = time.time()
    try:
        yield
    finally:
        duration = (time.time() - start_time) * 1000
        reranker_latency_ms.observe(duration)
        reranker_queries.inc()


@contextmanager
def track_llm_call(model: str):
    """Track LLM generation latency."""
    start_time = time.time()
    try:
        yield
    finally:
        duration = (time.time() - start_time) * 1000
        llm_generation_latency_ms.labels(model=model).observe(duration)
        llm_calls_total.labels(model=model).inc()


def record_retrieval_error(retriever_type: str, error_type: str):
    """Record retrieval error."""
    retrieval_errors.labels(
        retriever_type=retriever_type,
        error_type=error_type
    ).inc()


def record_llm_error(model: str, error_type: str):
    """Record LLM call error."""
    llm_errors.labels(
        model=model,
        error_type=error_type
    ).inc()


def record_llm_tokens(model: str, input_tokens: int, output_tokens: int):
    """Record LLM token usage."""
    llm_tokens_used.labels(
        model=model,
        token_type='input'
    ).inc(input_tokens)
    
    llm_tokens_used.labels(
        model=model,
        token_type='output'
    ).inc(output_tokens)


def record_retriever_docs(retriever_type: str, count: int):
    """Record number of documents retrieved."""
    retriever_documents_retrieved.labels(
        retriever_type=retriever_type
    ).observe(count)


def record_evaluation_score(metric: str, score: float):
    """Record evaluation metric score."""
    evaluation_ragas_score.labels(metric=metric).set(score)


def record_benchmark_result(baseline_type: str, metric: str, value: float):
    """Record benchmark comparison result."""
    evaluation_benchmark_results.labels(
        baseline_type=baseline_type,
        metric=metric
    ).set(value)


def get_metrics() -> bytes:
    """Get current metrics in Prometheus format."""
    return generate_latest(registry)
