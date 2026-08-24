"""
Grafana dashboard JSON definitions for RAG pipeline monitoring.

Dashboards:
1. System Overview - CPU, Memory, Requests
2. Retriever Performance - Dense, Sparse, RRF latencies
3. LLM Metrics - Token usage, latency, costs
4. Evaluation Trends - RAGAS scores over time
"""

import json


def get_system_dashboard() -> dict:
    """System overview dashboard: CPU, Memory, Request metrics."""
    return {
        "dashboard": {
            "title": "RAG System Overview",
            "description": "System resource utilization and request metrics",
            "tags": ["rag", "system"],
            "timezone": "browser",
            "panels": [
                {
                    "id": 1,
                    "title": "CPU Usage",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "system_cpu_usage_percent",
                            "legendFormat": "CPU %"
                        }
                    ],
                    "yaxes": [{"format": "percent", "label": "Usage"}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0}
                },
                {
                    "id": 2,
                    "title": "Memory Usage",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "system_memory_usage_percent",
                            "legendFormat": "Memory %"
                        }
                    ],
                    "yaxes": [{"format": "percent", "label": "Usage"}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0}
                },
                {
                    "id": 3,
                    "title": "HTTP Requests/sec",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "rate(http_requests_total[5m])",
                            "legendFormat": "{{method}} {{endpoint}}"
                        }
                    ],
                    "yaxes": [{"format": "rps", "label": "Requests/sec"}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 8}
                },
                {
                    "id": 4,
                    "title": "Request Latency (P95)",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, http_request_duration_seconds)",
                            "legendFormat": "{{method}} {{endpoint}}"
                        }
                    ],
                    "yaxes": [{"format": "s", "label": "Latency"}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 8}
                }
            ]
        }
    }


def get_retriever_dashboard() -> dict:
    """Retriever performance dashboard: Dense, Sparse, RRF metrics."""
    return {
        "dashboard": {
            "title": "Retriever Performance",
            "description": "Dense, Sparse, and RRF fusion performance metrics",
            "tags": ["rag", "retriever"],
            "timezone": "browser",
            "panels": [
                {
                    "id": 1,
                    "title": "Dense Retriever Latency (ms)",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, dense_retriever_latency_ms)",
                            "legendFormat": "P95"
                        },
                        {
                            "expr": "histogram_quantile(0.50, dense_retriever_latency_ms)",
                            "legendFormat": "P50"
                        }
                    ],
                    "yaxes": [{"format": "ms", "label": "Latency"}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0}
                },
                {
                    "id": 2,
                    "title": "Sparse Retriever Latency (ms)",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, sparse_retriever_latency_ms)",
                            "legendFormat": "P95"
                        },
                        {
                            "expr": "histogram_quantile(0.50, sparse_retriever_latency_ms)",
                            "legendFormat": "P50"
                        }
                    ],
                    "yaxes": [{"format": "ms", "label": "Latency"}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0}
                },
                {
                    "id": 3,
                    "title": "RRF Fusion Latency (ms)",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "rrf_fusion_latency_ms",
                            "legendFormat": "Fusion time"
                        }
                    ],
                    "yaxes": [{"format": "ms", "label": "Latency"}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 8}
                },
                {
                    "id": 4,
                    "title": "Retriever Query Rate",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "rate(dense_retriever_queries_total[5m])",
                            "legendFormat": "Dense queries/sec"
                        },
                        {
                            "expr": "rate(sparse_retriever_queries_total[5m])",
                            "legendFormat": "Sparse queries/sec"
                        }
                    ],
                    "yaxes": [{"format": "rps", "label": "Queries/sec"}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 8}
                },
                {
                    "id": 5,
                    "title": "Total Hybrid Query Latency",
                    "type": "stat",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, rate(retriever_query_duration_seconds[5m]))",
                            "legendFormat": "P95 latency"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 16}
                },
                {
                    "id": 6,
                    "title": "Retrieval Errors",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "increase(retrieval_errors_total[5m])",
                            "legendFormat": "{{retriever_type}} - {{error_type}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 16}
                }
            ]
        }
    }


def get_llm_dashboard() -> dict:
    """LLM metrics dashboard: Token usage, latency, cost analysis."""
    return {
        "dashboard": {
            "title": "LLM Metrics",
            "description": "Language model performance and cost tracking",
            "tags": ["rag", "llm"],
            "timezone": "browser",
            "panels": [
                {
                    "id": 1,
                    "title": "LLM Generation Latency (P95)",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, llm_generation_latency_ms)",
                            "legendFormat": "{{model}}"
                        }
                    ],
                    "yaxes": [{"format": "ms", "label": "Latency"}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0}
                },
                {
                    "id": 2,
                    "title": "LLM Calls Rate",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "rate(llm_calls_total[5m])",
                            "legendFormat": "{{model}} calls/sec"
                        }
                    ],
                    "yaxes": [{"format": "rps", "label": "Calls/sec"}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0}
                },
                {
                    "id": 3,
                    "title": "Total Tokens Used",
                    "type": "stat",
                    "targets": [
                        {
                            "expr": "llm_tokens_used",
                            "legendFormat": "{{model}} - {{token_type}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 8}
                },
                {
                    "id": 4,
                    "title": "Average Tokens per Call",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "llm_tokens_used / llm_calls_total",
                            "legendFormat": "{{model}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 8}
                },
                {
                    "id": 5,
                    "title": "LLM Errors Rate",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "rate(llm_errors_total[5m])",
                            "legendFormat": "{{model}} - {{error_type}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 16}
                },
                {
                    "id": 6,
                    "title": "Input vs Output Tokens",
                    "type": "piechart",
                    "targets": [
                        {
                            "expr": "sum(llm_tokens_used)",
                            "legendFormat": "{{token_type}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 16}
                }
            ]
        }
    }


def get_evaluation_dashboard() -> dict:
    """Evaluation trends dashboard: RAGAS scores and benchmark results."""
    return {
        "dashboard": {
            "title": "Evaluation & Benchmarking",
            "description": "RAGAS metrics and benchmark comparison trends",
            "tags": ["rag", "evaluation"],
            "timezone": "browser",
            "panels": [
                {
                    "id": 1,
                    "title": "Context Precision",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "evaluation_ragas_score{metric='context_precision'}",
                            "legendFormat": "Context Precision"
                        }
                    ],
                    "yaxes": [{"format": "short", "min": 0, "max": 1}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0}
                },
                {
                    "id": 2,
                    "title": "Context Recall",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "evaluation_ragas_score{metric='context_recall'}",
                            "legendFormat": "Context Recall"
                        }
                    ],
                    "yaxes": [{"format": "short", "min": 0, "max": 1}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0}
                },
                {
                    "id": 3,
                    "title": "Faithfulness",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "evaluation_ragas_score{metric='faithfulness'}",
                            "legendFormat": "Faithfulness"
                        }
                    ],
                    "yaxes": [{"format": "short", "min": 0, "max": 1}],
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 8}
                },
                {
                    "id": 4,
                    "title": "Answer Relevancy",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "evaluation_ragas_score{metric='answer_relevancy'}",
                            "legendFormat": "Answer Relevancy"
                        }
                    ],
                    "yaxes": [{"format": "short", "min": 0, "max": 1}],
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 8}
                },
                {
                    "id": 5,
                    "title": "Benchmark: Naive vs Improved vs Hybrid",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "evaluation_benchmark_results{metric='context_precision'}",
                            "legendFormat": "{{baseline_type}}"
                        }
                    ],
                    "gridPos": {"h": 8, "w": 24, "x": 0, "y": 16}
                }
            ]
        }
    }


def export_dashboards_json() -> dict:
    """Export all dashboards as JSON for import into Grafana."""
    return {
        "dashboards": [
            get_system_dashboard(),
            get_retriever_dashboard(),
            get_llm_dashboard(),
            get_evaluation_dashboard()
        ],
        "meta": {
            "exported_at": "2026-06-03T00:00:00Z",
            "version": "1.0"
        }
    }
