"""Benchmark the dependency-free evaluation retriever; does not benchmark FAISS or generation."""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.evaluate_retrieval import build_index, load_jsonl, rank


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = int(position); high = min(low + 1, len(ordered) - 1); weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def memory_bytes():
    try:
        import psutil
        return psutil.virtual_memory().total
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--output", default="artifacts/benchmarks/latency.json")
    args = parser.parse_args()
    corpus = load_jsonl("evaluation/corpus.jsonl")
    examples = load_jsonl("evaluation/dataset.jsonl")
    start = time.perf_counter(); idf, vectors = build_index(corpus)
    index_build_ms = (time.perf_counter() - start) * 1000
    timings = []
    for i in range(args.samples + 20):
        query = examples[i % len(examples)]["query"]
        start = time.perf_counter(); rank(query, corpus, idf, vectors)
        elapsed = (time.perf_counter() - start) * 1000
        if i >= 20: timings.append(elapsed)
    result = {
        "benchmark_scope": "lexical retrieval excluding API, FAISS, neural embedding, metadata DB, and LLM",
        "backend": "stdlib_tfidf_cosine_baseline", "sample_count": len(timings),
        "corpus_documents": len(corpus), "chunk_count": len(corpus), "warmup_count": 20,
        "latency_ms": {"mean": statistics.fmean(timings), "p50": percentile(timings, 50),
                       "p95": percentile(timings, 95), "p99": percentile(timings, 99)},
        "index_build_ms": index_build_ms,
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
                        "ram_bytes": memory_bytes()},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
