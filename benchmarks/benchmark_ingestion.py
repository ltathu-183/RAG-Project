"""Measure synthetic corpus serialization/tokenization throughput, not PDF parsing or embeddings."""
import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from evaluation.evaluate_retrieval import load_jsonl, tokens


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output", default="artifacts/benchmarks/ingestion.json"); args = parser.parse_args()
    corpus = load_jsonl("evaluation/corpus.jsonl"); durations=[]; chunk_count=0
    start_all=time.perf_counter()
    for _ in range(args.iterations):
        started=time.perf_counter()
        for row in corpus: tokens(row["text"]); chunk_count += 1
        durations.append(time.perf_counter()-started)
    elapsed=time.perf_counter()-start_all
    result={"benchmark_scope":"synthetic text tokenization only; excludes parsing, neural embedding, and FAISS update",
            "documents_processed":len(corpus)*args.iterations,"chunks_processed":chunk_count,
            "documents_per_minute":len(corpus)*args.iterations/elapsed*60,
            "chunks_per_second":chunk_count/elapsed,"elapsed_seconds":elapsed,
            "iterations":args.iterations,"python":platform.python_version(),
            "created_at":datetime.now(timezone.utc).isoformat()}
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__ == "__main__": main()
