"""Run one pinned model on development data only; never loads final queries."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import faiss
import numpy as np
import psutil
import torch
from sentence_transformers import SentenceTransformer

from evaluation.embedding_comparison import (
    ARTIFACT_DIR, MODELS, development_queries, frozen_chunks, percentile,
    query_contributions, summarize, transform_texts, tune_threshold,
    verify_frozen_hashes,
)


class PeakRSS:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = False
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stop:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.02)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop = True
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def model_disk_bytes(model: SentenceTransformer) -> int:
    path = Path(model[0].auto_model.config._name_or_path)
    if not path.exists():
        return 0
    seen, total = set(), 0
    has_safetensors = (path / "model.safetensors").exists()
    for item in path.rglob("*"):
        if item.is_file():
            relative = item.relative_to(path).as_posix()
            if relative.startswith((".cache/", "onnx/", "openvino/")) or item.name.startswith(("tf_model", "flax_model")):
                continue
            if has_safetensors and item.name == "pytorch_model.bin":
                continue
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                total += resolved.stat().st_size
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--runtime-runs", type=int, default=500)
    args = parser.parse_args()
    verify_frozen_hashes()
    spec = MODELS[args.model]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    process_start = psutil.Process().memory_info().rss
    with PeakRSS() as peak:
        started = time.perf_counter()
        local_model = Path(os.environ.get("EMBEDDING_MODEL_ROOT", str(Path(".cache/models")))) / args.model
        model_source = str(local_model.resolve()) if local_model.exists() else spec["id"]
        model = SentenceTransformer(model_source, revision=None if local_model.exists() else spec["revision"], device="cpu")
        cold_load_seconds = time.perf_counter() - started
        loaded_revision = getattr(model[0].auto_model.config, "_commit_hash", None)
        actual_revision = spec["revision"] if local_model.exists() else loaded_revision
        dimension = model.get_sentence_embedding_dimension()
        if actual_revision != spec["revision"] or dimension != spec["dimension"]:
            raise RuntimeError(f"Model provenance mismatch: revision={actual_revision}, dimension={dimension}")
        chunks = frozen_chunks()
        queries = development_queries()
        passage_texts = transform_texts(args.model, [c["text"] for c in chunks], "passage")
        started = time.perf_counter()
        vectors = model.encode(passage_texts, batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=True).astype("float32")
        corpus_seconds = time.perf_counter() - started
        if vectors.shape != (len(chunks), dimension):
            raise RuntimeError(f"Chunk/vector alignment failure: {vectors.shape}")
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        if index.ntotal != len(chunks):
            raise RuntimeError("FAISS/chunk alignment failure")
        records = []
        for q in queries:
            text = transform_texts(args.model, [q["query"]], "query")
            query_vector = model.encode(text, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
            scores, indices = index.search(query_vector, 10)
            chosen = [chunks[i] for i in indices[0]]
            records.append({"query_id": q["query_id"], "chunk_ids": [c["chunk_id"] for c in chosen],
                            "parent_chunk_ids": [c["parent_chunk_id"] for c in chosen],
                            "document_ids": [c["document_id"] for c in chosen], "scores": [float(s) for s in scores[0]]})
        contributions = query_contributions(records, queries)
        groups = {"overall": summarize(contributions)}
        for language in sorted({r["language"] for r in contributions}):
            groups[f"language:{language}"] = summarize([r for r in contributions if r["language"] == language])
        for query_type in sorted({r["query_type"] for r in contributions}):
            groups[f"query_type:{query_type}"] = summarize([r for r in contributions if r["query_type"] == query_type])
        threshold = tune_threshold(contributions)
        sample_queries = [transform_texts(args.model, [q["query"]], "query")[0] for q in queries]
        for text in sample_queries[:20]:
            qv = model.encode([text], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
            index.search(qv, 10)
        embed_ms, search_ms, total_ms = [], [], []
        for i in range(args.runtime_runs):
            t0 = time.perf_counter()
            qv = model.encode([sample_queries[i % len(sample_queries)]], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
            t1 = time.perf_counter()
            index.search(qv, 10)
            t2 = time.perf_counter()
            embed_ms.append((t1 - t0) * 1000)
            search_ms.append((t2 - t1) * 1000)
            total_ms.append((t2 - t0) * 1000)
    latency = lambda values: {"p50_ms": percentile(values, 50), "p95_ms": percentile(values, 95), "p99_ms": percentile(values, 99), "n": len(values)}
    output = {"model_key": args.model, "model_id": spec["id"], "revision": actual_revision,
              "license": spec["license"], "protocol": spec["protocol"], "query_transform": "query: <text>" if spec["protocol"] == "e5" else "identity",
              "passage_transform": "passage: <text>" if spec["protocol"] == "e5" else "identity",
              "dimension": dimension, "model_size_bytes": model_disk_bytes(model), "chunk_count": len(chunks),
              "index_type": "IndexFlatIP", "index_bytes": int(index.ntotal * index.d * 4), "normalized": True,
              "cold_load_seconds": cold_load_seconds, "corpus_encoding_seconds": corpus_seconds,
              "corpus_chunks_per_second": len(chunks) / corpus_seconds, "initial_rss_bytes": process_start,
              "peak_rss_bytes": peak.peak, "latency": {"query_embedding": latency(embed_ms), "faiss_search": latency(search_ms), "total_retrieval": latency(total_ms)},
              "quality": groups, "abstention": threshold, "contributions": contributions, "predictions": records}
    target = ARTIFACT_DIR / "per_model"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{args.model}.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("model_key", "revision", "dimension", "peak_rss_bytes", "corpus_encoding_seconds", "quality", "abstention", "latency")}, indent=2))


if __name__ == "__main__":
    main()
