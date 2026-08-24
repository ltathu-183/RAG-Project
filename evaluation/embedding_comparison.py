"""Development-only, model-aware dense embedding comparison utilities."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "embedding_comparison"

MODELS = {
    "all-minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "license": "apache-2.0", "dimension": 384, "protocol": "symmetric"},
    "multilingual-minilm": {"id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", "license": "apache-2.0", "dimension": 384, "protocol": "symmetric"},
    "multilingual-e5-base": {"id": "intfloat/multilingual-e5-base", "revision": "d128750597153bb5987e10b1c3493a34e5a4502a", "license": "mit", "dimension": 768, "protocol": "e5"},
    "bge-m3": {"id": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181", "license": "mit", "dimension": 1024, "protocol": "symmetric_dense"},
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def development_queries(path: Path | None = None) -> list[dict]:
    rows = load_jsonl(path or ROOT / "evaluation" / "public_finance_queries.jsonl")
    selected = [row for row in rows if row["split"] == "development"]
    assert len(selected) == 104 and all(row["split"] != "final" for row in selected)
    return selected


def frozen_chunks() -> list[dict]:
    from evaluation.evaluate_public_finance_neural import split_chunks
    base = load_jsonl(ROOT / "evaluation" / "public_finance_corpus" / "chunks.jsonl")
    chunks = split_chunks(base, 256, 64)
    assert len(chunks) == 5372 and len({c["chunk_id"] for c in chunks}) == len(chunks)
    return chunks


def transform_texts(key: str, texts: list[str], kind: str) -> list[str]:
    protocol = MODELS[key]["protocol"]
    if protocol == "e5":
        prefix = "query: " if kind == "query" else "passage: "
        return [prefix + text for text in texts]
    return list(texts)


def verify_frozen_hashes() -> None:
    recorded = json.loads((ARTIFACT_DIR / "baseline_provenance.json").read_text(encoding="utf-8"))["sha256"]
    for relative, expected in recorded.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Frozen baseline changed: {relative}: {actual} != {expected}")


def reciprocal_rank(parent_ids: list[str], relevant: set[str]) -> float:
    return next((1 / rank for rank, cid in enumerate(parent_ids, 1) if cid in relevant), 0.0)


def dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))


def query_contributions(records: list[dict], queries: list[dict]) -> list[dict]:
    by_id = {q["query_id"]: q for q in queries}
    out = []
    for record in records:
        q = by_id[record["query_id"]]
        parents, docs = record["parent_chunk_ids"], record["document_ids"]
        relevant, relevant_docs = set(q["relevant_chunk_ids"]), set(q["relevant_document_ids"])
        grades = q["graded_relevance"]
        unique_parents = list(dict.fromkeys(parents))
        observed = [grades.get(cid, 0) for cid in unique_parents[:5]]
        ideal = sorted(grades.values(), reverse=True)[:5]
        out.append({"query_id": q["query_id"], "answerable": q["answerable"], "language": q["language"], "query_type": q["query_type"],
                    "top_score": record["scores"][0], "recall@1": float(bool(set(parents[:1]) & relevant)),
                    "recall@3": float(bool(set(parents[:3]) & relevant)), "recall@5": float(bool(set(parents[:5]) & relevant)),
                    "recall@10": float(bool(set(parents[:10]) & relevant)), "document_recall@1": float(bool(set(docs[:1]) & relevant_docs)),
                    "document_recall@5": float(bool(set(docs[:5]) & relevant_docs)), "document_recall@10": float(bool(set(docs[:10]) & relevant_docs)),
                    "rr": reciprocal_rank(parents, relevant), "ndcg@5": dcg(observed) / dcg(ideal) if dcg(ideal) else 0.0})
    return out


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    result = {"query_count": len(rows), "answerable_count": len(answerable)}
    if not answerable:
        return result
    for key in ("recall@1", "recall@3", "recall@5", "recall@10", "document_recall@1", "document_recall@5", "document_recall@10", "rr", "ndcg@5"):
        result[{"rr": "mrr"}.get(key, key)] = float(np.mean([r[key] for r in answerable]))
    return result


def tune_threshold(rows: list[dict]) -> dict:
    thresholds = sorted({-1.0, 1.0, *(r["top_score"] for r in rows)})
    candidates = []
    for threshold in thresholds:
        ans = [r for r in rows if r["answerable"]]
        unans = [r for r in rows if not r["answerable"]]
        coverage = np.mean([r["top_score"] >= threshold for r in ans])
        rejection = np.mean([r["top_score"] < threshold for r in unans])
        far, frr = 1 - rejection, 1 - coverage
        candidates.append(((coverage + rejection) / 2, -far, -frr, threshold, coverage, rejection))
    best = max(candidates)
    return {"threshold": best[3], "balanced_accuracy": best[0], "answerable_coverage": best[4], "correct_abstention": best[5], "false_acceptance": -best[1], "false_rejection": -best[2]}


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values), p))
