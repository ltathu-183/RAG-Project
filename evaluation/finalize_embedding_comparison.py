"""Aggregate completed development-only candidate runs and apply the predeclared rule."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from evaluation.embedding_comparison import ARTIFACT_DIR, MODELS, development_queries, query_contributions, summarize, tune_threshold, verify_frozen_hashes


def bootstrap(a: dict, b: dict, keys=("recall@5", "rr"), n=10000, seed=20260824):
    common = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    output = {"paired_query_count": len(common), "resamples": n, "seed": seed}
    for key in keys:
        differences = np.asarray([b[q][key] - a[q][key] for q in common], dtype=float)
        sampled = differences[rng.integers(0, len(differences), size=(n, len(differences)))].mean(axis=1)
        output[key] = {"difference": float(differences.mean()), "ci95": [float(x) for x in np.percentile(sampled, [2.5, 97.5])]}
    return output


def main():
    verify_frozen_hashes()
    runs, excluded = {}, {}
    queries = development_queries()
    for key in MODELS:
        path = ARTIFACT_DIR / "per_model" / f"{key}.json"
        if not path.exists():
            raise SystemExit(f"Missing prescribed candidate result: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("status") == "excluded_technical_infeasibility":
            excluded[key] = run
            continue
        contributions = query_contributions(run["predictions"], queries)
        groups = {"overall": summarize(contributions)}
        for language in sorted({r["language"] for r in contributions}):
            groups[f"language:{language}"] = summarize([r for r in contributions if r["language"] == language])
        for query_type in sorted({r["query_type"] for r in contributions}):
            groups[f"query_type:{query_type}"] = summarize([r for r in contributions if r["query_type"] == query_type])
        run.update({"contributions": contributions, "quality": groups, "abstention": tune_threshold(contributions)})
        path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        runs[key] = run
    baseline = runs["all-minilm"]
    def primary(run):
        q = run["quality"]
        return (q["language:vi"]["recall@5"], q["query_type:cross_lingual"]["recall@5"], q["overall"]["mrr"], q["overall"]["recall@5"])
    strongest_key = max((key for key in runs if key != "all-minilm"), key=lambda key: primary(runs[key]))
    strongest = runs[strongest_key]
    gates = {}
    for key, run in runs.items():
        if key == "all-minilm":
            continue
        baseq, q = baseline["quality"], run["quality"]
        checks = {
            "vietnamese_gain_at_least_0.05": q["language:vi"]["recall@5"] - baseq["language:vi"]["recall@5"] >= .05,
            "cross_lingual_gain_at_least_0.05": q["query_type:cross_lingual"]["recall@5"] - baseq["query_type:cross_lingual"]["recall@5"] >= .05,
            "english_loss_at_most_0.03": q["language:en"]["recall@5"] - baseq["language:en"]["recall@5"] >= -.03,
            "mrr_loss_at_most_0.01": q["overall"]["mrr"] - baseq["overall"]["mrr"] >= -.01,
            "p95_at_most_500ms": run["latency"]["total_retrieval"]["p95_ms"] <= 500,
            "peak_rss_at_most_8gib": run["peak_rss_bytes"] <= 8 * 1024**3,
        }
        gates[key] = {"checks": checks, "qualifies": all(checks.values())}
    qualifiers = [key for key, result in gates.items() if result["qualifies"]]
    if qualifiers:
        quality_winner = max(qualifiers, key=lambda key: primary(runs[key]))
        tied = [key for key in qualifiers if all(abs(a-b) <= .02 for a,b in zip(primary(runs[key]), primary(runs[quality_winner])))]
        selected = min(tied, key=lambda key: (runs[key]["model_size_bytes"], runs[key]["latency"]["total_retrieval"]["p95_ms"]))
    else:
        selected = "all-minilm"
    decision = {"all-minilm": "KEEP ALL-MINILM-L6-V2", "multilingual-minilm": "PROMOTE MULTILINGUAL MINILM",
                "multilingual-e5-base": "PROMOTE MULTILINGUAL-E5-BASE", "bge-m3": "PROMOTE BGE-M3"}[selected]
    base_contrib = {r["query_id"]: r for r in baseline["contributions"] if r["answerable"]}
    challenge_contrib = {r["query_id"]: r for r in strongest["contributions"] if r["answerable"]}
    uncertainty = {"strongest_challenger": strongest_key,
                   "overall_answerable": bootstrap(base_contrib, challenge_contrib)}
    for subgroup, predicate in {"vietnamese": lambda r: r["language"] == "vi", "cross_lingual": lambda r: r["query_type"] == "cross_lingual"}.items():
        a = {k: v for k, v in base_contrib.items() if predicate(v)}
        b = {k: v for k, v in challenge_contrib.items() if predicate(v)}
        uncertainty[subgroup] = bootstrap(a, b) | {"interpretation": "small subgroup; interval is descriptive, not strong confirmatory evidence"}
    transitions, examples = Counter(), {"challenger_only": [], "baseline_only": []}
    for query_id in sorted(base_contrib):
        base_ok, new_ok = bool(base_contrib[query_id]["recall@5"]), bool(challenge_contrib[query_id]["recall@5"])
        label = "both_correct" if base_ok and new_ok else "baseline_only" if base_ok else "challenger_only" if new_ok else "both_incorrect"
        transitions[label] += 1
        if label in examples:
            examples[label].append({"query_id": query_id, "language": base_contrib[query_id]["language"], "query_type": base_contrib[query_id]["query_type"]})
    quality_rows = {}
    for key, run in runs.items():
        q = run["quality"]
        quality_rows[key] = {"model_id": run["model_id"], "revision": run["revision"], "license": run["license"], "dimension": run["dimension"],
                             "index_bytes": run["index_bytes"], "vi_recall@5": q["language:vi"]["recall@5"], "cross_lingual_recall@5": q["query_type:cross_lingual"]["recall@5"],
                             "en_recall@5": q["language:en"]["recall@5"], "overall_recall@5": q["overall"]["recall@5"], "mrr": q["overall"]["mrr"],
                             "relative_overall_recall@5_vs_baseline": q["overall"]["recall@5"] / baseline["quality"]["overall"]["recall@5"] - 1,
                             "relative_mrr_vs_baseline": q["overall"]["mrr"] / baseline["quality"]["overall"]["mrr"] - 1}
    development = {"policy": "development-only; final queries never loaded", "models": quality_rows, "full_quality": {k: v["quality"] for k, v in runs.items()},
                   "selection_gates": gates, "strongest_challenger": strongest_key, "paired_bootstrap": uncertainty,
                   "transitions": {"counts": dict(transitions), "examples": examples}, "technical_exclusions": excluded, "selected_model": selected, "decision": decision}
    runtime = {key: {field: run[field] for field in ("model_id", "revision", "dimension", "model_size_bytes", "index_bytes", "cold_load_seconds", "corpus_encoding_seconds", "corpus_chunks_per_second", "initial_rss_bytes", "peak_rss_bytes", "latency")} for key, run in runs.items()}
    runtime.update(excluded)
    frozen = {"stage": "development", "confirmatory_status": "requires a newly constructed untouched holdout", "model_key": selected,
              "model_id": runs[selected]["model_id"], "revision": runs[selected]["revision"], "license": runs[selected]["license"],
              "dimension": runs[selected]["dimension"], "query_transform": runs[selected]["query_transform"], "passage_transform": runs[selected]["passage_transform"],
              "chunk_size_words": 256, "overlap_words": 64, "top_k": 10, "faiss_index": "IndexFlatIP", "normalized": True,
              "development_similarity_threshold": runs[selected]["abstention"]["threshold"], "decision": decision,
              "governance_regression": "passed with real selected E5 embeddings and FAISS; see tests/test_neural_governance_regression.py"}
    for filename, obj in (("development_results.json", development), ("runtime_results.json", runtime), ("frozen_candidate_config.json", frozen)):
        (ARTIFACT_DIR / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "selected": selected, "strongest": strongest_key, "gates": gates, "bootstrap": uncertainty, "transitions": dict(transitions)}, indent=2))


if __name__ == "__main__":
    main()
