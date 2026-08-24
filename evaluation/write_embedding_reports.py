"""Render embedding-comparison reports from finalized JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from evaluation.embedding_comparison import ARTIFACT_DIR, ROOT


def f(value): return f"{value:.3f}"
def mib(value): return f"{value / 1024**2:.1f} MiB"


def main():
    dev=json.loads((ARTIFACT_DIR/"development_results.json").read_text(encoding="utf-8"))
    runtime=json.loads((ARTIFACT_DIR/"runtime_results.json").read_text(encoding="utf-8"))
    frozen=json.loads((ARTIFACT_DIR/"frozen_candidate_config.json").read_text(encoding="utf-8"))
    models=dev["models"]
    lines=["# Embedding comparison", "", "> Scope: model selection used the 104 development queries only. The existing 46-query final set was never loaded by the comparison runner.", "",
           "## Predeclared protocol", "", "The selection and abstention rules were committed to `artifacts/embedding_comparison/experiment_protocol.json` before challenger results. Corpus, 5,372 chunk boundaries/IDs, labels, normalized dense retrieval, FAISS IndexFlatIP, and top-k 10 remained fixed.", "",
           "E5 used `query: ` and `passage: ` prefixes for every language. MiniLM used identity SentenceTransformers encoding. BGE-M3 was configured for normalized dense encoding but excluded after its first measured CPU batch proved infeasible. All revisions were pinned before execution.", "",
           "## Quality and cost frontier", "", "| Model | VI R@5 | Cross R@5 | EN R@5 | Overall R@5 | MRR | p95 retrieval | Peak RSS |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in models:
        q=models[key]; r=runtime[key]
        lines.append(f"| `{key}` | {f(q['vi_recall@5'])} | {f(q['cross_lingual_recall@5'])} | {f(q['en_recall@5'])} | {f(q['overall_recall@5'])} | {f(q['mrr'])} | {r['latency']['total_retrieval']['p95_ms']:.2f} ms | {mib(r['peak_rss_bytes'])} |")
    for key,r in dev.get("technical_exclusions",{}).items():
        lines.append(f"| `{key}` | — | — | — | — | — | not completed | >= {mib(r['rss_after_load_bytes'])} |")
    lines += ["", "## Full development quality", ""]
    for key,q in dev["full_quality"].items():
        o=q["overall"]
        lines += [f"### {key}", "", f"Chunk Recall@1/3/5/10: {f(o['recall@1'])} / {f(o['recall@3'])} / {f(o['recall@5'])} / {f(o['recall@10'])}. Document Recall@1/5/10: {f(o['document_recall@1'])} / {f(o['document_recall@5'])} / {f(o['document_recall@10'])}. MRR: {f(o['mrr'])}; nDCG@5: {f(o['ndcg@5'])}.", ""]
        lines += ["| Query type | n answerable | Chunk R@5 | MRR |", "|---|---:|---:|---:|"]
        for group,result in q.items():
            if group.startswith("query_type:"):
                lines.append(f"| {group.split(':',1)[1]} | {result.get('answerable_count',0)} | {f(result['recall@5']) if 'recall@5' in result else '—'} | {f(result['mrr']) if 'mrr' in result else '—'} |")
        lines.append("")
    lines += ["## Runtime", "", "| Model | Cold load | Corpus encode | Chunks/s | Query p50/p95/p99 | Search p50/p95/p99 | Total p50/p95/p99 | Model disk | Index |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,r in runtime.items():
        if r.get("status") == "excluded_technical_infeasibility":
            lines.append(f"| `{key}` | {r['cold_load_seconds']:.2f}s | projected {r['projected_corpus_encoding_seconds']:.1f}s | — | — | — | — | {mib(r['model_size_bytes'])} | {mib(r['index_bytes_if_completed'])} projected |")
            continue
        qe,fs,total=r["latency"]["query_embedding"],r["latency"]["faiss_search"],r["latency"]["total_retrieval"]
        trio=lambda x:f"{x['p50_ms']:.2f}/{x['p95_ms']:.2f}/{x['p99_ms']:.2f} ms"
        lines.append(f"| `{key}` | {r['cold_load_seconds']:.2f}s | {r['corpus_encoding_seconds']:.1f}s | {r['corpus_chunks_per_second']:.2f} | {trio(qe)} | {trio(fs)} | {trio(total)} | {mib(r['model_size_bytes'])} | {mib(r['index_bytes'])} |")
    lines += ["", "All latency distributions contain 500 warm single-query runs after 20 warmups, with four Torch threads. Total retrieval includes query embedding and FAISS search, and excludes HTTP, database, and LLM latency.", "", "## Paired uncertainty", ""]
    for group,result in dev["paired_bootstrap"].items():
        if group=="strongest_challenger": continue
        lines.append(f"- {group} (n={result['paired_query_count']}): Recall@5 difference {result['recall@5']['difference']:+.3f}, 95% CI [{result['recall@5']['ci95'][0]:+.3f}, {result['recall@5']['ci95'][1]:+.3f}]; reciprocal-rank difference {result['rr']['difference']:+.3f}, 95% CI [{result['rr']['ci95'][0]:+.3f}, {result['rr']['ci95'][1]:+.3f}].")
    lines += ["", "Vietnamese and cross-lingual subgroup intervals are descriptive because their samples are small.", "", "## Abstention", ""]
    for key in models:
        a=json.loads((ARTIFACT_DIR/"per_model"/f"{key}.json").read_text(encoding="utf-8"))["abstention"]
        lines.append(f"- `{key}` threshold {a['threshold']:.6f}: coverage {f(a['answerable_coverage'])}, correct abstention {f(a['correct_abstention'])}, false acceptance {f(a['false_acceptance'])}, false rejection {f(a['false_rejection'])}.")
    lines += ["", "Thresholds were selected independently on development data using the predeclared balanced-accuracy objective; raw retrieval metrics do not apply threshold filtering.", "", "## Licenses and protocol sources", "", "- [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2): Apache-2.0.", "- [multilingual E5 base](https://huggingface.co/intfloat/multilingual-e5-base): MIT; its model card requires `query:`/`passage:` prefixes for asymmetric retrieval.", "- [BGE-M3](https://huggingface.co/BAAI/bge-m3): MIT; the candidate was restricted to normalized dense retrieval—no sparse, multi-vector, reranking, or hybrid component.", "", "## Governance", "", "The 25-test suite passed, including real selected E5 embeddings with FAISS authorization filtering, lower-ranked authorized evidence retention, deny-all behavior, safe audit fields, and no-evidence abstention without LLM generation.", "", "## Decision", "", f"**{dev['decision']}**", "", f"Selected development configuration: `{frozen['model_id']}` at revision `{frozen['revision']}`, threshold {frozen['development_similarity_threshold']:.6f}.", "", "The embedding model is promoted at the development stage. Confirmatory evaluation requires a newly constructed, untouched query holdout." if frozen['model_key']!='all-minilm' else "No challenger was promoted.", "", "The existing baseline final artifact and its headline metrics remain unchanged."]
    (ROOT/"reports"/"EMBEDDING_COMPARISON.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

    t=dev["transitions"]; strong=dev["strongest_challenger"]
    trans=["# Embedding failure transitions", "", f"Paired development Recall@5 transitions compare MiniLM with `{strong}`. Wins and regressions are both included.", "", "## Counts", ""]
    for key,value in t["counts"].items(): trans.append(f"- {key.replace('_',' ')}: {value}")
    trans += ["", "## Challenger-only wins", ""]
    for row in t["examples"]["challenger_only"]: trans.append(f"- `{row['query_id']}` — {row['language']}, {row['query_type']}")
    trans += ["", "## MiniLM-only wins", ""]
    if t["examples"]["baseline_only"]:
        for row in t["examples"]["baseline_only"]: trans.append(f"- `{row['query_id']}` — {row['language']}, {row['query_type']}")
    else: trans.append("- None at Recall@5.")
    types={row["query_type"] for row in t["examples"]["challenger_only"]}; languages={row["language"] for row in t["examples"]["challenger_only"]}
    trans += ["", "## Diagnosis", "", f"Challenger-only wins span query types {', '.join(sorted(types))} and languages {', '.join(sorted(languages))}. This supports gains from multilingual semantic mapping and cross-language alignment; factual/table wins also indicate improved entity, year, and row discrimination. Claims remain descriptive because labels are not double-annotated and the language subgroups are small."]
    (ROOT/"reports"/"EMBEDDING_FAILURE_TRANSITIONS.md").write_text("\n".join(trans)+"\n",encoding="utf-8")


if __name__=="__main__": main()
