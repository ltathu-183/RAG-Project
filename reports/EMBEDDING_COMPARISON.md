# Embedding comparison

> Scope: model selection used the 104 development queries only. The existing 46-query final set was never loaded by the comparison runner.

## Predeclared protocol

The selection and abstention rules were committed to `artifacts/embedding_comparison/experiment_protocol.json` before challenger results. Corpus, 5,372 chunk boundaries/IDs, labels, normalized dense retrieval, FAISS IndexFlatIP, and top-k 10 remained fixed.

E5 used `query: ` and `passage: ` prefixes for every language. MiniLM used identity SentenceTransformers encoding. BGE-M3 was configured for normalized dense encoding but excluded after its first measured CPU batch proved infeasible. All revisions were pinned before execution.

## Quality and cost frontier

| Model | VI R@5 | Cross R@5 | EN R@5 | Overall R@5 | MRR | p95 retrieval | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all-minilm` | 0.400 | 0.200 | 0.699 | 0.634 | 0.374 | 43.94 ms | 800.5 MiB |
| `multilingual-minilm` | 0.550 | 0.400 | 0.466 | 0.484 | 0.293 | 51.91 ms | 1190.9 MiB |
| `multilingual-e5-base` | 1.000 | 1.000 | 0.986 | 0.989 | 0.796 | 115.42 ms | 2788.7 MiB |
| `bge-m3` | — | — | — | — | — | not completed | >= 2639.4 MiB |

## Full development quality

### all-minilm

Chunk Recall@1/3/5/10: 0.215 / 0.505 / 0.634 / 0.667. Document Recall@1/5/10: 0.871 / 0.935 / 0.935. MRR: 0.374; nDCG@5: 0.525.

| Query type | n answerable | Chunk R@5 | MRR |
|---|---:|---:|---:|
| ambiguous | 2 | 1.000 | 0.375 |
| cross_lingual | 15 | 0.200 | 0.146 |
| factual | 19 | 0.526 | 0.320 |
| hard_negative | 20 | 0.750 | 0.452 |
| paraphrase | 16 | 0.812 | 0.382 |
| table | 21 | 0.762 | 0.506 |
| unanswerable | 0 | — | — |

### multilingual-minilm

Chunk Recall@1/3/5/10: 0.183 / 0.366 / 0.484 / 0.527. Document Recall@1/5/10: 0.968 / 1.000 / 1.000. MRR: 0.293; nDCG@5: 0.381.

| Query type | n answerable | Chunk R@5 | MRR |
|---|---:|---:|---:|
| ambiguous | 2 | 1.000 | 0.667 |
| cross_lingual | 15 | 0.400 | 0.356 |
| factual | 19 | 0.368 | 0.211 |
| hard_negative | 20 | 0.600 | 0.364 |
| paraphrase | 16 | 0.500 | 0.297 |
| table | 21 | 0.476 | 0.218 |
| unanswerable | 0 | — | — |

### multilingual-e5-base

Chunk Recall@1/3/5/10: 0.656 / 0.978 / 0.989 / 0.989. Document Recall@1/5/10: 1.000 / 1.000 / 1.000. MRR: 0.796; nDCG@5: 0.911.

| Query type | n answerable | Chunk R@5 | MRR |
|---|---:|---:|---:|
| ambiguous | 2 | 1.000 | 1.000 |
| cross_lingual | 15 | 1.000 | 0.836 |
| factual | 19 | 1.000 | 0.816 |
| hard_negative | 20 | 1.000 | 0.767 |
| paraphrase | 16 | 1.000 | 0.792 |
| table | 21 | 0.952 | 0.762 |
| unanswerable | 0 | — | — |

## Runtime

| Model | Cold load | Corpus encode | Chunks/s | Query p50/p95/p99 | Search p50/p95/p99 | Total p50/p95/p99 | Model disk | Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all-minilm` | 1.51s | 392.7s | 13.68 | 23.25/42.27/105.03 ms | 0.89/1.27/1.84 ms | 24.10/43.94/106.95 ms | 87.3 MiB | 7.9 MiB |
| `multilingual-minilm` | 1.90s | 394.8s | 13.61 | 38.74/51.05/69.95 ms | 0.81/1.07/1.26 ms | 39.53/51.91/70.97 ms | 476.4 MiB | 7.9 MiB |
| `multilingual-e5-base` | 2.22s | 1710.3s | 3.14 | 91.45/114.00/141.82 ms | 1.44/1.88/2.07 ms | 92.82/115.42/143.65 ms | 1103.1 MiB | 15.7 MiB |
| `bge-m3` | 5.84s | projected 48904.8s | — | — | — | — | 2208.2 MiB | 21.0 MiB projected |

All latency distributions contain 500 warm single-query runs after 20 warmups, with four Torch threads. Total retrieval includes query embedding and FAISS search, and excludes HTTP, database, and LLM latency.

## Paired uncertainty

- overall_answerable (n=93): Recall@5 difference +0.355, 95% CI [+0.258, +0.462]; reciprocal-rank difference +0.422, 95% CI [+0.327, +0.516].
- vietnamese (n=20): Recall@5 difference +0.600, 95% CI [+0.400, +0.800]; reciprocal-rank difference +0.604, 95% CI [+0.407, +0.787].
- cross_lingual (n=15): Recall@5 difference +0.800, 95% CI [+0.600, +1.000]; reciprocal-rank difference +0.689, 95% CI [+0.454, +0.891].

Vietnamese and cross-lingual subgroup intervals are descriptive because their samples are small.

## Abstention

- `all-minilm` threshold 0.629816: coverage 0.903, correct abstention 1.000, false acceptance 0.000, false rejection 0.097.
- `multilingual-minilm` threshold 0.675510: coverage 0.720, correct abstention 1.000, false acceptance 0.000, false rejection 0.280.
- `multilingual-e5-base` threshold 0.861054: coverage 0.989, correct abstention 1.000, false acceptance 0.000, false rejection 0.011.

Thresholds were selected independently on development data using the predeclared balanced-accuracy objective; raw retrieval metrics do not apply threshold filtering.

## Licenses and protocol sources

- [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2): Apache-2.0.
- [multilingual E5 base](https://huggingface.co/intfloat/multilingual-e5-base): MIT; its model card requires `query:`/`passage:` prefixes for asymmetric retrieval.
- [BGE-M3](https://huggingface.co/BAAI/bge-m3): MIT; the candidate was restricted to normalized dense retrieval—no sparse, multi-vector, reranking, or hybrid component.

## Governance

The 25-test suite passed, including real selected E5 embeddings with FAISS authorization filtering, lower-ranked authorized evidence retention, deny-all behavior, safe audit fields, and no-evidence abstention without LLM generation.

## Decision

**PROMOTE MULTILINGUAL-E5-BASE**

Selected development configuration: `intfloat/multilingual-e5-base` at revision `d128750597153bb5987e10b1c3493a34e5a4502a`, threshold 0.861054.

The embedding model is promoted at the development stage. Confirmatory evaluation requires a newly constructed, untouched query holdout.

The existing baseline final artifact and its headline metrics remain unchanged.
