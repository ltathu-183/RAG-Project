# Reliable local-first bilingual RAG demonstrator

**Status: Portfolio-ready; E5 retrieval validated, abstention threshold requires future recalibration.**

This repository demonstrates evaluation-oriented retrieval over English and Vietnamese financial documents. A realistic benchmark exposed MiniLM's multilingual weakness; a controlled development comparison selected multilingual E5; and a new, frozen confirmatory holdout showed that the retrieval gain generalized while the abstention threshold did not transfer cleanly.

## Confirmatory evidence

The one-shot holdout contained 74 questions over nine processed official public-finance sources. It was frozen before either the selected model or the predeclared control was run.

| Metric | MiniLM | E5 |
|---|---:|---:|
| Recall@5 | 0.406 | **0.766** |
| MRR | 0.271 | **0.602** |
| EN Recall@5 | 0.152 | **0.667** |
| VI Recall@5 | 0.677 | **0.871** |
| Cross-lingual Recall@5 | 0.083 | **0.417** |

E5 improved Recall@5 by **+0.359**; paired 95% bootstrap CI **[+0.219, +0.500]**. The more-than-fivefold cross-lingual improvement is substantial, but 0.417 remains the largest quality gap. The other dominant failures involve competing table/year rows and numeric/year discrimination.

The frozen development threshold remained conservative on confirmation, producing zero false acceptance but rejecting 43.8% of answerable queries (56.3% coverage). It therefore failed the predeclared 70% coverage gate. The retrieval model remains selected, but this configuration is not claimed as fully confirmed or production-ready.

Full evidence: [confirmatory evaluation](reports/CONFIRMATORY_EVALUATION.md), [failure analysis](reports/CONFIRMATORY_FAILURE_ANALYSIS.md), and [project status](PROJECT_STATUS.md).

## Reliability and governance

```text
Async ingestion -> SHA-256 idempotency -> crash recovery
                -> atomic FAISS snapshot + provenance
Query           -> authorization-aware retrieval -> frozen threshold
                -> grounded evidence or explicit abstention -> safe audit event
```

The test suite covers duplicate ingestion, orphan recovery, bounded retries, incompatible snapshots, owner/role/group/classification authorization, denied-evidence abstention, and audit records without raw query or document content. See [reliability](reports/RELIABILITY.md) and [governance](reports/GOVERNANCE.md).

## Frozen retrieval protocol

- Encoder: `intfloat/multilingual-e5-base`
- Revision: `d128750597153bb5987e10b1c3493a34e5a4502a`
- Encoding: `query:` and `passage:` prefixes, 768 dimensions, L2 normalization
- Index/search: FAISS `IndexFlatIP`, top 10
- Chunking: 256 tokens with 64-token overlap
- Frozen threshold: `0.8610537052154541`
- Runtime: CPU only, four Torch threads

No model, chunking, top-k, prefix, threshold, reranking, or hybrid-search parameter changed during confirmation. The development Recall@5 of 0.989 records the selection process only; it is not the headline quality estimate.

## Performance and scope

On 200 warm single-query runs, total retrieval latency was 89.7 ms p50, **107.7 ms p95**, and 124.7 ms p99. The benchmark used Windows, an 8-logical-core Intel CPU, 17 GB RAM, no GPU, and excludes HTTP, database, and LLM generation. Peak process RSS was 2.66 GiB. See [performance details](reports/PERFORMANCE.md).

The older fictional benchmark with Recall/MRR 1.000 is retained only as a **synthetic correctness smoke test**. It is not representative retrieval evidence.

## Reproduce tests

```powershell
python -m venv .venv-neural
.venv-neural\Scripts\python.exe -m pip install -r requirements-retrieval.txt
$env:DEBUG = "false"
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:HF_HUB_OFFLINE = "1"
.venv-neural\Scripts\python.exe -m pytest -q
.venv-neural\Scripts\python.exe evaluation\validate_confirmatory.py
```

The final isolated-environment test result is **28 passed**. Raw publisher files remain local when redistribution terms are unclear; manifests retain URLs, checksums, processing status, language, date, and document type.

The confirmatory holdout has been consumed. Further embedding, chunking, threshold, reranking, or retrieval changes require genuinely new untouched evaluation data.
