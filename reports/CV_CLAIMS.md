# CV-safe claims

## Architecture claim

> Built an offline-first bilingual financial-document retrieval system with idempotent asynchronous ingestion, staged FAISS snapshots, authorization-aware search, explicit abstention, and content-safe audit logging.

Evidence: `pytest -q` (28 passed), `reports/RELIABILITY.md`, and the governance regression tests. Limitation: request roles are not authenticated IAM claims, FAISS/SQLite updates are not one transaction, and the repository is an evaluation demonstrator rather than a production deployment.

## Confirmatory evaluation claim

> Benchmarked pinned MiniLM and multilingual E5 dense retrieval on a newly frozen 74-query English/Vietnamese public-finance holdout; E5 achieved 0.766 chunk Recall@5 and 0.602 MRR versus 0.406 and 0.271 for MiniLM.

Evidence: `artifacts/confirmation/confirmation_summary.json` and `reports/CONFIRMATORY_EVALUATION.md`. The E5 Recall@5 advantage was +0.359 with a paired 95% bootstrap interval of +0.219 to +0.500. Limitations: nine sources processed successfully, labels were reviewed by the same evaluator rather than independent annotators, cross-lingual n=12, and the frozen threshold produced only 56.3% answerable coverage.

## Latency claim

> Measured multilingual E5 CPU retrieval latency of p50 89.73 ms and p95 107.74 ms over 200 warm runs on the frozen confirmatory index, including query embedding, FAISS search, and in-memory metadata/governance filtering.

Evidence: `artifacts/confirmation/e5_raw_result.json`. Hardware: Windows, Intel 8 logical CPUs, 17.0 GB RAM, no GPU, four Torch threads. Peak RSS was 2.66 GiB. Limitation: excludes HTTP, database, and LLM generation.

## Development-process claim

> Selected multilingual E5 through a controlled development-only comparison, then evaluated it once on a newly frozen untouched holdout without changing the model, chunking, retrieval depth, prefixes, or abstention threshold.

Evidence: `artifacts/embedding_comparison/experiment_protocol.json`, `artifacts/confirmation/confirmatory_protocol.json`, and `artifacts/confirmation/frozen_confirmatory_manifest.json`.

Do not claim full canonical confirmation, production readiness, Techcombank representativeness, near-perfect multilingual retrieval, or use the 0.989 development Recall@5 as a headline numerical result. The CV-safe decision is: development gain partially generalizes; keep E5 with calibration limitations.
