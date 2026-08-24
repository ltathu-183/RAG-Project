# Project status

## Current decision

**Portfolio-ready; E5 retrieval validated, abstention threshold requires future recalibration.**

The frozen confirmatory evaluation supports keeping `intfloat/multilingual-e5-base`: Recall@5 improved from 0.406 to 0.766 and MRR from 0.271 to 0.602 over the MiniLM control. The paired Recall@5 difference was +0.359 with a 95% bootstrap interval of [+0.219, +0.500].

The frozen threshold achieved zero false acceptance on 10 unanswerable questions, but rejected 43.8% of answerable questions. Because 56.3% coverage missed the predeclared 70% gate, the configuration is not described as fully confirmed, canonical, production-ready, or representative of a bank deployment.

## Evidence state

- Confirmatory holdout: consumed once by E5 and the predeclared MiniLM control
- Frozen manifest SHA-256: `2ef9d9f655d120d0d381c54670ea04514ff22d8cbf0616cdf71848b0fc62c948`
- Confirmation summary SHA-256: `32b59ce09f2caf6fd36d1508ed08b72a9a2c390f2deb2e71b27fc40041c995c6`
- Verification: 28 tests passed; frozen artifacts validated
- Change rule: any model, embedding, chunking, threshold, reranking, or retrieval change requires new untouched evaluation data

## Known limitations

- Cross-lingual Recall@5 improved from 0.083 to 0.417 but remains weak.
- Competing table rows and years cause evidence displacement.
- Numeric and year-specific questions remain difficult.
- The abstention threshold is conservative and cannot be recalibrated on the consumed holdout.

## Public repository notes

Suggested GitHub description:

> Bilingual financial-document RAG with asynchronous ingestion, FAISS retrieval, multilingual E5 evaluation, authorization controls, and protected confirmatory testing.

Suggested topics: `rag`, `information-retrieval`, `faiss`, `multilingual-nlp`, `sentence-transformers`, `financial-nlp`, `machine-learning`, `model-evaluation`.

Primary reports: [confirmatory evaluation](reports/CONFIRMATORY_EVALUATION.md), [failure analysis](reports/CONFIRMATORY_FAILURE_ANALYSIS.md), [performance](reports/PERFORMANCE.md), [reliability](reports/RELIABILITY.md), and [governance](reports/GOVERNANCE.md).
