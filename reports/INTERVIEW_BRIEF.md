# Interview brief

## Thirty-second summary

I built a local-first bilingual financial-document RAG system around reliability and governance, not just model accuracy: asynchronous ingestion, SHA-256 idempotency, crash recovery, atomic FAISS snapshots, authorization-aware retrieval, grounded abstention, and content-safe audit logging.

A realistic benchmark exposed MiniLM's multilingual weakness. I selected pinned multilingual E5 through a controlled development comparison, then evaluated E5 and a predeclared MiniLM control once on a newly frozen holdout. E5 improved Recall@5 from 0.406 to 0.766 and MRR from 0.271 to 0.602; the paired Recall@5 gain was +0.359, 95% CI [+0.219, +0.500].

## Why the result is credible

- The 74-query confirmatory holdout was frozen before model execution.
- Both models used the same corpus, questions, relevance judgments, chunking, and evaluation code.
- E5 was pinned to revision `d128750597153bb5987e10b1c3493a34e5a4502a` with the required `query:`/`passage:` prefixes, 768-dimensional L2-normalized embeddings, and FAISS `IndexFlatIP`.
- No retrospective tuning was allowed, and the consumed holdout is protected from future model-selection use.

## The honest limitation

The retrieval improvement generalized, but threshold calibration did not. The frozen threshold produced zero false acceptance while rejecting 43.8% of answerable questions, so coverage was only 56.3% and missed the predeclared 70% gate. The correct decision was to keep E5 with limitations, not tune against the holdout or claim full confirmation.

Remaining retrieval errors are led by cross-lingual matching, competing table/year rows, and numeric/year discrimination. Cross-lingual Recall@5 rose more than fivefold—from 0.083 to 0.417—but is still the clearest improvement target.

## Performance

Warm CPU-only total retrieval latency was 89.7 ms p50, 107.7 ms p95, and 124.7 ms p99 across 200 queries. Embedding dominates latency; FAISS search is below 1 ms at p99. The measurement excludes HTTP, database, and LLM generation.

## Likely follow-up answers

**Why not recalibrate the threshold?** The only independent confirmatory holdout has been consumed. Recalibration now would turn it into development data; a defensible change requires new untouched evaluation data.

**Why E5?** Its gains reproduced across overall English and Vietnamese retrieval, with a statistically bounded paired improvement over the predeclared control. It also has an explicit asymmetric query/passage encoding protocol suitable for retrieval.

**Is this production-ready?** No. It is a portfolio demonstrator with tested reliability and governance mechanisms. Production claims would require broader data, load and fault testing, operational security review, and fresh calibration evidence.

**What would you do next?** Freeze a genuinely new evaluation set, then test cross-lingual and table-aware retrieval changes and recalibrate abstention without touching the consumed holdout.
