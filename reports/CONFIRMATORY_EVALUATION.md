# One-shot confirmatory evaluation

**Decision: DEVELOPMENT GAIN PARTIALLY GENERALIZES — KEEP E5 WITH LIMITATIONS**

Frozen manifest: `2ef9d9f655d120d0d381c54670ea04514ff22d8cbf0616cdf71848b0fc62c948`. The 74-query holdout was consumed once by frozen E5 and once by the predeclared MiniLM control.

## Quality

| Model | Chunk R@1 | R@3 | R@5 | R@10 | Doc R@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM | 0.203 | 0.297 | 0.406 | 0.422 | 0.625 | 0.271 | 0.311 |
| E5 | 0.484 | 0.688 | 0.766 | 0.844 | 0.844 | 0.602 | 0.657 |

## Generalization

E5's Recall@5 advantage was +0.359, paired 95% CI [+0.219, +0.500]. Development Recall@5 shifted from 0.989 to 0.766; cross-lingual Recall@5 shifted from 1.000 to 0.417. The gain generalizes, but near-perfect development performance does not.

## Abstention and decision

E5 correct abstention 1.000, false acceptance 0.000, coverage 0.562, false rejection 0.438. Coverage failed the predeclared 0.70 gate, so full canonical confirmation is not permitted.

The confirmatory holdout has been consumed. Further embedding, chunking, threshold, reranking, or retrieval changes require genuinely new untouched evaluation data.
