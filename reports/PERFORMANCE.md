# Actual retrieval performance

Artifact: `artifacts/benchmarks/public_finance_neural_latency.json`. Command:

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:HF_HUB_OFFLINE = "1"
.venv-neural\Scripts\python.exe benchmarks/benchmark_public_finance_neural.py
```

The benchmark performs the frozen single-query CPU path: MiniLM encode, FAISS `IndexFlatIP` search of 5,372 384-dimensional vectors, then in-memory metadata/authorization filtering. It uses four Torch threads, 20 warmups, and 1,000 measured runs. It excludes HTTP/API serialization, SQLite (evaluation metadata is memory-resident), and LLM generation.

| Component | Mean | p50 | p95 | p99 | n |
|---|---:|---:|---:|---:|---:|
| Query embedding | 51.713 ms | 47.761 ms | 72.240 ms | 169.615 ms | 1,000 |
| FAISS search | 1.092 ms | 1.019 ms | 1.412 ms | 2.105 ms | 1,000 |
| Metadata + authorization | 0.077 ms | 0.070 ms | 0.091 ms | 0.128 ms | 1,000 |
| Total retrieval | 52.888 ms | 48.993 ms | 73.547 ms | 170.924 ms | 1,000 |

Cold first embedding was 3,255.966 ms. Hardware: Windows build 26200, Intel64 Family 6 Model 142, 8 logical CPUs, 17.0 GB RAM, no GPU, Python 3.11.0, Torch 2.2.2+cpu, FAISS 1.8.0.

## FAISS-only scaling

| Vectors | Vector bytes | Search p50 | Search p95 |
|---:|---:|---:|---:|
| 250 | 384,000 | 0.037 ms | 0.040 ms |
| 500 | 768,000 | 0.063 ms | 0.081 ms |
| 1,000 | 1,536,000 | 0.115 ms | 0.176 ms |
| 5,372 | 8,251,392 | 1.049 ms | 1.365 ms |

Process RSS rose from roughly 464 MB to 472 MB across these measurements, but that includes Python, Torch, and model memory; it is not pure index memory. At this scale query embedding, not FAISS, dominates latency.

The earlier lexical-only p50 0.308 ms result remains a microbenchmark artifact and is not application or neural retrieval latency.
