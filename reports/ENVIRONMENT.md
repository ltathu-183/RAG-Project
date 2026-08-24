# Neural retrieval environment

The original `pyproject.toml`/`uv.lock` describes more than 250 direct packages, including unrelated vision, UI, MLflow, and agent packages. Concurrent `pip` processes created by interrupted installer sessions also locked the same site-packages files. The minimal repair was an isolated Python 3.11 CPU environment defined by `requirements-retrieval.txt`; the broad lock was not upgraded.

## Verified machine and runtime

- OS: Windows 10 build 26200, 64-bit
- Python: 3.11.0
- CPU: Intel64 Family 6 Model 142 Stepping 12, 8 logical CPUs
- RAM: 17,019,256,832 bytes
- GPU: none used or detected
- Torch: 2.2.2+cpu
- sentence-transformers: 3.0.1
- transformers: 4.41.2
- model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- embedding dimension / maximum sequence length: 384 / 256
- FAISS: 1.8.0 (`faiss-cpu==1.8.0.post1`)
- NumPy: 1.26.4

## Reproduction

```powershell
python -m venv .venv-neural
.venv-neural\Scripts\python.exe -m pip install -r requirements-retrieval.txt
$env:DEBUG = "false"
$env:HF_HOME = "$PWD\.cache\huggingface"
.venv-neural\Scripts\python.exe -m pytest -q
```

The model is downloaded once with `SentenceTransformer(...)`; evaluation runs set `HF_HUB_OFFLINE=1`. Two real regressions were fixed: optional Docling annotations referenced an unavailable type at import time, and queue retry counts were lost when delayed jobs moved back to processing. Final result: 18 tests passed, including cached MiniLM/FAISS authorization and denied-evidence abstention regressions.
