"""Freeze confirmatory inputs exactly once before any model execution."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"/"confirmation"
FILES=[
 "evaluation/confirmatory_corpus/manifest.json",
 "evaluation/confirmatory_corpus/manifest.resolved.json",
 "evaluation/confirmatory_corpus/chunks.jsonl",
 "evaluation/confirmatory_queries.jsonl",
 "evaluation/confirmatory_relevance.jsonl",
 "artifacts/embedding_comparison/frozen_candidate_config.json",
 "artifacts/evaluation/public_finance_frozen_config.json",
 "evaluation/run_confirmatory_once.py",
 "evaluation/validate_confirmatory.py"]
PRESERVE=["artifacts/evaluation/public_finance_final.json","artifacts/embedding_comparison/development_results.json","artifacts/embedding_comparison/runtime_results.json"]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    out=ART/"frozen_confirmatory_manifest.json"
    if out.exists(): raise SystemExit("Frozen confirmatory manifest exists; refusing to refreeze")
    manifest=json.loads((ROOT/"evaluation/confirmatory_corpus/manifest.resolved.json").read_text(encoding="utf-8"))
    chunks=sum(1 for _ in (ROOT/"evaluation/confirmatory_corpus/chunks.jsonl").open(encoding="utf-8")); queries=sum(1 for _ in (ROOT/"evaluation/confirmatory_queries.jsonl").open(encoding="utf-8"))
    payload={"status":"frozen_before_model_execution","dataset_version":"public-finance-confirmatory-v1.0.0","counts":{"declared_sources":len(manifest["documents"]),"processed_sources":manifest["processed_document_count"],"base_chunks":chunks,"queries":queries},"sha256":{name:sha(ROOT/name) for name in FILES},"preserved_preexisting_sha256":{name:sha(ROOT/name) for name in PRESERVE},"e5_revision":"d128750597153bb5987e10b1c3493a34e5a4502a","e5_threshold":0.8610537052154541,"one_shot_outputs":["artifacts/confirmation/e5_raw_result.json","artifacts/confirmation/baseline_raw_result.json"]}
    out.write_text(json.dumps(payload,indent=2),encoding="utf-8"); print(json.dumps(payload,indent=2))
if __name__=="__main__": main()
