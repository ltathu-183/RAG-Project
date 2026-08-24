import hashlib,json,sys
from pathlib import Path
import pytest
from app.governance.access import AccessScope,is_authorized
from app.governance.audit import AuditLogger
from evaluation.run_confirmatory_once import main

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"/"confirmation"
def test_confirmatory_hashes_and_old_artifacts_unchanged():
    frozen=json.loads((ART/"frozen_confirmatory_manifest.json").read_text())
    for rel,expected in frozen["sha256"].items(): assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected
    for rel,expected in frozen["preserved_preexisting_sha256"].items(): assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected
def test_confirmatory_raw_outputs_are_one_shot(monkeypatch):
    for role in ("e5","baseline"):
        monkeypatch.setattr(sys,"argv",["run_confirmatory_once.py",role])
        with pytest.raises(SystemExit,match="already exists"): main()
def test_frozen_e5_rankings_preserve_authorization_and_safe_audit(tmp_path):
    result=json.loads((ART/"e5_raw_result.json").read_text(encoding="utf-8")); prediction=result["predictions"][0]
    ranked=[{"chunk_id":cid,"roles":["public"],"classification":"public"} for cid in prediction["chunk_ids"]]
    ranked[0].update({"roles":["risk"],"classification":"internal"}); scope=AccessScope(); allowed=[x for x in ranked if is_authorized(x,scope)]
    assert ranked[0] not in allowed and ranked[1] in allowed
    assert [x for x in ranked if is_authorized({**x,"roles":["risk"],"classification":"internal"},scope)]==[]
    audit=AuditLogger(str(tmp_path/"confirm-audit.jsonl")); audit.emit("retrieval",request_id="confirm-safe",chunk_ids=[x["chunk_id"] for x in allowed],distances=prediction["scores"][1:len(allowed)+1])
    event=json.loads((tmp_path/"confirm-audit.jsonl").read_text()); assert "query" not in event and "text" not in event
