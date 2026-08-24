import json
from pathlib import Path
import faiss
import pytest
from sentence_transformers import SentenceTransformer
from app.governance.access import AccessScope,is_authorized
from app.governance.audit import AuditLogger
from app.api.v1.endpoints.chat import ChatRequest,chat
from evaluation.embedding_comparison import MODELS,transform_texts

ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.neural
def test_actual_faiss_authorization_and_safe_audit(tmp_path):
    cache=ROOT/"artifacts"/"benchmarks"/"public_finance_index"; index=faiss.read_index(str(cache/"index.faiss")); chunks=[json.loads(x) for x in (cache/"chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    frozen=json.loads((ROOT/"artifacts"/"evaluation"/"public_finance_frozen_config.json").read_text()); model=SentenceTransformer(frozen["model"],device="cpu",local_files_only=True)
    vector=model.encode(["JPMorgan assets fiscal year"],normalize_embeddings=True); scores,ids=index.search(vector,5)
    ranked=[dict(chunks[i]) for i in ids[0]]; ranked[0].update({"roles":["risk"],"classification":"internal"}); ranked[1].update({"roles":["public"],"classification":"public"})
    public=AccessScope(); allowed=[c for c in ranked if is_authorized(c,public)]
    assert ranked[0] not in allowed and ranked[1] in allowed
    denied=[c for c in ranked if is_authorized({**c,"roles":["risk"],"classification":"internal"},public)]
    assert denied==[]
    audit=AuditLogger(str(tmp_path/"audit.jsonl")); audit.emit("retrieval",request_id="safe",chunk_ids=[c["chunk_id"] for c in allowed],distances=[float(x) for x in scores[0][1:len(allowed)+1]])
    event=json.loads((tmp_path/"audit.jsonl").read_text()); assert "query" not in event and "text" not in event

@pytest.mark.asyncio
async def test_no_authorized_neural_evidence_abstains_without_generation():
    class DeniedVector:
        def is_ready(self): return True
        async def search_with_scores(self,*args,**kwargs): return []
    class LLM:
        called=False
        async def generate(self,prompt): self.called=True; return "must not run"
    llm=LLM(); response=await chat(ChatRequest(query="restricted fact"),vector_service=DeniedVector(),llm_service=llm)
    assert response.answer=="Insufficient evidence in the indexed documents."
    assert response.sources==[] and not llm.called

@pytest.mark.neural
def test_e5_finalist_preserves_authorization_semantics(tmp_path):
    key="multilingual-e5-base"; spec=MODELS[key]; local=ROOT/".cache"/"models"/key
    if not local.exists(): pytest.skip("Pinned E5 snapshot is not locally staged")
    model=SentenceTransformer(str(local),device="cpu",local_files_only=True)
    evidence=[
        {"chunk_id":"restricted-top","text":"Vietnam banking credit growth policy","roles":["risk"],"classification":"internal"},
        {"chunk_id":"public-lower","text":"Vietnam public banking policy report","roles":["public"],"classification":"public"},
        {"chunk_id":"public-other","text":"Unrelated public financial statistics","roles":["public"],"classification":"public"},
    ]
    vectors=model.encode(transform_texts(key,[x["text"] for x in evidence],"passage"),normalize_embeddings=True,convert_to_numpy=True).astype("float32")
    assert vectors.shape==(3,spec["dimension"])
    index=faiss.IndexFlatIP(spec["dimension"]); index.add(vectors)
    query=model.encode(transform_texts(key,["Vietnam banking policy"],"query"),normalize_embeddings=True,convert_to_numpy=True).astype("float32")
    scores,ids=index.search(query,3); ranked=[evidence[i] for i in ids[0]]
    scope=AccessScope(); allowed=[x for x in ranked if is_authorized(x,scope)]
    assert all(x["chunk_id"]!="restricted-top" for x in allowed)
    assert any(x["chunk_id"]=="public-lower" for x in allowed)
    assert [x for x in ranked if is_authorized({**x,"roles":["risk"],"classification":"internal"},scope)]==[]
    audit=AuditLogger(str(tmp_path/"e5-audit.jsonl")); audit.emit("retrieval",request_id="safe-e5",chunk_ids=[x["chunk_id"] for x in allowed],distances=[float(x) for x in scores[0][:len(allowed)]])
    event=json.loads((tmp_path/"e5-audit.jsonl").read_text()); assert "query" not in event and "text" not in event
