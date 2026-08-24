import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    manifest=json.loads((ROOT/"public_finance_corpus"/"manifest.resolved.json").read_text(encoding="utf-8"))
    chunks=[json.loads(x) for x in (ROOT/"public_finance_corpus"/"chunks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    queries=[json.loads(x) for x in (ROOT/"public_finance_queries.jsonl").read_text(encoding="utf-8").splitlines() if x]
    ids={c["chunk_id"] for c in chunks}; docs={c["document_id"] for c in chunks}
    assert manifest["processed_document_count"]==20 and manifest["chunk_count"]==len(chunks)
    assert len(ids)==len(chunks) and len({q["query_id"] for q in queries})==len(queries)
    for q in queries:
        assert q["split"] in {"development","final"} and q["language"] in {"en","vi"}
        assert set(q["relevant_chunk_ids"])<=ids and set(q["relevant_document_ids"])<=docs
        assert set(q["graded_relevance"])<=ids and q.get("provenance")
        assert bool(q["relevant_chunk_ids"])==q["answerable"]
    print(json.dumps({"documents":20,"chunks":len(chunks),"queries":len(queries),"status":"valid"},indent=2))
if __name__=="__main__": main()
