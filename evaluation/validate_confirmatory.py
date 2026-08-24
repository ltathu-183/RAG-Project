"""Validate confirmatory corpus, queries, and relevance without retrieval."""
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def jl(name): return [json.loads(x) for x in (ROOT/name).read_text(encoding="utf-8").splitlines()]
def main():
    chunks=jl("confirmatory_corpus/chunks.jsonl"); queries=jl("confirmatory_queries.jsonl"); labels=jl("confirmatory_relevance.jsonl")
    manifest=json.loads((ROOT/"confirmatory_corpus/manifest.resolved.json").read_text(encoding="utf-8"))
    assert manifest["processed_document_count"]>=8
    assert len(chunks)==manifest["chunk_count"] and len({x["chunk_id"] for x in chunks})==len(chunks)
    assert len(queries)==len(labels) and len({q["query_id"] for q in queries})==len(queries)
    bylabel={x["query_id"]:x for x in labels}; ids={x["chunk_id"] for x in chunks}; docs={x["document_id"] for x in chunks}
    for q in queries:
        label=bylabel[q["query_id"]]; assert q["answerable"]==label["answerable"]
        assert set(label["relevant_chunk_ids"])<=ids and set(label["relevant_document_ids"])<=docs
        assert bool(label["relevant_chunk_ids"])==q["answerable"]
        assert set(label["graded_relevance"])==set(label["relevant_chunk_ids"])
    counts=Counter(q["query_type"] for q in queries); languages=Counter(q["language"] for q in queries)
    assert 60<=len(queries)<=100 and languages["vi"]>=20 and languages["en"]>=15
    assert counts["cross_lingual"]>=10 and counts["table"]>=10 and 8<=counts["unanswerable"]<=15
    assert sum(q["review_status"]=="second_pass" for q in queries)>=counts["cross_lingual"]+counts["unanswerable"]
    print(json.dumps({"processed_sources":manifest["processed_document_count"],"base_chunks":len(chunks),"queries":len(queries),"answerable":sum(q["answerable"] for q in queries),"unanswerable":counts["unanswerable"],"languages":languages,"types":counts},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
