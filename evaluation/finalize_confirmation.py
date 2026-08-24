"""Analyze consumed raw outputs without invoking retrieval models."""
from __future__ import annotations
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"/"confirmation"; EVAL=ROOT/"evaluation"
def read(name): return json.loads((ART/name).read_text(encoding="utf-8"))
def jl(path): return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def boot(a,b,ids,n=10000,seed=20260825):
    rng=np.random.default_rng(seed); out={"paired_query_count":len(ids),"resamples":n,"seed":seed}
    for key in ("recall@5","rr"):
        d=np.asarray([b[i][key]-a[i][key] for i in ids]); s=d[rng.integers(0,len(d),size=(n,len(d)))].mean(axis=1)
        out[key]={"difference":float(d.mean()),"ci95":[float(x) for x in np.percentile(s,[2.5,97.5])]}
    return out
def category(q):
    if q["query_type"]=="cross_lingual": return "cross-lingual mismatch"
    if q["query_type"]=="ambiguous": return "entity/year ambiguity"
    if q["query_type"]=="table": return "same-document table row or year competition"
    if any(x in q["query"].lower() for x in ("bao nhiêu","what value","percent","rate","share")): return "numeric or year mismatch"
    return "semantic near-neighbor"
def main():
    e5=read("e5_raw_result.json"); base=read("baseline_raw_result.json")
    queries={q["query_id"]:q for q in jl(EVAL/"confirmatory_queries.jsonl")}
    ec={x["query_id"]:x for x in e5["contributions"] if x["answerable"]}; bc={x["query_id"]:x for x in base["contributions"] if x["answerable"]}; ids=sorted(ec)
    paired={"overall":boot(bc,ec,ids)}
    for name,selected in {"english":[i for i in ids if queries[i]["language"]=="en"],"vietnamese":[i for i in ids if queries[i]["language"]=="vi"],"cross_lingual":[i for i in ids if queries[i]["query_type"]=="cross_lingual"]}.items(): paired[name]=boot(bc,ec,selected)|{"small_subgroup_caution":len(selected)<30}
    failures=[]; transitions=Counter(); mini_only=[]
    ep={x["query_id"]:x for x in e5["predictions"]}; bp={x["query_id"]:x for x in base["predictions"]}
    labels={x["query_id"]:x for x in jl(EVAL/"confirmatory_relevance.jsonl")}
    for qid in ids:
        eok=bool(ec[qid]["recall@5"]); bok=bool(bc[qid]["recall@5"]); transition="both_correct" if eok and bok else "e5_only" if eok else "minilm_only" if bok else "both_incorrect"; transitions[transition]+=1
        if not eok:
            row={"query_id":qid,"query":queries[qid]["query"],"language":queries[qid]["language"],"query_type":queries[qid]["query_type"],"category":category(queries[qid]),"expected_chunks":labels[qid]["relevant_chunk_ids"],"retrieved_parent_chunks_at_5":ep[qid]["parent_chunk_ids"][:5],"top_score":ep[qid]["scores"][0]}
            failures.append(row)
            if bok: mini_only.append(row)
    q5=lambda run,group:run["quality"][group]["recall@5"]
    gates={"overall_advantage_at_least_0.08":q5(e5,"overall")-q5(base,"overall")>=.08,"multilingual_gain":(q5(e5,"language:vi")-q5(base,"language:vi")>=.10 or q5(e5,"query_type:cross_lingual")-q5(base,"query_type:cross_lingual")>=.10) and q5(e5,"language:vi")-q5(base,"language:vi")>=-.05 and q5(e5,"query_type:cross_lingual")-q5(base,"query_type:cross_lingual")>=-.05,"english_no_material_collapse":q5(e5,"language:en")-q5(base,"language:en")>=-.05,"correct_abstention_at_least_0.80":e5["abstention"]["correct_abstention"]>=.8,"false_acceptance_at_most_0.20":e5["abstention"]["false_acceptance"]<=.2,"coverage_at_least_0.70":e5["abstention"]["answerable_coverage"]>=.7,"p95_at_most_500ms":e5["runtime"]["total_retrieval"]["p95_ms"]<=500,"peak_rss_at_most_8gib":e5["runtime"]["peak_rss_bytes"]<=8*1024**3}
    positive=q5(e5,"overall")>q5(base,"overall"); multilingual=gates["multilingual_gain"]
    decision="CONFIRMED — PROMOTE MULTILINGUAL-E5-BASE TO CANONICAL" if all(gates.values()) else "DEVELOPMENT GAIN PARTIALLY GENERALIZES — KEEP E5 WITH LIMITATIONS" if positive and multilingual else "MULTILINGUAL GAIN DOES NOT GENERALIZE — RETAIN ORIGINAL BASELINE"
    dev=json.loads((ROOT/"artifacts/embedding_comparison/development_results.json").read_text(encoding="utf-8"))["models"]["multilingual-e5-base"]
    summary={"status":"confirmatory_holdout_consumed","decision":decision,"frozen_manifest_sha256":sha(ART/"frozen_confirmatory_manifest.json"),"raw_artifact_sha256":{"e5":sha(ART/"e5_raw_result.json"),"baseline":sha(ART/"baseline_raw_result.json")},"e5":{k:e5[k] for k in ("quality","abstention","runtime")},"baseline":{k:base[k] for k in ("quality","abstention","runtime")},"paired_bootstrap":paired,"confirmation_gates":gates,"development_to_confirmation":{"overall_recall@5":{"development":dev["overall_recall@5"],"confirmation":q5(e5,"overall")},"mrr":{"development":dev["mrr"],"confirmation":e5["quality"]["overall"]["mrr"]},"vi_recall@5":{"development":dev["vi_recall@5"],"confirmation":q5(e5,"language:vi")},"cross_lingual_recall@5":{"development":dev["cross_lingual_recall@5"],"confirmation":q5(e5,"query_type:cross_lingual")},"en_recall@5":{"development":dev["en_recall@5"],"confirmation":q5(e5,"language:en")}},"transitions":dict(transitions),"failure_category_counts":dict(Counter(x["category"] for x in failures)),"e5_failures":failures,"minilm_only_wins":mini_only,"development_restriction":"The confirmatory holdout has been consumed. Further embedding, chunking, threshold, reranking, or retrieval changes require genuinely new untouched evaluation data."}
    out=ART/"confirmation_summary.json"; out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8"); (ART/"confirmation_summary.sha256").write_text(sha(out)+"  confirmation_summary.json\n",encoding="ascii")
    print(json.dumps({"decision":decision,"gates":gates,"paired":paired,"transitions":dict(transitions),"failures":summary["failure_category_counts"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
