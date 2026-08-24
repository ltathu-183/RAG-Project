"""Actual SentenceTransformer -> normalized FAISS IP -> metadata/ACL evaluation."""
import argparse,hashlib,json,math,os,platform,time
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import faiss,numpy as np,psutil,torch
from sentence_transformers import SentenceTransformer

ROOT=Path(__file__).resolve().parent; ART=ROOT.parent/"artifacts"/"evaluation"; ART.mkdir(parents=True,exist_ok=True)
MODEL="sentence-transformers/all-MiniLM-L6-v2"; CONFIGS=[(128,32),(192,48),(256,64)]

def load_jsonl(p): return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x]
def pct(v,p):
    a=sorted(v); x=(len(a)-1)*p/100; lo=int(x); hi=min(lo+1,len(a)-1); return a[lo]*(hi-x)+a[hi]*(x-lo)
def split_chunks(base,size,overlap):
    out=[]
    for row in base:
        words=row["text"].split(); start=0; part=0
        while start<len(words):
            end=min(start+size,len(words)); child={**row,"parent_chunk_id":row["chunk_id"],"chunk_id":f"{row['chunk_id']}#s{part:03d}","text":" ".join(words[start:end])}; out.append(child)
            if end==len(words): break
            start=max(start+1,end-overlap); part+=1
    return out
def build(model,chunks,batch=64):
    vectors=model.encode([c["text"] for c in chunks],batch_size=batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype("float32")
    index=faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors); return index,vectors
def dcg(rels): return sum((2**r-1)/math.log2(i+2) for i,r in enumerate(rels))
def metrics(records,queries,threshold):
    byid={q["query_id"]:q for q in queries}; agg=[]
    for r in records:
        q=byid[r["query_id"]]; accepted=r["scores"][0]>=threshold if r["scores"] else False
        parents=r["parent_chunk_ids"] if accepted else []; docs=r["document_ids"] if accepted else []
        relevant=set(q["relevant_chunk_ids"]); relevant_docs=set(q["relevant_document_ids"]); grades=q["graded_relevance"]
        ranks=[i for i,x in enumerate(parents,1) if x in relevant]
        rels=[grades.get(x,0) for x in parents[:5]]; ideal=sorted(grades.values(),reverse=True)[:5]
        agg.append({"q":q,"accepted":accepted,"parents":parents,"docs":docs,"ranks":ranks,"ndcg":dcg(rels)/dcg(ideal) if ideal and dcg(ideal) else 0})
    answer=[a for a in agg if a["q"]["answerable"]]; unanswer=[a for a in agg if not a["q"]["answerable"]]
    def summarize(items):
        ans=[a for a in items if a["q"]["answerable"]]
        if not ans:return {"query_count":len(items)}
        result={"query_count":len(items),"answerable_count":len(ans)}
        for k in (1,3,5,10):
            result[f"chunk_recall@{k}"]=sum(bool(set(a["parents"][:k])&set(a["q"]["relevant_chunk_ids"])) for a in ans)/len(ans)
            result[f"document_recall@{k}"]=sum(bool(set(a["docs"][:k])&set(a["q"]["relevant_document_ids"])) for a in ans)/len(ans)
        result["mrr"]=sum(1/min(a["ranks"]) if a["ranks"] else 0 for a in ans)/len(ans); result["ndcg@5"]=sum(a["ndcg"] for a in ans)/len(ans)
        result["retrieval_coverage"]=sum(a["accepted"] for a in ans)/len(ans); return result
    overall=summarize(agg); overall.update({"correct_abstention_rate":sum(not a["accepted"] for a in unanswer)/len(unanswer) if unanswer else None,
        "false_acceptance_rate":sum(a["accepted"] for a in unanswer)/len(unanswer) if unanswer else None,
        "false_rejection_rate":sum(not a["accepted"] for a in answer)/len(answer) if answer else None,
        "confusion_matrix":{"answerable_accept":sum(a["accepted"] for a in answer),"answerable_abstain":sum(not a["accepted"] for a in answer),"unanswerable_accept":sum(a["accepted"] for a in unanswer),"unanswerable_abstain":sum(not a["accepted"] for a in unanswer)}})
    groups={}
    for field in ("language","query_type"):
        for value in sorted({a["q"][field] for a in agg}): groups[f"{field}:{value}"]=summarize([a for a in agg if a["q"][field]==value])
    return overall,groups
def retrieve(model,index,chunks,queries,k=10):
    records=[]
    for q in queries:
        vector=model.encode([q["query"]],normalize_embeddings=True,convert_to_numpy=True).astype("float32")
        scores,indices=index.search(vector,k)
        chosen=[chunks[i] for i in indices[0] if i>=0]
        records.append({"query_id":q["query_id"],"chunk_ids":[c["chunk_id"] for c in chosen],"parent_chunk_ids":[c["parent_chunk_id"] for c in chosen],"document_ids":[c["document_id"] for c in chosen],"scores":[float(x) for x in scores[0][:len(chosen)]]})
    return records
def environment():
    return {"os":platform.platform(),"python":platform.python_version(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),"ram_bytes":psutil.virtual_memory().total,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"torch":torch.__version__,"faiss":faiss.__version__}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--phase",choices=["development","final"],required=True); ap.add_argument("--config-index",type=int,choices=range(len(CONFIGS))); args=ap.parse_args()
    base=load_jsonl(ROOT/"public_finance_corpus"/"chunks.jsonl"); allq=load_jsonl(ROOT/"public_finance_queries.jsonl"); queries=[q for q in allq if q["split"]==args.phase]
    torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.set_num_interop_threads(1)
    model=SentenceTransformer(MODEL,device="cpu"); revision=getattr(model[0].auto_model.config,"_commit_hash",None)
    if args.phase=="development":
        selected_configs=[CONFIGS[args.config_index]] if args.config_index is not None else CONFIGS
        for size,overlap in selected_configs:
            print(f"embedding development config size={size} overlap={overlap}",flush=True)
            chunks=split_chunks(base,size,overlap); started=time.perf_counter(); index,_=build(model,chunks); build_s=time.perf_counter()-started
            records=retrieve(model,index,chunks,queries); best=None
            for threshold in np.arange(0.20,0.76,0.025):
                overall,groups=metrics(records,queries,float(threshold)); score=(overall["chunk_recall@5"]+overall["mrr"]+overall["correct_abstention_rate"])/3
                candidate=(score,float(threshold),overall,groups)
                if best is None or candidate[0]>best[0]:best=candidate
            result={"chunk_size_words":size,"overlap_words":overlap,"chunk_count":len(chunks),"index_bytes":int(index.ntotal*index.d*4),"index_build_seconds":build_s,"threshold":best[1],"metrics":best[2],"subgroups":best[3]}
            (ART/f"public_finance_dev_config_{CONFIGS.index((size,overlap))}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            print(json.dumps(result,indent=2),flush=True)
        partials=[ART/f"public_finance_dev_config_{i}.json" for i in range(len(CONFIGS))]
        if not all(path.exists() for path in partials):
            print("partial development artifact committed; remaining configurations not yet run",flush=True); return
        results=[json.loads(path.read_text()) for path in partials]
        chosen=max(results,key=lambda x:(x["metrics"]["chunk_recall@5"]+x["metrics"]["mrr"]+x["metrics"]["correct_abstention_rate"])/3)
        artifact={"phase":"development","model":MODEL,"model_revision":revision,"dimension":model.get_sentence_embedding_dimension(),"max_sequence_length":model.max_seq_length,"faiss_index":"IndexFlatIP","normalization":True,"distance":"cosine via normalized inner product","top_k":10,"experiments":results,"selected":chosen,"environment":environment(),"created_at":datetime.now(timezone.utc).isoformat()}
        (ART/"public_finance_development.json").write_text(json.dumps(artifact,indent=2),encoding="utf-8")
        frozen={"dataset_version":"public-finance-v1.0.0","model":MODEL,"model_revision":revision,"chunk_size_words":chosen["chunk_size_words"],"overlap_words":chosen["overlap_words"],"top_k":10,"similarity_threshold":chosen["threshold"],"normalization":True,"faiss_index":"IndexFlatIP","authorization_filter":"public scope before result acceptance","development_artifact_sha256":hashlib.sha256((ART/"public_finance_development.json").read_bytes()).hexdigest()}
        (ART/"public_finance_frozen_config.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8"); print(json.dumps(chosen,indent=2))
    else:
        out=ART/"public_finance_final.json"
        if out.exists(): raise SystemExit("Final artifact already exists; refusing to rerun or tune on final queries.")
        frozen=json.loads((ART/"public_finance_frozen_config.json").read_text()); chunks=split_chunks(base,frozen["chunk_size_words"],frozen["overlap_words"]); index,_=build(model,chunks); records=retrieve(model,index,chunks,queries,frozen["top_k"]); overall,groups=metrics(records,queries,frozen["similarity_threshold"])
        cache=ROOT.parent/"artifacts"/"benchmarks"/"public_finance_index"; cache.mkdir(parents=True,exist_ok=True)
        faiss.write_index(index,str(cache/"index.faiss"))
        with (cache/"chunks.jsonl").open("w",encoding="utf-8") as handle:
            for chunk in chunks: handle.write(json.dumps({k:v for k,v in chunk.items() if k!="text"},ensure_ascii=False)+"\n")
        corpus_manifest=ROOT/"public_finance_corpus"/"manifest.resolved.json"; query_file=ROOT/"public_finance_queries.jsonl"
        artifact={"phase":"final_frozen_once","dataset_version":frozen["dataset_version"],"corpus_manifest_sha256":hashlib.sha256(corpus_manifest.read_bytes()).hexdigest(),"query_set_sha256":hashlib.sha256(query_file.read_bytes()).hexdigest(),"config":frozen,"document_count":20,"base_chunk_count":len(base),"indexed_chunk_count":len(chunks),"final_query_count":len(queries),"metrics":overall,"subgroups":groups,"environment":environment(),"created_at":datetime.now(timezone.utc).isoformat(),"predictions":records}
        out.write_text(json.dumps(artifact,indent=2),encoding="utf-8"); print(json.dumps({"metrics":overall,"subgroups":groups},indent=2))
if __name__=="__main__":main()
