"""Component-level warm latency for the frozen MiniLM + FAISS + ACL path."""
import json,os,platform,statistics,time
from datetime import datetime,timezone
from pathlib import Path
import faiss,numpy as np,psutil,torch
from sentence_transformers import SentenceTransformer

ROOT=Path(__file__).resolve().parents[1]; CACHE=ROOT/"artifacts"/"benchmarks"/"public_finance_index"
def pct(v,p):
    a=sorted(v); x=(len(a)-1)*p/100; lo=int(x); hi=min(lo+1,len(a)-1); return a[lo]*(hi-x)+a[hi]*(x-lo)
def stats(v): return {"mean":statistics.fmean(v),"p50":pct(v,50),"p95":pct(v,95),"p99":pct(v,99),"n":len(v)}
def allowed(meta,roles={"public"},max_level=0):
    levels={"public":0,"internal":1,"confidential":2,"restricted":3}; return levels.get(meta.get("classification","public"),3)<=max_level and bool(set(meta.get("roles",["public"]))&roles)
def main():
    torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.set_num_interop_threads(1)
    frozen=json.loads((ROOT/"artifacts"/"evaluation"/"public_finance_frozen_config.json").read_text()); queries=[json.loads(x)["query"] for x in (ROOT/"evaluation"/"public_finance_queries.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks=[json.loads(x) for x in (CACHE/"chunks.jsonl").read_text(encoding="utf-8").splitlines()]; index=faiss.read_index(str(CACHE/"index.faiss")); model=SentenceTransformer(frozen["model"],device="cpu",local_files_only=True)
    cold_start=time.perf_counter(); cold_vec=model.encode([queries[0]],normalize_embeddings=True,convert_to_numpy=True).astype("float32"); cold_embed=(time.perf_counter()-cold_start)*1000
    index.search(cold_vec,50)
    embed,search,filter_ms,total=[],[],[],[]; runs=1000
    for i in range(runs+20):
        q=queries[i%len(queries)]; total_start=time.perf_counter(); t=time.perf_counter(); vector=model.encode([q],normalize_embeddings=True,convert_to_numpy=True).astype("float32"); e=(time.perf_counter()-t)*1000
        t=time.perf_counter(); scores,ids=index.search(vector,50); s=(time.perf_counter()-t)*1000
        t=time.perf_counter(); kept=[]
        for score,idx in zip(scores[0],ids[0]):
            if idx>=0 and allowed(chunks[idx]): kept.append((chunks[idx]["chunk_id"],float(score)))
            if len(kept)==frozen["top_k"]: break
        f=(time.perf_counter()-t)*1000; elapsed=(time.perf_counter()-total_start)*1000
        if i>=20: embed.append(e); search.append(s); filter_ms.append(f); total.append(elapsed)
    scaling=[]; vector=model.encode([queries[0]],normalize_embeddings=True,convert_to_numpy=True).astype("float32")
    full=faiss.downcast_index(index).reconstruct_n(0,index.ntotal)
    for size in [250,500,1000,index.ntotal]:
        sub=faiss.IndexFlatIP(index.d); sub.add(full[:size]); times=[]
        for _ in range(1000): t=time.perf_counter(); sub.search(vector,10); times.append((time.perf_counter()-t)*1000)
        scaling.append({"chunks":size,"index_vector_bytes":size*index.d*4,"process_rss_bytes":psutil.Process().memory_info().rss,"faiss_search_ms":stats(times)})
    result={"scope":"actual single-query CPU path: MiniLM encode + FAISS IndexFlatIP + in-memory metadata authorization filter; excludes LLM/API/SQLite because evaluation metadata is memory-resident","cold_embedding_ms":cold_embed,"warmup":20,"runs":runs,
      "embedding_ms":stats(embed),"faiss_search_ms":stats(search),"metadata_authorization_ms":stats(filter_ms),"total_retrieval_ms":stats(total),"scaling":scaling,
      "corpus":{"documents":20,"chunks":index.ntotal,"dimension":index.d},"model":frozen["model"],"model_revision":frozen["model_revision"],"threads":min(4,os.cpu_count() or 1),"environment":{"os":platform.platform(),"python":platform.python_version(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),"ram_bytes":psutil.virtual_memory().total,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"faiss":faiss.__version__,"torch":torch.__version__},"created_at":datetime.now(timezone.utc).isoformat()}
    out=ROOT/"artifacts"/"benchmarks"/"public_finance_neural_latency.json"; out.write_text(json.dumps(result,indent=2),encoding="utf-8"); print(json.dumps(result,indent=2))
if __name__=="__main__":main()
