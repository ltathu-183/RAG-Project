"""Hash-guarded, one-shot confirmatory retrieval for one frozen model."""
from __future__ import annotations
import argparse,hashlib,json,os,platform,threading,time
from pathlib import Path
import faiss,numpy as np,psutil,torch
from sentence_transformers import SentenceTransformer
from evaluation.embedding_comparison import percentile,query_contributions,summarize,transform_texts
from evaluation.evaluate_public_finance_neural import split_chunks

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"/"confirmation"; EVAL=ROOT/"evaluation"
SPECS={
 "e5":{"key":"multilingual-e5-base","id":"intfloat/multilingual-e5-base","revision":"d128750597153bb5987e10b1c3493a34e5a4502a","dimension":768,"threshold":0.8610537052154541},
 "baseline":{"key":"all-minilm","id":"sentence-transformers/all-MiniLM-L6-v2","revision":"1110a243fdf4706b3f48f1d95db1a4f5529b4d41","dimension":384,"threshold":0.6298156976699829}}
def jl(path): return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    frozen=json.loads((ART/"frozen_confirmatory_manifest.json").read_text(encoding="utf-8"))
    for rel,expected in frozen["sha256"].items():
        actual=sha(ROOT/rel)
        if actual!=expected: raise RuntimeError(f"Frozen input changed: {rel}: {actual} != {expected}")
    return frozen
class Peak:
    def __init__(self): self.p=psutil.Process(); self.value=self.p.memory_info().rss; self.stop=False; self.t=threading.Thread(target=self.poll,daemon=True)
    def poll(self):
        while not self.stop: self.value=max(self.value,self.p.memory_info().rss); time.sleep(.02)
    def __enter__(self): self.t.start(); return self
    def __exit__(self,*_): self.stop=True; self.t.join(); self.value=max(self.value,self.p.memory_info().rss)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("model",choices=SPECS); args=ap.parse_args(); frozen=verify(); spec=SPECS[args.model]
    out=ART/f"{args.model}_raw_result.json"
    if out.exists(): raise SystemExit(f"{out.name} already exists; refusing to consume confirmatory holdout again")
    chunks=split_chunks(jl(EVAL/"confirmatory_corpus"/"chunks.jsonl"),256,64)
    qrows=jl(EVAL/"confirmatory_queries.jsonl"); labels={x["query_id"]:x for x in jl(EVAL/"confirmatory_relevance.jsonl")}
    queries=[{**q,**labels[q["query_id"]]} for q in qrows]
    assert len(queries)==74 and all(q["query_id"].startswith("confirm-") for q in queries)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    local=ROOT/".cache"/"models"/spec["key"]
    source=str(local) if local.exists() else spec["id"]
    with Peak() as peak:
        t=time.perf_counter(); model=SentenceTransformer(source,revision=None if local.exists() else spec["revision"],device="cpu",local_files_only=True); cold=time.perf_counter()-t
        assert model.get_sentence_embedding_dimension()==spec["dimension"]
        texts=transform_texts(spec["key"],[c["text"] for c in chunks],"passage")
        t=time.perf_counter(); vectors=model.encode(texts,batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype("float32"); corpus_s=time.perf_counter()-t
        assert vectors.shape==(len(chunks),spec["dimension"])
        index=faiss.IndexFlatIP(spec["dimension"]); index.add(vectors); assert index.ntotal==len(chunks)
        records=[]
        for q in queries:
            qt=transform_texts(spec["key"],[q["query"]],"query"); qv=model.encode(qt,normalize_embeddings=True,convert_to_numpy=True).astype("float32")
            scores,ids=index.search(qv,10); chosen=[chunks[i] for i in ids[0]]
            records.append({"query_id":q["query_id"],"chunk_ids":[c["chunk_id"] for c in chosen],"parent_chunk_ids":[c["parent_chunk_id"] for c in chosen],"document_ids":[c["document_id"] for c in chosen],"scores":[float(x) for x in scores[0]]})
        contrib=query_contributions(records,queries); quality={"overall":summarize(contrib)}
        for language in sorted({x["language"] for x in contrib}): quality[f"language:{language}"]=summarize([x for x in contrib if x["language"]==language])
        for kind in sorted({x["query_type"] for x in contrib}): quality[f"query_type:{kind}"]=summarize([x for x in contrib if x["query_type"]==kind])
        ans=[x for x in contrib if x["answerable"]]; unans=[x for x in contrib if not x["answerable"]]; threshold=spec["threshold"]
        abst={"threshold":threshold,"answerable_coverage":float(np.mean([x["top_score"]>=threshold for x in ans])),"false_rejection":float(np.mean([x["top_score"]<threshold for x in ans])),"correct_abstention":float(np.mean([x["top_score"]<threshold for x in unans])),"false_acceptance":float(np.mean([x["top_score"]>=threshold for x in unans]))}
        samples=[transform_texts(spec["key"],[q["query"]],"query")[0] for q in queries]; embed,search,meta,total=[],[],[],[]
        for text in samples[:20]: qv=model.encode([text],normalize_embeddings=True,convert_to_numpy=True).astype("float32"); index.search(qv,10)
        for i in range(200):
            t0=time.perf_counter(); qv=model.encode([samples[i%len(samples)]],normalize_embeddings=True,convert_to_numpy=True).astype("float32"); t1=time.perf_counter(); scores,ids=index.search(qv,10); t2=time.perf_counter(); _=[chunks[x]["chunk_id"] for x in ids[0] if chunks[x].get("classification","public")=="public"]; t3=time.perf_counter()
            embed.append((t1-t0)*1000); search.append((t2-t1)*1000); meta.append((t3-t2)*1000); total.append((t3-t0)*1000)
    dist=lambda a:{"p50_ms":percentile(a,50),"p95_ms":percentile(a,95),"p99_ms":percentile(a,99),"n":len(a)}
    artifact={"status":"consumed_once","model_role":args.model,"model_id":spec["id"],"revision":spec["revision"],"dimension":spec["dimension"],"protocol":{"query_transform":"query: <text>" if args.model=="e5" else "identity","passage_transform":"passage: <text>" if args.model=="e5" else "identity","normalized":True,"faiss":"IndexFlatIP","top_k":10,"chunk_size_words":256,"overlap_words":64},"frozen_manifest_sha256":sha(ART/"frozen_confirmatory_manifest.json"),"source_count":frozen["counts"]["processed_sources"],"base_chunk_count":frozen["counts"]["base_chunks"],"indexed_chunk_count":len(chunks),"query_count":len(queries),"quality":quality,"abstention":abst,"runtime":{"cold_load_seconds":cold,"corpus_encoding_seconds":corpus_s,"peak_rss_bytes":peak.value,"index_bytes":index.ntotal*index.d*4,"query_embedding":dist(embed),"faiss_search":dist(search),"metadata_governance":dist(meta),"total_retrieval":dist(total),"machine":{"os":platform.platform(),"python":platform.python_version(),"logical_cpus":os.cpu_count(),"ram_bytes":psutil.virtual_memory().total,"torch":torch.__version__,"faiss":faiss.__version__}},"contributions":contrib,"predictions":records}
    out.write_text(json.dumps(artifact,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps({"model":args.model,"quality":quality,"abstention":abst,"runtime":artifact["runtime"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
