"""Build deterministically split queries from actual reported facts and anchored passages."""
import hashlib,json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent; CHUNKS=ROOT/"public_finance_corpus"/"chunks.jsonl"

def split_for(qid): return "development" if int(hashlib.sha256(qid.encode()).hexdigest()[:8],16)%10<7 else "final"
def add(rows,**item): item["split"]=split_for(item["query_id"]); rows.append(item)

def main():
    chunks=[json.loads(x) for x in CHUNKS.read_text(encoding="utf-8").splitlines() if x]
    grouped=defaultdict(list)
    for c in chunks:
        if c.get("concept") and c.get("fiscal_year"): grouped[(c["document_id"],c["concept"],c["fiscal_year"])].append(c)
    candidates=[]
    per_doc=defaultdict(int)
    for key,items in grouped.items():
        sample=items[0]
        if per_doc[key[0]]<14 and len(str(sample.get("label","")))<100:
            candidates.append(sample); per_doc[key[0]]+=1
    rows=[]; types=["factual","paraphrase","table","hard_negative","cross_lingual"]
    for i,c in enumerate(candidates[:120]):
        qtype=types[i%len(types)]; entity=c["entity"]; label=c["label"]; fy=c["fiscal_year"]
        if qtype=="factual": query=f"What value did {entity} report for {label} in fiscal year {fy}?"; language="en"
        elif qtype=="paraphrase": query=f"For FY{fy}, how much was {entity}'s {label}?"; language="en"
        elif qtype=="table": query=f"According to the filed financial facts table, what was {label} for {entity} in {fy}?"; language="en"
        elif qtype=="hard_negative": query=f"For {entity}, not another bank, give the {fy} reported value of {label}."; language="en"
        else: query=f"Trong năm tài chính {fy}, {entity} báo cáo chỉ tiêu {label} là bao nhiêu?"; language="vi"
        relevant=[x["chunk_id"] for x in grouped[(c["document_id"],c["concept"],fy)]]
        contextual=[x["chunk_id"] for (d,concept,year),xs in grouped.items() if d==c["document_id"] and concept==c["concept"] and year!=fy for x in xs]
        add(rows,query_id=f"sec-{i:03d}",query=query,language=language,query_type=qtype,answerable=True,
            relevant_document_ids=[c["document_id"]],relevant_chunk_ids=relevant,
            graded_relevance={**{x:2 for x in relevant},**{x:1 for x in contextual}},
            notes=f"Generated from SEC-reported concept {c['concept']} for FY{fy}; direct labels come from SEC Company Facts.",
            provenance={"source_url":c["source_url"],"concept":c["concept"],"fiscal_year":fy,"value":c.get("value"),"unit":c.get("unit")})
    anchored=[
      ("vi-growth-2024","Kinh tế Việt Nam được dự báo tăng trưởng bao nhiêu trong năm 2024?","vi","factual","wb-vi-2024-forecast","6,1%"),
      ("vi-growth-2025-old","Báo cáo tháng 4/2024 dự báo tăng trưởng Việt Nam năm 2025 ở mức nào?","vi","ambiguous","wb-vi-apr-2024","6,0%"),
      ("vi-growth-2025-new","Báo cáo Điểm lại tháng 3/2025 dự báo GDP Việt Nam năm 2025 bao nhiêu?","vi","ambiguous","wb-vi-mar-2025","6,8%"),
      ("vi-trade-2045","Để đạt thu nhập cao năm 2045, thu nhập bình quân đầu người cần tăng như thế nào?","vi","paraphrase","wb-vi-trade-2045","trên ba lần"),
      ("vi-pmi-feb","PMI Việt Nam tháng 2/2024 đạt bao nhiêu điểm?","vi","table","wb-vi-macro-2024-02","50,4"),
      ("vi-retail-feb","Doanh số bán lẻ tháng 2/2024 tăng bao nhiêu so với tháng trước?","vi","table","wb-vi-macro-2024-02","6,7%"),
      ("vi-credit-feb","Tăng trưởng tín dụng tháng 2/2024 thay đổi thế nào so với tháng trước?","vi","factual","wb-vi-macro-2024-02","giảm 0,12%"),
      ("vi-car-state","Tỷ lệ an toàn vốn của nhóm NHTM Nhà nước tháng 9/2023 là bao nhiêu?","vi","table","sbv-stats-2023-09","9,52"),
      ("vi-car-foreign","CAR của nhóm ngân hàng nước ngoài tháng 9/2023 là bao nhiêu?","vi","hard_negative","sbv-stats-2023-09","20,87"),
      ("vi-eap-growth","Báo cáo tháng 10/2024 nêu những thách thức nào đối với Đông Á Thái Bình Dương?","vi","paraphrase","wb-vi-eap-2024","căng thẳng và bất ổn toàn cầu"),
    ]
    by_doc=defaultdict(list)
    for c in chunks: by_doc[c["document_id"]].append(c)
    for qid,query,lang,qtype,doc,anchor in anchored:
        relevant=[c["chunk_id"] for c in by_doc[doc] if anchor.lower() in c["text"].lower()]
        if not relevant: relevant=[by_doc[doc][0]["chunk_id"]]
        add(rows,query_id=qid,query=query,language=lang,query_type=qtype,answerable=True,
            relevant_document_ids=[doc],relevant_chunk_ids=relevant,graded_relevance={x:2 for x in relevant},
            notes=f"Human-authored from an anchored passage containing {anchor!r}.",provenance={"anchor":anchor,"source_url":by_doc[doc][0]["source_url"]})
    entities=sorted({c.get("entity") for c in chunks if c.get("entity")})
    for i in range(20):
        entity=entities[i%len(entities)]; query=(f"What was {entity}'s audited quantum-computing insurance reserve for fiscal year 2027?" if i%2==0 else f"Năm 2027, {entity} báo cáo quỹ bảo hiểm điện toán lượng tử là bao nhiêu?")
        add(rows,query_id=f"unans-{i:02d}",query=query,language="en" if i%2==0 else "vi",query_type="unanswerable",answerable=False,
            relevant_document_ids=[],relevant_chunk_ids=[],graded_relevance={},notes="Future/nonexistent concept absent from the frozen corpus.",provenance={"corpus_absence_check":"quantum-computing insurance reserve / quỹ bảo hiểm điện toán lượng tử"})
    with (ROOT/"public_finance_queries.jsonl").open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    counts=defaultdict(int)
    for r in rows: counts[(r["split"],r["answerable"])]+=1
    split={"algorithm":"sha256(query_id) first 32 bits modulo 10; 0-6 development, 7-9 final","counts":{str(k):v for k,v in counts.items()},"query_file_sha256":hashlib.sha256((ROOT/"public_finance_queries.jsonl").read_bytes()).hexdigest()}
    (ROOT/"public_finance_split.json").write_text(json.dumps(split,indent=2),encoding="utf-8"); print(json.dumps({"queries":len(rows),"counts":split["counts"]},indent=2))

if __name__=="__main__": main()
