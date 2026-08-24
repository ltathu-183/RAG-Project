"""Download referenced public sources and build reproducible evaluation chunks."""
import hashlib, html, json, re, sys
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import requests
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent; RAW=ROOT/"raw"; RAW.mkdir(exist_ok=True)
HEADERS={"User-Agent":"PublicFinanceRAGEvaluation/1.0 research contact: local-evaluation@example.invalid"}

class VisibleText(HTMLParser):
    def __init__(self): super().__init__(); self.parts=[]; self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in {"script","style","nav","footer","header"}: self.skip+=1
    def handle_endtag(self,tag):
        if tag in {"script","style","nav","footer","header"} and self.skip: self.skip-=1
    def handle_data(self,data):
        if not self.skip and data.strip(): self.parts.append(data.strip())

def sha(data): return hashlib.sha256(data).hexdigest()
def clean(text): return re.sub(r"\s+"," ",html.unescape(text or "")).strip()
def windows(text,size=1800,overlap=250):
    words=text.split(); out=[]; start=0
    while start<len(words):
        end=min(len(words),start+size); out.append(" ".join(words[start:end]))
        if end==len(words): break
        start=max(start+1,end-overlap)
    return out

def sec_chunks(doc,data):
    payload=json.loads(data); entity=payload["entityName"]; chunks=[]
    for taxonomy,facts in payload.get("facts",{}).items():
        for concept,item in facts.items():
            label=item.get("label",concept); description=clean(item.get("description",""))
            records=[]
            for unit,values in item.get("units",{}).items():
                annual=[v for v in values if v.get("form") in {"10-K","20-F"} and v.get("fy") and v.get("val") is not None]
                by_key={}
                for v in annual: by_key[(v.get("fy"),v.get("fp"),v.get("end"))]=v
                records.extend({**value,"unit":unit} for value in by_key.values())
            for v in sorted(records,key=lambda x:str(x.get("end")),reverse=True)[:4]:
                text=f"Entity: {entity}. Financial concept: {label} ({concept}). Definition: {description} Fiscal year: {v.get('fy')}. Period end: {v.get('end')}. Value: {v.get('val')} {v.get('unit','')}. Filing form: {v.get('form')}. Accession: {v.get('accn')}."
                chunks.append((text,{"concept":concept,"label":label,"fiscal_year":v.get("fy"),"value":v.get("val"),"unit":v.get("unit"),"entity":entity,"chunk_type":"table_fact"}))
    return chunks[:500]

def extract_text(data,content_type):
    if data[:4]==b"%PDF" or "pdf" in content_type:
        return "\n".join((page.extract_text() or "") for page in PdfReader(BytesIO(data)).pages)
    parser=VisibleText(); parser.feed(data.decode("utf-8",errors="ignore")); return "\n".join(parser.parts)

def main():
    manifest=json.loads((ROOT/"manifest.json").read_text(encoding="utf-8")); rows=[]
    for doc in manifest["documents"]:
        try:
            response=requests.get(doc["source_url"],headers=HEADERS,timeout=90); response.raise_for_status(); data=response.content
            (RAW/f"{doc['document_id']}.bin").write_bytes(data); doc["checksum_sha256"]=sha(data)
            if doc["document_type"]=="structured_financial_facts": pairs=sec_chunks(doc,data)
            else:
                text=extract_text(data,response.headers.get("content-type","")); pairs=[(part,{"chunk_type":"text"}) for part in windows(clean(text))]
            for idx,(text,extra) in enumerate(pairs):
                if len(text)<80: continue
                chunk_id=f"{doc['document_id']}#c{idx:04d}"
                rows.append({"chunk_id":chunk_id,"document_id":doc["document_id"],"title":doc["title"],"language":doc["language"],"text":text,"source_url":doc["source_url"],**extra})
            doc["local_processing_status"]="processed"; doc["chunk_count"]=sum(r["document_id"]==doc["document_id"] for r in rows)
        except Exception as exc:
            doc["local_processing_status"]="failed"; doc["processing_error"]=f"{type(exc).__name__}: {exc}"; doc["chunk_count"]=0
            print(f"FAILED {doc['document_id']}: {exc}",file=sys.stderr)
    manifest["chunk_count"]=len(rows); manifest["processed_document_count"]=sum(d["local_processing_status"]=="processed" for d in manifest["documents"])
    (ROOT/"manifest.resolved.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    with (ROOT/"chunks.jsonl").open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(json.dumps({"documents":manifest["processed_document_count"],"chunks":len(rows)},indent=2))

if __name__=="__main__": main()
