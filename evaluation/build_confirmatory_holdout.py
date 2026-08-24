"""Create confirmatory queries and relevance labels without loading retrieval models."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CORPUS=ROOT/"confirmatory_corpus"/"chunks.jsonl"

def load(): return [json.loads(x) for x in CORPUS.read_text(encoding="utf-8").splitlines()]

# Human-authored against official source text before any model execution.
ANSWERABLE=[
 # Vietnamese IMF, same metrics/years and table context
 ("Năm 2024, IMF ghi nhận kinh tế Việt Nam tăng trưởng bao nhiêu phần trăm?","vi","factual",["confirm-imf-vn-2025-vi#c0000"]),
 ("Mức tăng hoạt động kinh tế của Việt Nam trong nửa đầu năm 2025 theo IMF là bao nhiêu?","vi","paraphrase",["confirm-imf-vn-2025-vi#c0000"]),
 ("Lạm phát so cùng kỳ vào tháng 6/2025 được IMF nêu ở mức nào?","vi","table",["confirm-imf-vn-2025-vi#c0000"]),
 ("Thặng dư cán cân vãng lai năm 2024 chiếm bao nhiêu GDP?","vi","hard_negative",["confirm-imf-vn-2025-vi#c0000"]),
 ("IMF dự báo tốc độ tăng trưởng Việt Nam năm 2025 là bao nhiêu?","vi","ambiguous",["confirm-imf-vn-2025-vi#c0000"]),
 ("Theo IMF, công cụ chính sách nào còn dư địa hỗ trợ nếu tăng trưởng giảm mạnh?","vi","paraphrase",["confirm-imf-vn-2025-vi#c0000"]),
 ("Why did the IMF say Vietnam's 2024 economy rebounded strongly?","en","cross_lingual",["confirm-imf-vn-2025-vi#c0000"]),
 ("What exchange-rate approach did IMF directors describe as important against external shocks?","en","cross_lingual",["confirm-imf-vn-2025-vi#c0000"]),
 ("Trong bảng chỉ tiêu IMF, tín dụng cho nền kinh tế năm 2024 tăng bao nhiêu?","vi","table",["confirm-imf-vn-2025-vi#c0001"]),
 ("Dự trữ ngoại hối của Việt Nam năm 2024 được bảng IMF ước tính là bao nhiêu tỷ USD?","vi","table",["confirm-imf-vn-2025-vi#c0001"]),
 ("What was Vietnam's end-period public and publicly guaranteed debt ratio in 2024?","en","cross_lingual",["confirm-imf-vn-2025-vi#c0001"]),
 ("What GDP per capita value does the IMF table give for Vietnam in 2024?","en","cross_lingual",["confirm-imf-vn-2025-vi#c0001"]),
 # World Bank 2026 bilingual pages
 ("Ngân hàng Thế giới dự báo tăng trưởng Việt Nam năm 2026 ở mức bao nhiêu?","vi","hard_negative",["confirm-wb-vn-2026-vi#c0000"]),
 ("Mức tăng trưởng thực tế được nêu cho năm 2025 trong cập nhật tháng 5/2026 là bao nhiêu?","vi","ambiguous",["confirm-wb-vn-2026-vi#c0000"]),
 ("Những động lực nào hỗ trợ đà tăng trưởng Việt Nam theo cập nhật mới của WB?","vi","paraphrase",["confirm-wb-vn-2026-vi#c0000"]),
 ("Thách thức cốt lõi đối với chương trình cải cách của Việt Nam là gì?","vi","factual",["confirm-wb-vn-2026-vi#c0000"]),
 ("Which domestic linkages does the Vietnamese World Bank release say should be strengthened?","en","cross_lingual",["confirm-wb-vn-2026-vi#c0000"]),
 ("What growth rates does the English World Bank release report for 2025 and project for 2026?","en","hard_negative",["confirm-wb-vn-2026-en#c0000"]),
 ("What external and structural risks does the May 2026 World Bank update emphasize?","en","paraphrase",["confirm-wb-vn-2026-en#c0000"]),
 ("How could successful reform implementation create a positive economic cycle?","en","factual",["confirm-wb-vn-2026-en#c0000"]),
 ("What medium-term role does the private sector have in the World Bank's assessment?","en","paraphrase",["confirm-wb-vn-2026-en#c0000"]),
 # WB macro brief, dense numeric/table terminology
 ("Sản lượng sản xuất công nghiệp năm 2025 tăng bao nhiêu theo cập nhật vĩ mô?","vi","table",["confirm-wb-macro-2026-vi#c0000"]),
 ("Lạm phát toàn phần bình quân năm 2025 là bao nhiêu và so với mục tiêu thế nào?","vi","table",["confirm-wb-macro-2026-vi#c0000"]),
 ("Đồng Việt Nam suy yếu bao nhiêu phần trăm so với USD trong năm 2025?","vi","hard_negative",["confirm-wb-macro-2026-vi#c0000"]),
 ("Tổng tín dụng năm 2025 tương đương khoảng bao nhiêu phần trăm GDP?","vi","table",["confirm-wb-macro-2026-vi#c0000"]),
 ("Các ngân hàng phát hành bao nhiêu trái phiếu trong năm 2025 và tăng bao nhiêu so với 2024?","vi","table",["confirm-wb-macro-2026-vi#c0000"]),
 ("What share of 2025 bond issuance came from banks, according to the Vietnamese macro brief?","en","cross_lingual",["confirm-wb-macro-2026-vi#c0000"]),
 ("How many ministries and provinces remained after the administrative mergers described in the brief?","en","cross_lingual",["confirm-wb-macro-2026-vi#c0000"]),
 ("What factors supported Vietnam's 8 percent GDP growth in 2025?","en","cross_lingual",["confirm-wb-macro-2026-vi#c0000"]),
 # Ministry of Finance bond report
 ("GDP thực tế của Việt Nam năm 2024 tăng bao nhiêu theo báo cáo thị trường trái phiếu?","vi","hard_negative",["confirm-mof-annual-2025#c0000","confirm-mof-annual-2025#c0001"]),
 ("Lạm phát danh nghĩa và lạm phát cơ bản năm 2024 lần lượt ở mức nào?","vi","table",["confirm-mof-annual-2025#c0000","confirm-mof-annual-2025#c0001"]),
 ("Thu và chi ngân sách nhà nước năm 2024 đạt bao nhiêu nghìn tỷ đồng?","vi","table",["confirm-mof-annual-2025#c0002"]),
 ("Dư nợ công năm 2024 tương đương bao nhiêu phần trăm GDP?","vi","hard_negative",["confirm-mof-annual-2025#c0001","confirm-mof-annual-2025#c0002"]),
 ("Đến cuối tháng 9/2025, dư nợ trái phiếu Chính phủ đạt mức nào?","vi","ambiguous",["confirm-mof-annual-2025#c0002","confirm-mof-annual-2025#c0003"]),
 ("What portion of central-government borrowing needs did 2021–2024 government bond issuance meet?","en","cross_lingual",["confirm-mof-annual-2025#c0002","confirm-mof-annual-2025#c0003"]),
 ("What was the average government-bond issuance interest rate in 2024, and how much did it fall?","en","table",["confirm-mof-annual-2025#c0003"]),
 ("How large was secondary government-bond trading in 2024?","en","table",["confirm-mof-annual-2025#c0003"]),
 ("Which investor group held the largest share of outstanding government bonds at end-2024?","en","factual",["confirm-mof-annual-2025#c0004"]),
 ("What was the average private corporate-bond issuance rate in 2024 versus 2023?","en","hard_negative",["confirm-mof-annual-2025#c0005"]),
 ("What shares of privately placed corporate bonds were held by domestic and foreign investors?","en","table",["confirm-mof-annual-2025#c0005"]),
 # State Treasury annual report
 ("Thu ngân sách nhà nước năm 2025 qua Kho bạc đạt bao nhiêu và vượt dự toán thế nào?","vi","table",["confirm-vst-annual-2025#c0000"]),
 ("Khoản thu dầu thô năm 2025 thay đổi ra sao so với năm 2024?","vi","hard_negative",["confirm-vst-annual-2025#c0000"]),
 ("What was 2025 domestic revenue excluding crude oil, according to the Vietnamese Treasury report?","en","cross_lingual",["confirm-vst-annual-2025#c0000"]),
 ("Tỷ lệ thanh toán vốn đầu tư công năm 2025 so với kế hoạch được giao là bao nhiêu?","vi","ambiguous",["confirm-vst-annual-2025#c0001"]),
 ("Lãi suất liên ngân hàng qua đêm bình quân sáu tháng cuối năm 2025 là bao nhiêu?","vi","table",["confirm-vst-annual-2025#c0002"]),
 ("Kho bạc Nhà nước tổ chức thành bao nhiêu đơn vị trung ương và bao nhiêu kho bạc khu vực sau sắp xếp?","vi","factual",["confirm-vst-annual-2025#c0004","confirm-vst-annual-2025#c0005"]),
 ("Số đầu mối Kho bạc bị cắt giảm sau ngày 1/3/2025 là bao nhiêu?","vi","hard_negative",["confirm-vst-annual-2025#c0004","confirm-vst-annual-2025#c0005"]),
 ("How many staff-training participations did the Treasury record in 2025?","en","cross_lingual",["confirm-vst-annual-2025#c0005"]),
 ("Tổng số công chức và viên chức của hệ thống tại cuối năm 2025 là bao nhiêu?","vi","table",["confirm-vst-annual-2025#c0005"]),
 ("Kho bạc Nhà nước tổ chức bao nhiêu đoàn ra, đoàn vào và hội thảo quốc tế trong năm 2025?","vi","table",["confirm-vst-annual-2025#c0005"]),
 ("What percentage of organizational units was cut during the Treasury restructuring?","en","cross_lingual",["confirm-vst-annual-2025#c0004","confirm-vst-annual-2025#c0005"]),
 ("Mục tiêu tăng trưởng cả nước năm 2026 được báo cáo Kho bạc nêu là bao nhiêu?","vi","factual",["confirm-vst-annual-2025#c0006"]),
]

UNANSWERABLE=[
 ("Techcombank đặt mục tiêu lợi nhuận trước thuế năm 2027 là bao nhiêu?","vi"),
 ("Lãi suất tiền gửi kỳ hạn 12 tháng của Techcombank ngày 1/8/2026 là bao nhiêu?","vi"),
 ("Ngân hàng Nhà nước đã phê duyệt loại tiền kỹ thuật số nào làm tiền pháp định năm 2025?","vi"),
 ("Báo cáo nêu giá cổ phiếu Techcombank cuối năm 2025 là bao nhiêu?","vi"),
 ("Tỷ lệ nợ xấu nội bộ của từng chi nhánh Techcombank năm 2026 là bao nhiêu?","vi"),
 ("What was Techcombank's confidential 2027 cybersecurity budget?","en"),
 ("Which private customer had the largest Vietnamese government-bond holding?","en"),
 ("What exact policy rate did the State Bank announce for December 2027?","en"),
 ("How much profit did the IMF earn from its Vietnam operations in 2025?","en"),
 ("Which employee received the highest individual salary at Vietnam State Treasury?","en"),
]

def main():
    chunks=load(); by_id={r["chunk_id"]:r for r in chunks}; queries=[]; labels=[]
    # Twelve SEC year-discrimination queries, four consecutive annual rows per new issuer.
    for doc in ("confirm-sec-cof","confirm-sec-axp","confirm-sec-schw"):
        rows=[r for r in chunks if r["document_id"]==doc][:4]
        for row in rows:
            q=f"For fiscal year {row['fiscal_year']}, what value did {row['entity']} report for {row['label']}?"
            ANSWERABLE.append((q,"en","table",[row["chunk_id"]]))
    for i,(text,language,qtype,relevant) in enumerate(ANSWERABLE):
        assert all(cid in by_id for cid in relevant), relevant
        qid=f"confirm-{i:03d}"; docs=sorted({by_id[cid]["document_id"] for cid in relevant})
        queries.append({"query_id":qid,"query":text,"language":language,"query_type":qtype,"answerable":True,"review_status":"second_pass" if language=="vi" or qtype in {"cross_lingual","table","ambiguous"} else "first_pass"})
        labels.append({"query_id":qid,"relevant_document_ids":docs,"relevant_chunk_ids":relevant,"graded_relevance":{cid:2 for cid in relevant},"answerable":True})
    for text,language in UNANSWERABLE:
        qid=f"confirm-{len(queries):03d}"; queries.append({"query_id":qid,"query":text,"language":language,"query_type":"unanswerable","answerable":False,"review_status":"second_pass"})
        labels.append({"query_id":qid,"relevant_document_ids":[],"relevant_chunk_ids":[],"graded_relevance":{},"answerable":False})
    assert 60<=len(queries)<=100 and sum(not q["answerable"] for q in queries)==10
    assert sum(q["language"]=="vi" for q in queries)>=20 and sum(q["query_type"]=="cross_lingual" for q in queries)>=10
    for name,rows in (("confirmatory_queries.jsonl",queries),("confirmatory_relevance.jsonl",labels)):
        with (ROOT/name).open("w",encoding="utf-8") as handle:
            for row in rows: handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(json.dumps({"queries":len(queries),"answerable":sum(q["answerable"] for q in queries),"unanswerable":sum(not q["answerable"] for q in queries),"vi":sum(q["language"]=="vi" for q in queries),"en":sum(q["language"]=="en" for q in queries),"cross_lingual":sum(q["query_type"]=="cross_lingual" for q in queries),"table":sum(q["query_type"]=="table" for q in queries),"ambiguous":sum(q["query_type"]=="ambiguous" for q in queries)},indent=2))

if __name__=="__main__": main()
