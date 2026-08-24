# Confirmatory failure analysis

> Frozen results only. No query, relevance label, threshold, or retrieval configuration was changed after inspection.

## Failure counts

- cross-lingual mismatch: 7
- same-document table row or year competition: 5
- entity/year ambiguity: 1
- numeric or year mismatch: 2

At chunk Recall@5, transitions were: {'e5_only': 26, 'both_correct': 23, 'both_incorrect': 12, 'minilm_only': 3}. E5 missed 15 of 64 answerable queries; MiniLM had 3 exclusive wins.

## Every E5 Recall@5 failure

- `confirm-007` (en, cross_lingual): cross-lingual mismatch — What exchange-rate approach did IMF directors describe as important against external shocks?
- `confirm-008` (vi, table): same-document table row or year competition — Trong bảng chỉ tiêu IMF, tín dụng cho nền kinh tế năm 2024 tăng bao nhiêu?
- `confirm-010` (en, cross_lingual): cross-lingual mismatch — What was Vietnam's end-period public and publicly guaranteed debt ratio in 2024?
- `confirm-011` (en, cross_lingual): cross-lingual mismatch — What GDP per capita value does the IMF table give for Vietnam in 2024?
- `confirm-025` (vi, table): same-document table row or year competition — Các ngân hàng phát hành bao nhiêu trái phiếu trong năm 2025 và tăng bao nhiêu so với 2024?
- `confirm-026` (en, cross_lingual): cross-lingual mismatch — What share of 2025 bond issuance came from banks, according to the Vietnamese macro brief?
- `confirm-027` (en, cross_lingual): cross-lingual mismatch — How many ministries and provinces remained after the administrative mergers described in the brief?
- `confirm-033` (vi, ambiguous): entity/year ambiguity — Đến cuối tháng 9/2025, dư nợ trái phiếu Chính phủ đạt mức nào?
- `confirm-034` (en, cross_lingual): cross-lingual mismatch — What portion of central-government borrowing needs did 2021–2024 government bond issuance meet?
- `confirm-035` (en, table): same-document table row or year competition — What was the average government-bond issuance interest rate in 2024, and how much did it fall?
- `confirm-037` (en, factual): numeric or year mismatch — Which investor group held the largest share of outstanding government bonds at end-2024?
- `confirm-038` (en, hard_negative): numeric or year mismatch — What was the average private corporate-bond issuance rate in 2024 versus 2023?
- `confirm-039` (en, table): same-document table row or year competition — What shares of privately placed corporate bonds were held by domestic and foreign investors?
- `confirm-040` (vi, table): same-document table row or year competition — Thu ngân sách nhà nước năm 2025 qua Kho bạc đạt bao nhiêu và vượt dự toán thế nào?
- `confirm-050` (en, cross_lingual): cross-lingual mismatch — What percentage of organizational units was cut during the Treasury restructuring?

## MiniLM-only wins

- `confirm-025`: Các ngân hàng phát hành bao nhiêu trái phiếu trong năm 2025 và tăng bao nhiêu so với 2024? (same-document table row or year competition)
- `confirm-033`: Đến cuối tháng 9/2025, dư nợ trái phiếu Chính phủ đạt mức nào? (entity/year ambiguity)
- `confirm-040`: Thu ngân sách nhà nước năm 2025 qua Kho bạc đạt bao nhiêu và vượt dự toán thế nào? (same-document table row or year competition)

## Calibration failure

The frozen E5 threshold accepted 56.2% of answerable queries and rejected all unanswerable queries. The 43.8% false-rejection rate is the sole failed predeclared confirmation gate. It must not be repaired using this consumed holdout.
