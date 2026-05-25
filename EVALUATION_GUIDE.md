# Hướng dẫn Đánh giá Chất lượng Hệ thống RAG

## Tổng quan

Hệ thống RAG đã được nâng cấp với các module đánh giá tự động sử dụng framework **Ragas** với phương pháp **LLM-as-a-Judge**. Hệ thống tự động chạy định kỳ trên tập dữ liệu mẫu (30-50 câu hỏi) để chấm điểm 4 chỉ số vàng.

## Các Chỉ số Đánh giá (KPIs)

### 1. Faithfulness (Độ trung thực) - Target: > 0.90
- **Định nghĩa**: Đảm bảo LLM chỉ trả lời dựa trên context được tìm ra, triệt tiêu lỗi ảo tưởng (Hallucination)
- **Cách đo**: Ragas so sánh câu trả lời với context được cung cấp để xác định thông tin có được hỗ trợ bởi context hay không
- **KPI doanh nghiệp**: > 0.90

### 2. Answer Relevance (Độ phù hợp) - Target: > 0.85
- **Định nghĩa**: Đánh giá xem câu trả lời có đi trực diện vào câu hỏi của người dùng không hay bị lan man
- **Cách đo**: Ragas tạo ra các câu hỏi từ câu trả lời và so sánh với câu hỏi gốc để đo độ liên quan
- **KPI doanh nghiệp**: > 0.85

### 3. Context Recall (Độ nhớ ngữ cảnh) - Target: > 0.85
- **Định nghĩa**: Đo lường xem bộ tìm kiếm có lấy đủ tài liệu cần thiết để trả lời câu hỏi hay không
- **Cách đo**: Ragas so sánh context được tìm kiếm với ground truth để xác định có bao nhiêu thông tin quan trọng bị bỏ sót
- **KPI doanh nghiệp**: > 0.85

### 4. Context Precision (Độ chính xác ngữ cảnh) - Target: > 0.85
- **Định nghĩa**: Đo lường xem bộ tìm kiếm có sắp xếp đúng thứ tự văn bản quan trọng lên đầu hay không
- **Cách đo**: Ragas đánh giá xem các document ở vị trí cao có thực sự chứa thông tin cần thiết hay không
- **KPI doanh nghiệp**: > 0.85

## Cấu trúc Tập Test Set

File test set (Excel) phải có cấu trúc sau:

| Column | Type | Description |
|--------|------|-------------|
| question | string | Câu hỏi cần đánh giá |
| ground_truth | string | Câu trả lời chuẩn (được đánh dấu bởi chuyên gia) |
| contexts | string (optional) | Contexts được sử dụng để trả lời (nếu có) |

### Ví dụ Test Set

File mẫu: `test_set_template.xlsx` với 50 câu hỏi mẫu bao gồm:
- Câu hỏi về tài chính (doanh thu, lợi nhuận, nợ phải trả)
- Câu hỏi về chiến lược phát triển
- Câu hỏi về nhân sự và chính sách
- Câu hỏi về sản phẩm và thị trường
- Câu hỏi về vận hành và quy trình

## Cách chạy Đánh giá

### 1. Chuẩn bị Test Set

Tạo file Excel với cấu trúc như trên và đặt tên `RAG_Evaluation.xlsx` (hoặc tên khác).

### 2. Chạy Đánh giá với Ragas

```python
from scripts.ragas_evaluator import run_ragas_evaluation

# Chạy với cấu hình mặc định
results = run_ragas_evaluation(
    vector_db_path="vector_db/db_faiss",
    test_set_path="RAG_Evaluation.xlsx",
    output_path="ragas_evaluation_report.xlsx",
    embedding_model="BAAI/bge-large-en-v1.5",
    llm_model="llama3.2:1b"
)

# Xem kết quả
print(results['scores'])
print(results['kpi_status'])
```

### 3. Chạy từ Command Line

```bash
python -m scripts.ragas_evaluator
```

### 4. Kết quả Đánh giá

Kết quả được lưu trong file Excel với các cột:
- Question: Câu hỏi
- Answer: Câu trả lời của AI
- Ground Truth: Câu trả lời chuẩn
- Faithfulness: Điểm độ trung thực
- Answer Relevance: Điểm độ phù hợp
- Context Recall: Điểm độ nhớ ngữ cảnh
- Context Precision: Điểm độ chính xác ngữ cảnh

## KPI Compliance Check

Hệ thống tự động kiểm tra xem các chỉ số có đạt KPI hay không:

```python
# KPI Thresholds
KPI_THRESHOLDS = {
    "faithfulness": 0.90,
    "answer_relevance": 0.85,
    "context_recall": 0.85,
    "context_precision": 0.85
}
```

Nếu tất cả chỉ số đạt KPI, hệ thống sẽ hiển thị:
```
🎉 ALL KPIs MET! System meets quality standards.
```

Nếu có chỉ số không đạt, hệ thống sẽ liệt kê các chỉ số cần cải thiện.

## Lịch chạy Đánh giá Tự động

### Khuyến nghị:
- **Chạy hàng tuần**: Sau mỗi cập nhật tài liệu mới
- **Chạy hàng tháng**: Đánh giá tổng quan chất lượng hệ thống
- **Chạy trước release**: Đảm bảo không regression

### Cách thiết lập Cron Job (Linux/Mac):

```bash
# Thêm vào crontab -e
0 2 * * 0 cd /path/to/RAG-Project && python -m scripts.ragas_evaluator >> evaluation.log 2>&1
```

### Cách thiết lập Task Scheduler (Windows):

1. Mở Task Scheduler
2. Create Basic Task
3. Trigger: Weekly on Sunday at 2:00 AM
4. Action: Start a program
   - Program: `python`
   - Arguments: `-m scripts.ragas_evaluator`
   - Start in: `d:\ai\RAG-Project`

## Giám sát Kết quả Đánh giá

### Dashboard trong Streamlit

Kết quả đánh giá có thể xem trực tiếp trong Streamlit app:
1. Mở app.py
2. Click "📊 Nhật ký Đánh giá (Logs)" trong sidebar
3. Xem bảng logs với các metrics

### MLflow Tracking

Tất cả metrics được log vào MLflow:
```bash
# Xem MLflow UI
mlflow ui
```

Truy cập: http://localhost:5000

## Troubleshooting

### Lỗi: "Vector database not found"
- Giải pháp: Chạy lại `python main.py` để tạo vector database từ tài liệu

### Lỗi: "Test set not found"
- Giải pháp: Đảm bảo file `RAG_Evaluation.xlsx` tồn tại trong thư mục gốc

### Lỗi: "Missing required columns"
- Giải pháp: Kiểm tra file Excel có các cột: `question`, `ground_truth`

### Điểm số thấp (< KPI)
- Kiểm tra lại chất lượng tài liệu đầu vào
- Tăng số lượng documents được retrieve (top_k)
- Điều chỉnh trọng số BM25 trong hybrid search
- Cập nhật embedding model hoặc reranker model

## Tối ưu hóa dựa trên Kết quả Đánh giá

### Nếu Faithfulness thấp (< 0.90)
- Tăng số lượng context được truyền vào LLM
- Cải thiện chất lượng reranking
- Sử dụng prompt engineering để giảm hallucination

### Nếu Answer Relevance thấp (< 0.85)
- Cải thiện retrieval với hybrid search
- Điều chỉnh trọng số BM25
- Sử dụng embedding model tốt hơn

### Nếu Context Recall thấp (< 0.85)
- Tăng số lượng documents được retrieve (top_k)
- Cải thiện chunking strategy
- Thêm metadata filtering

### Nếu Context Precision thấp (< 0.85)
- Cải thiện reranking với model mạnh hơn
- Điều chỉnh RRF parameters trong hybrid search
- Tăng top_k trước reranking

## Liên hệ và Hỗ trợ

Nếu có vấn đề với hệ thống đánh giá, vui lòng:
1. Kiểm tra logs trong `evaluation_logs.csv`
2. Kiểm tra MLflow UI để xem detailed metrics
3. Liên hệ team AI/ML để hỗ trợ

## Tài liệu tham khảo

- [Ragas Documentation](https://docs.ragas.io/)
- [LLM-as-a-Judge Best Practices](https://arxiv.org/abs/2306.05685)
- [RAG Evaluation Metrics](https://www.deepset.ai/blog/rag-evaluation-metrics)
