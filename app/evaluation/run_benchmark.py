import asyncio
import logging
import sys
from pathlib import Path
import os

# Thêm đường dẫn root vào sys.path để import được app/
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.llm_service import LLMService
from app.retrievers.naive_rag import NaiveRAGRetriever
from app.retrievers.bm25 import BM25Retriever
from evaluation.qa_generator import QAGenerator
from evaluation.ground_truth_builder import GroundTruthBuilder
from evaluation.benchmark import BenchmarkRunner

# Cấu hình logging ra màn hình terminal
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def main():
    # 0. Khởi tạo LLM Service (Cấu hình API Key của bạn tại đây hoặc qua ENV)
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Không tìm thấy biến môi trường GEMINI_API_KEY. Hãy kiểm tra lại lệnh export/set!")

    llm_service = LLMService(api_key=gemini_key)

    # 1. Chuẩn bị tài liệu mẫu (Knowledge Base) để test
    # Trong thực tế, bạn có thể viết hàm query từ metadata_db.py của bạn để lấy chunks lên
    mock_chunks = [
        {
            "chunk_id": "doc_01_chunk_01",
            "text": "Chính sách nghỉ phép năm 2026 quy định: Nhân viên chính thức (Full-time) được hưởng 15 ngày nghỉ phép có hưởng lương (PTO) mỗi năm. Nhân viên thử việc không được áp dụng chính sách này."
        },
        {
            "chunk_id": "doc_02_chunk_01",
            "text": "Quy trình an toàn thông tin bắt buộc mọi kỹ sư phải kích hoạt xác thực đa yếu tố (MFA) trước khi truy cập vào hệ thống Production. Việc chia sẻ tài khoản root bị nghiêm cấm hoàn toàn dưới mọi hình thức."
        }
    ]
    
    # Gom danh sách text thô để build index cho các hệ thống baselines
    raw_texts = [chunk["text"] for chunk in mock_chunks]
    chunks_map = {chunk["chunk_id"]: chunk["text"] for chunk in mock_chunks}

    # 2. GIAI ĐOẠN 1: Sinh bộ câu hỏi tự động (QA Generation)
    qa_gen = QAGenerator(llm_service=llm_service, concurrency_limit=2)
    qa_dataset = await qa_gen.generate_questions(mock_chunks, num_questions_per_chunk=2)
    
    if not qa_dataset:
        logger.error("Không thể sinh câu hỏi. Dừng pipeline.")
        return

    # 3. GIAI ĐOẠN 2: Trích xuất Ground Truth nghiêm ngặt (Anti-Hallucination)
    gt_builder = GroundTruthBuilder(llm_service=llm_service, concurrency_limit=2)
    gt_dataset = await gt_builder.build_ground_truth(qa_dataset, chunks_map)

    if not gt_dataset:
        logger.error("Không thể xây dựng bộ dữ liệu Ground Truth. Dừng pipeline.")
        return

    # 4. GIAI ĐOẠN 3: Khởi tạo các hệ thống tìm kiếm (Retrievers)
    logger.info("Đang khởi tạo các hệ thống tìm kiếm nền tảng...")
    
    naive_retriever = NaiveRAGRetriever()
    naive_retriever.build_index(raw_texts)

    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(raw_texts)

    # Đối với Advanced RAG, bạn có thể mock hoặc import trực tiếp vector_service của bạn vào đây
    # Để test nhanh, ta giả lập kết quả của Advanced RAG trả về chuẩn xác 100%
    class MockAdvancedRAG:
        async def retrieve(self, query: str, k: int = 3):
            # Giả lập trả về đúng chunk đích dựa trên câu hỏi
            return [mock_chunks[0]] if "phép" in query or "pto" in query.lower() else [mock_chunks[1]]
            
    advanced_retriever = MockAdvancedRAG()

    # Tạo bản đồ ánh xạ các hàm retrieve để nạp vào bộ đo benchmark
    retriever_map = {
        "bm25": bm25_retriever.retrieve,
        "naive": naive_retriever.retrieve,
        "advanced": advanced_retriever.retrieve
    }

    # 5. Định nghĩa LLM Callback chung cho bước Sinh câu trả lời (Generation)
    async def llm_generation_callback(question: str, contexts: list[str]) -> str:
        context_str = "\n---\n".join(contexts)
        prompt = (
            f"Sử dụng các bối cảnh sau đây để trả lời câu hỏi một cách ngắn gọn.\n"
            f"Bối cảnh:\n{context_str}\n\n"
            f"Câu hỏi: {question}\n"
            f"Trả lời:"
        )
        return await llm_service.generate(prompt=prompt)

    # 6. GIAI ĐOẠN 4: Kích hoạt Benchmark & Xuất báo cáo
    runner = BenchmarkRunner()
    ground_truth_file_path = "data/ground_truth_dataset.json"
    
    await runner.run_all_benchmarks(
        ground_truth_file=ground_truth_file_path,
        retriever_map=retriever_map,
        llm_callback=llm_generation_callback
    )
    logger.info("🎉 Toàn bộ tiến trình Benchmark hoàn tất thành công!")

if __name__ == "__main__":
    asyncio.run(main())