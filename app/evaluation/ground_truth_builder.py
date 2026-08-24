import json
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

class GroundTruthBuilder:
    def __init__(self, llm_service: LLMService, concurrency_limit: int = 3):
        self.llm_service = llm_service
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.output_dir = Path("data")
        self.output_dir.mkdir(exist_ok=True)

    def _clean_json_response(self, text: str) -> str:
        clean_text = text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        
        data = json.loads(clean_text.strip())
        return data.get("extracted_answer", "").strip()

    async def _extract_ground_truth(self, item: Dict[str, Any], chunk_text: str) -> Dict[str, Any]:
        async with self.semaphore:
            prompt = (
                "You are a strict data extraction bot. Extract the EXACT quote or text span from the "
                "provided Source Text that directly answers the question.\n"
                "CRITICAL RULES:\n"
                "1. Do NOT rephrase, do NOT fix grammar, do NOT assume outside knowledge.\n"
                "2. The extraction must be 100% identical substring of the source text.\n"
                "3. If the answer cannot be found, return empty string.\n\n"
                "Return ONLY a valid JSON object matching this structure:\n"
                "{\n  \"extracted_answer\": \"exact sequence of characters from text\"\n}\n\n"
                f"Question: {item['question']}\n"
                f"Source Text:\n{chunk_text}"
            )
            try:
                raw_response = await self.llm_service.generate(prompt=prompt)
                extracted_answer = self._clean_json_response(raw_response)
                
                # Bắt buộc kiểm tra ranh giới dữ liệu để chống ảo giác (Anti-Hallucination Guardrail)
                if extracted_answer and extracted_answer.lower() not in chunk_text.lower():
                    logger.warning(f"Phát hiện LLM tự ý sinh text cho câu {item['question_id']}. Bỏ qua để đảm bảo tính extractive.")
                    return {}
                    
                return {
                    "question_id": item["question_id"],
                    "question": item["question"],
                    "ground_truth": extracted_answer,
                    "supporting_chunk_id": item["source_chunk_id"]
                }
            except Exception as e:
                logger.error(f"Lỗi khi xây dựng Ground Truth cho câu {item['question_id']}: {str(e)}")
                return {}

    async def build_ground_truth(self, qa_dataset: List[Dict[str, Any]], chunks_map: Dict[str, str]) -> List[Dict[str, Any]]:
        """
        chunks_map format: {"chunk_id_1": "Nội dung văn bản tương ứng..."}
        """
        logger.info("Bắt đầu trích xuất Ground Truth thuần túy từ văn bản gốc...")
        tasks = []
        for item in qa_dataset:
            chunk_text = chunks_map.get(item["source_chunk_id"], "")
            if chunk_text:
                tasks.append(self._extract_ground_truth(item, chunk_text))
                
        results = await asyncio.gather(*tasks)
        ground_truth_dataset = [res for res in results if res] # Loại bỏ các bản ghi lỗi hoặc rỗng
        
        output_path = self.output_dir / "ground_truth_dataset.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(ground_truth_dataset, f, indent=4, ensure_ascii=False)
            
        logger.info(f"Hoàn thành xây dựng bộ Ground Truth. Đã lưu {len(ground_truth_dataset)} items vào {output_path}")
        return ground_truth_dataset