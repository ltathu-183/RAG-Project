import json
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

class QAGenerator:
    def __init__(self, llm_service: LLMService, concurrency_limit: int = 3):
        self.llm_service = llm_service
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.output_dir = Path("data")
        self.output_dir.mkdir(exist_ok=True)

    def _clean_json_response(self, text: str) -> List[str]:
        """Loại bỏ markdown block ```json ... ``` nếu Gemini tự động bọc vào."""
        clean_text = text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        
        data = json.loads(clean_text.strip())
        return data.get("questions", []) if isinstance(data, dict) else data

    async def _generate_for_single_chunk(self, chunk: Dict[str, str], num_q: int) -> List[Dict[str, Any]]:
        async with self.semaphore:
            prompt = (
                f"Based strictly on the following text chunk, generate exactly {num_q} diverse questions. "
                "Provide a mix of factual, multi-hop, or procedural questions.\n"
                "CRITICAL: Do NOT generate answers. Return ONLY a valid JSON object matching this structure:\n"
                "{\n  \"questions\": [\"question 1\", \"question 2\"]\n}\n"
                "Do not include any explanation outside the JSON.\n\n"
                f"Source Text:\n{chunk['text']}"
            )
            try:
                raw_response = await self.llm_service.generate(prompt=prompt)
                questions = self._clean_json_response(raw_response)
                
                return [
                    {
                        "question_id": f"q_{chunk['chunk_id']}_{idx}",
                        "question": q,
                        "source_chunk_id": chunk["chunk_id"]
                    }
                    for idx, q in enumerate(questions)
                ]
            except Exception as e:
                logger.error(f"Thất bại khi sinh câu hỏi cho chunk {chunk['chunk_id']}: {str(e)}")
                return []

    async def generate_questions(self, chunks: List[Dict[str, str]], num_questions_per_chunk: int = 2) -> List[Dict[str, Any]]:
        """
        Input format: chunks = [{"chunk_id": "c1", "text": "văn bản mẫu..."}]
        """
        logger.info(f"Bắt đầu sinh câu hỏi tự động cho {len(chunks)} chunks bằng Gemini...")
        tasks = [self._generate_for_single_chunk(chunk, num_questions_per_chunk) for chunk in chunks]
        results = await asyncio.gather(*tasks)
        
        # Flatten list kết quả
        qa_dataset = [item for sublist in results for item in sublist]
        
        # Lưu vào phân vùng data/
        output_path = self.output_dir / "generated_questions.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(qa_dataset, f, indent=4, ensure_ascii=False)
            
        logger.info(f"Hoàn thành! Đã lưu {len(qa_dataset)} câu hỏi vào {output_path}")
        return qa_dataset