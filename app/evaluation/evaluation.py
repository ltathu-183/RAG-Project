import logging
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # Sử dụng mô hình cục bộ gọn nhẹ để tính toán tương đồng ngữ nghĩa độc lập nhanh hơn
        logger.info(f"Loading local embedding model for evaluation metrics: {embedding_model_name}")
        self.eval_model = SentenceTransformer(embedding_model_name)

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def compute_exact_match(self, prediction: str, ground_truth: str) -> int:
        return 1 if prediction.strip().lower() == ground_truth.strip().lower() else 0

    def compute_semantic_similarity(self, prediction: str, ground_truth: str) -> float:
        if not prediction.strip() or not ground_truth.strip():
            return 0.0
        embeddings = self.eval_model.encode([prediction, ground_truth])
        return self._cosine_similarity(embeddings[0], embeddings[1])

    def compute_context_precision(self, retrieved_chunk_ids: List[str], ground_truth_chunk_id: str) -> float:
        """Đo lường xem chunk đúng có xuất hiện ở thứ hạng cao hay không (vị trí đầu ăn điểm nhiều hơn)."""
        if ground_truth_chunk_id not in retrieved_chunk_ids:
            return 0.0
        rank = retrieved_chunk_ids.index(ground_truth_chunk_id) + 1
        return 1.0 / rank

    def calculate_metrics(self, test_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Input format:
        [{
            "prediction": "Câu trả lời của RAG system",
            "ground_truth": "Đáp án extractive trích từ tài liệu",
            "retrieved_chunk_ids": ["c1", "c2", "c3"],
            "ground_truth_chunk_id": "c1"
        }]
        """
        if not test_results:
            return {}

        em_scores = []
        semantic_scores = []
        precision_scores = []

        for res in test_results:
            pred = res["prediction"]
            gt = res["ground_truth"]
            retrieved = res["retrieved_chunk_ids"]
            gt_id = res["ground_truth_chunk_id"]

            em_scores.append(self.compute_exact_match(pred, gt))
            semantic_scores.append(self.compute_semantic_similarity(pred, gt))
            precision_scores.append(self.compute_context_precision(retrieved, gt_id))

        return {
            "exact_match": float(np.mean(em_scores)),
            "semantic_similarity": float(np.mean(semantic_scores)),
            "context_precision": float(np.mean(precision_scores)),
            "total_samples": len(test_results)
        }