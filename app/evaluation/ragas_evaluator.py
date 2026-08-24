"""RAGAS evaluation metrics for RAG pipeline quality assessment."""

import asyncio
import json
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
import logging

from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
)
from ragas.run_config import RunConfig
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RAGEvaluation:
    """Single QA pair evaluation result."""
    qa_id: str
    question: str
    ground_truth: str
    retrieved_context: List[str]
    generated_answer: str
    
    # RAGAS metrics
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    
    # Metadata
    latency_ms: Optional[float] = None
    error: Optional[str] = None


class RAGASEvaluator:
    """Wrapper for RAGAS metrics computation."""
    
    def __init__(self):
        """Initialize RAGAS metrics."""
        self.context_precision = ContextPrecision()
        self.context_recall = ContextRecall()
        self.faithfulness = Faithfulness()
        self.answer_relevancy = AnswerRelevancy()
        
    async def evaluate_single(
        self,
        qa_id: str,
        question: str,
        ground_truth: str,
        retrieved_context: List[str],
        generated_answer: str,
    ) -> RAGEvaluation:
        """
        Evaluate a single QA pair using RAGAS metrics.
        
        Args:
            qa_id: Unique identifier for QA pair
            question: User query
            ground_truth: Expected answer from golden dataset
            retrieved_context: List of retrieved document chunks
            generated_answer: LLM-generated answer to query
            
        Returns:
            RAGEvaluation with computed metrics
        """
        eval_result = RAGEvaluation(
            qa_id=qa_id,
            question=question,
            ground_truth=ground_truth,
            retrieved_context=retrieved_context,
            generated_answer=generated_answer,
        )
        
        try:
            # Context Precision: % of retrieved chunks that are relevant to question
            context_str = "\n".join(retrieved_context)
            try:
                cp_score = await self.context_precision.ascore(
                    question=question,
                    contexts=retrieved_context,
                    ground_truth=ground_truth,  # Fix: required by RAGAS v0.1+
                )
                eval_result.context_precision = cp_score
                logger.info(f"Context Precision for {qa_id}: {cp_score:.3f}")
            except Exception as e:
                logger.error(f"Context Precision evaluation failed: {e}")
                eval_result.context_precision = None
            
            # Context Recall: % of answer-supporting chunks that were retrieved
            try:
                cr_score = await self.context_recall.ascore(
                    ground_truth=ground_truth,
                    contexts=retrieved_context,
                )
                eval_result.context_recall = cr_score
                logger.info(f"Context Recall for {qa_id}: {cr_score:.3f}")
            except Exception as e:
                logger.error(f"Context Recall evaluation failed: {e}")
                eval_result.context_recall = None
            
            # Faithfulness: % of claims in answer grounded in context
            try:
                faith_score = await self.faithfulness.ascore(
                    question=question,  # Fix: required by RAGAS v0.1+
                    answer=generated_answer,
                    contexts=retrieved_context,
                )
                eval_result.faithfulness = faith_score
                logger.info(f"Faithfulness for {qa_id}: {faith_score:.3f}")
            except Exception as e:
                logger.error(f"Faithfulness evaluation failed: {e}")
                eval_result.faithfulness = None
            
            # Answer Relevancy: degree to which answer addresses question
            try:
                ar_score = await self.answer_relevancy.ascore(
                    question=question,
                    answer=generated_answer,
                )
                eval_result.answer_relevancy = ar_score
                logger.info(f"Answer Relevancy for {qa_id}: {ar_score:.3f}")
            except Exception as e:
                logger.error(f"Answer Relevancy evaluation failed: {e}")
                eval_result.answer_relevancy = None
                
        except Exception as e:
            logger.error(f"Evaluation failed for {qa_id}: {e}")
            eval_result.error = str(e)
        
        return eval_result
    
    async def evaluate_batch(
        self,
        evaluations: List[Dict[str, Any]]
    ) -> List[RAGEvaluation]:
        """
        Evaluate multiple QA pairs in parallel.
        
        Args:
            evaluations: List of evaluation dicts with keys:
                - qa_id, question, ground_truth, retrieved_context, generated_answer
                
        Returns:
            List of RAGEvaluation results
        """
        tasks = [
            self.evaluate_single(
                qa_id=e["qa_id"],
                question=e["question"],
                ground_truth=e["ground_truth"],
                retrieved_context=e["retrieved_context"],
                generated_answer=e["generated_answer"],
            )
            for e in evaluations
        ]
        
        results = await asyncio.gather(*tasks)
        return results
    
    def compute_aggregated_metrics(
        self,
        evaluations: List[RAGEvaluation]
    ) -> Dict[str, float]:
        """
        Compute aggregated metrics across multiple evaluations.
        
        Args:
            evaluations: List of RAGEvaluation results
            
        Returns:
            Dict with aggregated metrics (mean, std, min, max)
        """
        df = pd.DataFrame([asdict(e) for e in evaluations])
        
        metrics = {}
        for metric_col in ['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy']:
            valid_scores = df[metric_col].dropna()
            if len(valid_scores) > 0:
                metrics[f"{metric_col}_mean"] = float(valid_scores.mean())
                metrics[f"{metric_col}_std"] = float(valid_scores.std())
                metrics[f"{metric_col}_min"] = float(valid_scores.min())
                metrics[f"{metric_col}_max"] = float(valid_scores.max())
                metrics[f"{metric_col}_count"] = len(valid_scores)
        
        return metrics
    
    def export_results_json(
        self,
        evaluations: List[RAGEvaluation],
        filepath: str
    ):
        """
        Export evaluation results to JSON.
        
        Args:
            evaluations: List of RAGEvaluation results
            filepath: Output JSON file path
        """
        data = {
            "evaluations": [asdict(e) for e in evaluations],
            "aggregated_metrics": self.compute_aggregated_metrics(evaluations),
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported evaluation results to {filepath}")
    
    def export_results_csv(
        self,
        evaluations: List[RAGEvaluation],
        filepath: str
    ):
        """
        Export evaluation results to CSV.
        
        Args:
            evaluations: List of RAGEvaluation results
            filepath: Output CSV file path
        """
        df = pd.DataFrame([asdict(e) for e in evaluations])
        df.to_csv(filepath, index=False)
        
        logger.info(f"Exported evaluation results to {filepath}")


# Convenience functions for quick evaluation
async def evaluate_rag_pipeline(
    qa_id: str,
    question: str,
    ground_truth: str,
    retrieved_context: List[str],
    generated_answer: str,
) -> RAGEvaluation:
    """
    Quick evaluation of a single RAG query.
    
    Usage:
        result = await evaluate_rag_pipeline(
            qa_id="q1",
            question="What was Apple's FY2024 revenue?",
            ground_truth="$391.035 billion",
            retrieved_context=["Apple reported $391.035B in FY2024"],
            generated_answer="Apple's FY2024 revenue was $391.035 billion"
        )
    """
    evaluator = RAGASEvaluator()
    return await evaluator.evaluate_single(
        qa_id=qa_id,
        question=question,
        ground_truth=ground_truth,
        retrieved_context=retrieved_context,
        generated_answer=generated_answer,
    )
