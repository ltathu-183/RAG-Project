"""Evaluation pipeline runner for RAG system."""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.ragas_evaluator import RAGASEvaluator, RAGEvaluation
from evaluation.mlflow_tracker import RAGExperimentTracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Run complete evaluation on golden dataset."""
    
    def __init__(self, golden_dataset_path: str, mlflow_uri: str = "http://localhost:5000"):
        """
        Initialize evaluation pipeline.
        
        Args:
            golden_dataset_path: Path to golden QA dataset JSON
            mlflow_uri: MLflow tracking server URI
        """
        self.golden_dataset_path = Path(golden_dataset_path)
        self.evaluator = RAGASEvaluator()
        self.tracker = RAGExperimentTracker(mlflow_uri=mlflow_uri)
        self.qa_pairs = self._load_golden_dataset()
    
    def _load_golden_dataset(self) -> List[Dict[str, Any]]:
        """Load golden QA pairs from JSON file."""
        if not self.golden_dataset_path.exists():
            raise FileNotFoundError(f"Golden dataset not found: {self.golden_dataset_path}")
        
        with open(self.golden_dataset_path, 'r') as f:
            data = json.load(f)
        
        qa_pairs = data.get("qa_pairs", [])
        logger.info(f"Loaded {len(qa_pairs)} QA pairs from golden dataset")
        return qa_pairs
    
    def _mock_retrieval(self, question: str) -> List[str]:
        """
        Mock retrieval for testing.
        In production, this would call actual retriever.
        
        Args:
            question: User question
            
        Returns:
            List of retrieved context chunks
        """
        # For now, return the supporting context from the QA pair
        for qa_pair in self.qa_pairs:
            if qa_pair["question"].lower() == question.lower():
                return [qa_pair["supporting_context"]]
        
        # Fallback: return generic context
        return ["The documents contain information related to your query."]
    
    def _mock_generation(self, question: str, context: List[str]) -> str:
        """
        Mock LLM generation for testing.
        In production, this would call actual LLM.
        
        Args:
            question: User question
            context: Retrieved context chunks
            
        Returns:
            Generated answer
        """
        # For now, return the expected answer if available
        for qa_pair in self.qa_pairs:
            if qa_pair["question"].lower() == question.lower():
                return qa_pair["expected_answer"]
        
        # Fallback: return generic answer
        if context:
            return f"Based on the available information: {context[0][:100]}..."
        return "I could not find relevant information to answer your question."
    
    async def evaluate_qa_pair(self, qa_pair: Dict[str, Any]) -> RAGEvaluation:
        """
        Evaluate a single QA pair end-to-end.
        
        Args:
            qa_pair: QA pair from golden dataset
            
        Returns:
            RAGEvaluation result
        """
        question = qa_pair["question"]
        expected_answer = qa_pair["expected_answer"]
        qa_id = qa_pair.get("id", f"qa_{hash(question)}")
        
        # Step 1: Retrieve
        start_time = time.time()
        retrieved_context = self._mock_retrieval(question)
        retrieval_time = time.time() - start_time
        
        # Step 2: Generate
        start_time = time.time()
        generated_answer = self._mock_generation(question, retrieved_context)
        generation_time = time.time() - start_time
        
        logger.info(f"Processing {qa_id}: {question[:50]}...")
        logger.info(f"  Retrieved: {len(retrieved_context)} chunks in {retrieval_time*1000:.1f}ms")
        logger.info(f"  Generated: {generated_answer[:50]}... in {generation_time*1000:.1f}ms")
        
        # Step 3: Evaluate
        start_time = time.time()
        evaluation = await self.evaluator.evaluate_single(
            qa_id=qa_id,
            question=question,
            ground_truth=expected_answer,
            retrieved_context=retrieved_context,
            generated_answer=generated_answer,
        )
        evaluation_time = time.time() - start_time
        evaluation.latency_ms = (retrieval_time + generation_time + evaluation_time) * 1000
        
        return evaluation
    
    async def run_full_evaluation(
        self,
        sample_size: int = 10,
        embedding_model: str = "BAAI/bge-m3-base",
        retriever_type: str = "dense",
        reranker: str = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> Dict[str, Any]:
        """
        Run full evaluation on golden dataset.
        
        Args:
            sample_size: Number of QA pairs to evaluate (None = all)
            embedding_model: Embedding model name
            retriever_type: Type of retrieval (dense, sparse, hybrid)
            reranker: Reranker model if used
            chunk_size: Document chunk size
            chunk_overlap: Chunk overlap
            
        Returns:
            Dictionary with evaluation results and metrics
        """
        logger.info("=" * 80)
        logger.info(f"Starting evaluation with {sample_size} samples")
        logger.info(f"Embedding: {embedding_model}")
        logger.info(f"Retriever: {retriever_type}")
        logger.info(f"Reranker: {reranker or 'none'}")
        logger.info("=" * 80)
        
        # Select sample
        qa_sample = self.qa_pairs[:sample_size] if sample_size else self.qa_pairs
        
        # Evaluate all pairs
        evaluations = await asyncio.gather(*[
            self.evaluate_qa_pair(qa_pair)
            for qa_pair in qa_sample
        ])
        
        # Compute aggregated metrics
        aggregated_metrics = self.evaluator.compute_aggregated_metrics(evaluations)
        
        results = {
            "evaluation_metadata": {
                "total_pairs_evaluated": len(evaluations),
                "embedding_model": embedding_model,
                "retriever_type": retriever_type,
                "reranker": reranker,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
            "evaluations": [
                {
                    "qa_id": e.qa_id,
                    "context_precision": e.context_precision,
                    "context_recall": e.context_recall,
                    "faithfulness": e.faithfulness,
                    "answer_relevancy": e.answer_relevancy,
                    "latency_ms": e.latency_ms,
                    "error": e.error,
                }
                for e in evaluations
            ],
            "aggregated_metrics": aggregated_metrics,
        }
        
        return results
    
    def log_evaluation_to_mlflow(
        self,
        evaluation_results: Dict[str, Any],
        run_name: str,
    ):
        """
        Log evaluation results to MLflow.
        
        Args:
            evaluation_results: Results from run_full_evaluation()
            run_name: Name for MLflow run
        """
        metadata = evaluation_results["evaluation_metadata"]
        
        self.tracker.log_evaluation_run(
            run_name=run_name,
            embedding_model=metadata["embedding_model"],
            retriever_type=metadata["retriever_type"],
            reranker=metadata.get("reranker"),
            chunk_size=metadata["chunk_size"],
            chunk_overlap=metadata["chunk_overlap"],
            evaluation_results=evaluation_results,
        )
        
        logger.info(f"Logged evaluation results to MLflow with run name: {run_name}")
    
    def export_results(
        self,
        evaluation_results: Dict[str, Any],
        output_dir: str,
    ):
        """
        Export evaluation results to files.
        
        Args:
            evaluation_results: Results from run_full_evaluation()
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export JSON
        json_file = output_path / "evaluation_results.json"
        with open(json_file, 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        logger.info(f"Exported JSON results to {json_file}")
        
        # Export summary
        summary_file = output_path / "evaluation_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("Evaluation Summary\n")
            f.write("=" * 80 + "\n\n")
            
            metadata = evaluation_results["evaluation_metadata"]
            f.write(f"Total QA Pairs Evaluated: {metadata['total_pairs_evaluated']}\n")
            f.write(f"Embedding Model: {metadata['embedding_model']}\n")
            f.write(f"Retriever Type: {metadata['retriever_type']}\n")
            f.write(f"Reranker: {metadata.get('reranker', 'none')}\n\n")
            
            f.write("Aggregated Metrics:\n")
            f.write("-" * 80 + "\n")
            
            metrics = evaluation_results["aggregated_metrics"]
            for metric_name, metric_value in sorted(metrics.items()):
                f.write(f"  {metric_name}: {metric_value:.4f}\n")
        
        logger.info(f"Exported summary to {summary_file}")


async def main():
    """Main evaluation script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument(
        "--golden-dataset",
        default="data/golden_datasets/financial_qa_dataset.json",
        help="Path to golden QA dataset",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of QA pairs to evaluate (default: 10 for testing)",
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-m3-base",
        help="Embedding model to use",
    )
    parser.add_argument(
        "--retriever-type",
        default="dense",
        choices=["dense", "sparse", "hybrid"],
        help="Type of retriever",
    )
    parser.add_argument(
        "--reranker",
        default=None,
        help="Reranker model to use",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluations/results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--mlflow-uri",
        default="http://localhost:5000",
        help="MLflow tracking server URI",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="MLflow run name (default: auto-generated)",
    )
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = EvaluationPipeline(
        golden_dataset_path=args.golden_dataset,
        mlflow_uri=args.mlflow_uri,
    )
    
    # Run evaluation
    results = await pipeline.run_full_evaluation(
        sample_size=args.sample_size,
        embedding_model=args.embedding_model,
        retriever_type=args.retriever_type,
        reranker=args.reranker,
    )
    
    # Log to MLflow
    run_name = args.run_name or f"{args.retriever_type}_{args.embedding_model.split('/')[-1]}"
    try:
        pipeline.log_evaluation_to_mlflow(results, run_name=run_name)
    except Exception as e:
        logger.warning(f"Could not log to MLflow: {e}")
    
    # Export results
    pipeline.export_results(results, output_dir=args.output_dir)
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("Evaluation Complete")
    logger.info("=" * 80)
    
    metrics = results["aggregated_metrics"]
    for metric_name in ["context_precision_mean", "context_recall_mean", "faithfulness_mean", "answer_relevancy_mean"]:
        if metric_name in metrics:
            logger.info(f"{metric_name}: {metrics[metric_name]:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
