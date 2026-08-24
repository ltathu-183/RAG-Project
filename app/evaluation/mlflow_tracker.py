from app.core.config import get_settings
"""MLflow experiment tracking for RAG pipeline optimization."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime
import hashlib

import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd

logger = logging.getLogger(__name__)


class RAGExperimentTracker:
    """Track RAG experiments and hyperparameters using MLflow."""
    
    EXPERIMENT_NAME = "financial_rag_optimization"
    
    def __init__(self, mlflow_uri: str = "http://localhost:5000"):
        """
        Initialize MLflow experiment tracker.
        
        Args:
            mlflow_uri: MLflow tracking server URI
        """
        mlflow.set_tracking_uri(mlflow_uri)
        self.client = MlflowClient(tracking_uri=mlflow_uri)
        self._setup_experiment()
    
    def _setup_experiment(self):
        """Create or get experiment."""
        try:
            self.experiment = mlflow.get_experiment_by_name(self.EXPERIMENT_NAME)
            if self.experiment is None:
                exp_id = mlflow.create_experiment(self.EXPERIMENT_NAME)
                self.experiment = mlflow.get_experiment(exp_id)
            logger.info(f"Using MLflow experiment: {self.EXPERIMENT_NAME}")
        except Exception as e:
            logger.error(f"Failed to setup MLflow experiment: {e}")
            raise
    
    def start_run(self, run_name: str, description: str = ""):
        """
        Start a new MLflow run.
        
        Args:
            run_name: Name for the run
            description: Optional description
        """
        mlflow.start_run(
            experiment_id=self.experiment.experiment_id,
            run_name=run_name,
            description=description,
        )
        logger.info(f"Started MLflow run: {run_name}")
    
    def log_params(self, params: Dict[str, Any]):
        """
        Log hyperparameters.
        
        Args:
            params: Dictionary of parameters
        """
        for key, value in params.items():
            # MLflow only accepts strings, numbers, and booleans
            if isinstance(value, (str, int, float, bool)):
                mlflow.log_param(key, value)
            else:
                # Convert complex types to JSON string
                mlflow.log_param(key, json.dumps(value))
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics (must be numeric)
            step: Optional step number
        """
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value, step=step)
    
    def log_artifacts(self, local_dir: str, artifact_path: str = ""):
        """
        Log artifacts (files, plots, etc).
        
        Args:
            local_dir: Local directory to log
            artifact_path: Path in MLflow artifact store
        """
        mlflow.log_artifacts(local_dir, artifact_path=artifact_path)
        logger.info(f"Logged artifacts from {local_dir}")
    
    def end_run(self, status: str = "FINISHED"):
        """
        End current MLflow run.
        
        Args:
            status: Run status (FINISHED, FAILED, KILLED)
        """
        mlflow.end_run(status=status)
        logger.info(f"Ended MLflow run with status: {status}")
    
    def log_evaluation_run(
        self,
        run_name: str,
        embedding_model: str,
        retriever_type: str,
        reranker: Optional[str],
        chunk_size: int,
        chunk_overlap: int,
        evaluation_results: Dict[str, Any],
    ):
        """
        Log a complete evaluation run with all parameters and metrics.
        
        Args:
            run_name: Name for this evaluation run
            embedding_model: Embedding model used (e.g., "BAAI/bge-m3-base")
            retriever_type: Type of retrieval (dense, sparse, hybrid)
            reranker: Reranker model if used (e.g., "BAAI/bge-reranker-v2-m3")
            chunk_size: Document chunk size in tokens
            chunk_overlap: Overlap between chunks
            evaluation_results: Dict with metrics from RAGASEvaluator
        """
        try:
            self.start_run(run_name=run_name)
            
            # Log hyperparameters
            self.log_params({
                "embedding_model": embedding_model,
                "retriever_type": retriever_type,
                "reranker": reranker or "none",
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            })
            
            # Log evaluation metrics
            aggregated_metrics = evaluation_results.get("aggregated_metrics", {})
            self.log_metrics(aggregated_metrics)
            
            # Log evaluation details as JSON artifact
            artifacts_dir = Path("/tmp/rag_eval")
            artifacts_dir.mkdir(exist_ok=True)
            
            eval_file = artifacts_dir / f"evaluation_{datetime.now().isoformat()}.json"
            with open(eval_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
            
            self.log_artifacts(str(artifacts_dir), artifact_path="evaluations")
            
            self.end_run()
            
        except Exception as e:
            logger.error(f"Failed to log evaluation run: {e}")
            self.end_run(status="FAILED")
            raise


class ExperimentComparison:
    """Compare multiple experiment runs."""
    
    def __init__(self, mlflow_uri: str = "http://localhost:5000"):
        """
        Initialize comparison tool.
        
        Args:
            mlflow_uri: MLflow tracking server URI
        """
        self.client = MlflowClient(tracking_uri=mlflow_uri)
    
    def get_experiment_runs(self, experiment_name: str) -> pd.DataFrame:
        """
        Get all runs for an experiment.
        
        Args:
            experiment_name: Name of experiment
            
        Returns:
            DataFrame with run data
        """
        exp = self.client.get_experiment_by_name(experiment_name)
        if not exp:
            logger.warning(f"Experiment {experiment_name} not found")
            return pd.DataFrame()
        
        runs = self.client.search_runs(experiment_ids=[exp.experiment_id])
        
        # Convert to DataFrame
        rows = []
        for run in runs:
            row = {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
            }
            
            # Add parameters
            for key, value in run.data.params.items():
                row[f"param_{key}"] = value
            
            # Add metrics
            for key, value in run.data.metrics.items():
                row[f"metric_{key}"] = value
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def compare_runs(
        self,
        experiment_name: str,
        metric_name: str = "metric_context_precision_mean",
        ascending: bool = False,
    ) -> pd.DataFrame:
        """
        Compare runs and rank by metric.
        
        Args:
            experiment_name: Name of experiment
            metric_name: Metric to rank by
            ascending: Sort ascending (False = best first)
            
        Returns:
            Sorted DataFrame of runs
        """
        df = self.get_experiment_runs(experiment_name)
        
        if df.empty:
            logger.warning("No runs found to compare")
            return df
        
        if metric_name not in df.columns:
            logger.warning(f"Metric {metric_name} not found in runs")
            return df
        
        # Sort by metric
        df_sorted = df.sort_values(metric_name, ascending=ascending)
        
        logger.info(f"\nTop 5 runs by {metric_name}:")
        print(df_sorted[[
            'run_name', 'param_embedding_model', 'param_retriever_type', 
            metric_name
        ]].head(5).to_string())
        
        return df_sorted
    
    def export_comparison_table(
        self,
        experiment_name: str,
        output_file: str,
        metric_name: str = "metric_context_precision_mean",
    ):
        """
        Export comparison table to CSV.
        
        Args:
            experiment_name: Name of experiment
            output_file: Output CSV file path
            metric_name: Metric to rank by
        """
        df = self.compare_runs(experiment_name, metric_name=metric_name)
        
        # Select key columns for display
        display_cols = [
            'run_name',
            'param_embedding_model',
            'param_retriever_type',
            'param_reranker',
            'param_chunk_size',
            'metric_context_precision_mean',
            'metric_context_recall_mean',
            'metric_faithfulness_mean',
            'metric_answer_relevancy_mean',
        ]
        
        available_cols = [c for c in display_cols if c in df.columns]
        df_export = df[available_cols]
        
        df_export.to_csv(output_file, index=False)
        logger.info(f"Exported comparison table to {output_file}")
        
        return df_export


# Example usage for documentation
if __name__ == "__main__":
    """
    Example: Log an evaluation run
    
    tracker = RAGExperimentTracker()
    
    evaluation_results = {
        "aggregated_metrics": {
            "context_precision_mean": 0.87,
            "context_recall_mean": 0.82,
            "faithfulness_mean": 0.91,
            "answer_relevancy_mean": 0.88,
        }
    }
    
    tracker.log_evaluation_run(
        run_name="hybrid_retrieval_v1",
        embedding_model="BAAI/bge-m3-base",
        retriever_type="hybrid",
        reranker="BAAI/bge-reranker-v2-m3",
        chunk_size=512,
        chunk_overlap=50,
        evaluation_results=evaluation_results,
    )
    
    # Compare runs
    comparison = ExperimentComparison()
    df = comparison.compare_runs("financial_rag_optimization")
    comparison.export_comparison_table(
        "financial_rag_optimization",
        "benchmark_comparison.csv"
    )
    """
