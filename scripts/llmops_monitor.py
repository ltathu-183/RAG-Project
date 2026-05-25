"""
LLMOps Monitoring Module
Tracks:
- TTFT (Time to First Token) - Target: < 1.5 seconds
- Token Efficiency & Cost tracking with MLflow integration
- Performance metrics for RAG system
"""

import os
import time
import logging
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
from dataclasses import dataclass, asdict
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MLflow Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "rag_system_monitoring")

# Cost estimates (per 1K tokens) - Update based on actual pricing
COST_PER_1K_TOKENS = {
    "input": 0.0001,  # Example: $0.0001 per 1K input tokens
    "output": 0.0002  # Example: $0.0002 per 1K output tokens
}

# TTFT Threshold
TTFT_THRESHOLD = 1.5  # seconds


@dataclass
class RequestMetrics:
    """Metrics for a single RAG request"""
    timestamp: str
    query: str
    ttft: float  # Time to First Token
    total_latency: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    retrieval_time: float
    rerank_time: float
    generation_time: float
    num_retrieved_docs: int
    num_reranked_docs: int
    model_name: str
    embedding_model: str
    cost_usd: float


class LLMOpsMonitor:
    """Monitor RAG system performance with MLflow integration"""
    
    def __init__(
        self,
        tracking_uri: str = MLFLOW_TRACKING_URI,
        experiment_name: str = MLFLOW_EXPERIMENT_NAME
    ):
        """
        Initialize LLMOps Monitor
        
        Args:
            tracking_uri: MLflow tracking URI
            experiment_name: Name of MLflow experiment
        """
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.client = None
        self.experiment_id = None
        
        # Initialize MLflow
        self._setup_mlflow()
        
        # In-memory metrics cache
        self.metrics_cache: List[RequestMetrics] = []
    
    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            self.client = MlflowClient(tracking_uri=self.tracking_uri)
            
            # Get or create experiment
            experiment = self.client.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = self.client.create_experiment(self.experiment_name)
                logger.info(f"Created new MLflow experiment: {self.experiment_name}")
            else:
                experiment_id = experiment.experiment_id
                logger.info(f"Using existing MLflow experiment: {self.experiment_name}")
            
            self.experiment_id = experiment_id
            
        except Exception as e:
            logger.error(f"Failed to setup MLflow: {e}")
            logger.warning("Continuing without MLflow tracking")
    
    def start_request(self, query: str) -> Dict[str, Any]:
        """
        Start tracking a new request
        
        Args:
            query: User query
            
        Returns:
            Request tracking dictionary
        """
        return {
            "query": query,
            "start_time": time.time(),
            "first_token_time": None,
            "retrieval_start": None,
            "retrieval_end": None,
            "rerank_start": None,
            "rerank_end": None,
            "generation_start": None,
            "generation_end": None,
            "input_tokens": 0,
            "output_tokens": 0
        }
    
    def record_retrieval(self, tracking: Dict[str, Any], retrieval_time: float, num_docs: int):
        """Record retrieval metrics"""
        tracking["retrieval_time"] = retrieval_time
        tracking["num_retrieved_docs"] = num_docs
    
    def record_rerank(self, tracking: Dict[str, Any], rerank_time: float, num_docs: int):
        """Record reranking metrics"""
        tracking["rerank_time"] = rerank_time
        tracking["num_reranked_docs"] = num_docs
    
    def record_first_token(self, tracking: Dict[str, Any]):
        """Record first token time (TTFT)"""
        if tracking["first_token_time"] is None:
            tracking["first_token_time"] = time.time()
    
    def record_generation(self, tracking: Dict[str, Any], generation_time: float, 
                         input_tokens: int, output_tokens: int):
        """Record generation metrics"""
        tracking["generation_time"] = generation_time
        tracking["input_tokens"] = input_tokens
        tracking["output_tokens"] = output_tokens
    
    def end_request(
        self,
        tracking: Dict[str, Any],
        model_name: str,
        embedding_model: str
    ) -> RequestMetrics:
        """
        End request tracking and calculate metrics
        
        Args:
            tracking: Request tracking dictionary
            model_name: Name of LLM model
            embedding_model: Name of embedding model
            
        Returns:
            RequestMetrics object
        """
        end_time = time.time()
        start_time = tracking["start_time"]
        
        # Calculate TTFT
        ttft = 0.0
        if tracking["first_token_time"] is not None:
            ttft = tracking["first_token_time"] - start_time
        
        # Calculate total latency
        total_latency = end_time - start_time
        
        # Calculate total tokens
        total_tokens = tracking["input_tokens"] + tracking["output_tokens"]
        
        # Calculate cost
        cost_usd = (
            (tracking["input_tokens"] / 1000) * COST_PER_1K_TOKENS["input"] +
            (tracking["output_tokens"] / 1000) * COST_PER_1K_TOKENS["output"]
        )
        
        # Create metrics object
        metrics = RequestMetrics(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            query=tracking["query"],
            ttft=ttft,
            total_latency=total_latency,
            input_tokens=tracking["input_tokens"],
            output_tokens=tracking["output_tokens"],
            total_tokens=total_tokens,
            retrieval_time=tracking.get("retrieval_time", 0),
            rerank_time=tracking.get("rerank_time", 0),
            generation_time=tracking.get("generation_time", 0),
            num_retrieved_docs=tracking.get("num_retrieved_docs", 0),
            num_reranked_docs=tracking.get("num_reranked_docs", 0),
            model_name=model_name,
            embedding_model=embedding_model,
            cost_usd=cost_usd
        )
        
        # Add to cache
        self.metrics_cache.append(metrics)
        
        # Log to MLflow
        self._log_to_mlflow(metrics)
        
        # Check TTFT threshold
        if ttft > TTFT_THRESHOLD:
            logger.warning(f"TTFT {ttft:.2f}s exceeds threshold {TTFT_THRESHOLD}s")
        else:
            logger.info(f"TTFT {ttft:.2f}s within threshold {TTFT_THRESHOLD}s")
        
        return metrics
    
    def _log_to_mlflow(self, metrics: RequestMetrics):
        """Log metrics to MLflow"""
        if self.client is None:
            return
        
        try:
            with mlflow.start_run(experiment_id=self.experiment_id):
                # Log metrics
                mlflow.log_metric("ttft", metrics.ttft)
                mlflow.log_metric("total_latency", metrics.total_latency)
                mlflow.log_metric("input_tokens", metrics.input_tokens)
                mlflow.log_metric("output_tokens", metrics.output_tokens)
                mlflow.log_metric("total_tokens", metrics.total_tokens)
                mlflow.log_metric("retrieval_time", metrics.retrieval_time)
                mlflow.log_metric("rerank_time", metrics.rerank_time)
                mlflow.log_metric("generation_time", metrics.generation_time)
                mlflow.log_metric("num_retrieved_docs", metrics.num_retrieved_docs)
                mlflow.log_metric("num_reranked_docs", metrics.num_reranked_docs)
                mlflow.log_metric("cost_usd", metrics.cost_usd)
                
                # Log parameters
                mlflow.log_param("model_name", metrics.model_name)
                mlflow.log_param("embedding_model", metrics.embedding_model)
                
                # Log query as tag
                mlflow.set_tag("query", metrics.query[:100])  # Truncate if too long
                
        except Exception as e:
            logger.error(f"Failed to log to MLflow: {e}")
    
    def get_aggregated_metrics(self, num_requests: int = 100) -> Dict[str, Any]:
        """
        Get aggregated metrics for recent requests
        
        Args:
            num_requests: Number of recent requests to aggregate
            
        Returns:
            Dictionary with aggregated metrics
        """
        recent_metrics = self.metrics_cache[-num_requests:]
        
        if not recent_metrics:
            return {"error": "No metrics available"}
        
        # Calculate aggregates
        total_requests = len(recent_metrics)
        avg_ttft = sum(m.ttft for m in recent_metrics) / total_requests
        avg_latency = sum(m.total_latency for m in recent_metrics) / total_requests
        avg_input_tokens = sum(m.input_tokens for m in recent_metrics) / total_requests
        avg_output_tokens = sum(m.output_tokens for m in recent_metrics) / total_requests
        avg_total_tokens = sum(m.total_tokens for m in recent_metrics) / total_requests
        total_cost = sum(m.cost_usd for m in recent_metrics)
        
        # TTFT compliance rate
        ttft_compliant = sum(1 for m in recent_metrics if m.ttft <= TTFT_THRESHOLD)
        ttft_compliance_rate = ttft_compliant / total_requests
        
        return {
            "total_requests": total_requests,
            "avg_ttft": avg_ttft,
            "avg_latency": avg_latency,
            "avg_input_tokens": avg_input_tokens,
            "avg_output_tokens": avg_output_tokens,
            "avg_total_tokens": avg_total_tokens,
            "total_cost_usd": total_cost,
            "cost_per_1k_requests": (total_cost / total_requests) * 1000,
            "ttft_compliance_rate": ttft_compliance_rate,
            "ttft_threshold": TTFT_THRESHOLD
        }
    
    def export_metrics(self, output_path: str = "llmops_metrics.json"):
        """
        Export metrics to JSON file
        
        Args:
            output_path: Path to export metrics
        """
        metrics_data = [asdict(m) for m in self.metrics_cache]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Metrics exported to {output_path}")
    
    def clear_cache(self):
        """Clear metrics cache"""
        self.metrics_cache.clear()
        logger.info("Metrics cache cleared")


# Global monitor instance
_monitor_instance = None

def get_monitor(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> LLMOpsMonitor:
    """
    Get global monitor instance (singleton pattern)
    
    Args:
        tracking_uri: MLflow tracking URI
        experiment_name: Name of MLflow experiment
        
    Returns:
        LLMOpsMonitor instance
    """
    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = LLMOpsMonitor(tracking_uri, experiment_name)
    return _monitor_instance


def estimate_tokens(text: str) -> int:
    """
    Estimate number of tokens in text
    Rough estimate: ~4 characters per token for English, ~2 for Vietnamese
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    # Simple heuristic: average token is ~4 characters
    return len(text) // 4


if __name__ == "__main__":
    # Test the monitor
    monitor = get_monitor()
    
    # Simulate a request
    tracking = monitor.start_request("What is the revenue in Q1 2024?")
    time.sleep(0.1)  # Simulate retrieval
    monitor.record_retrieval(tracking, 0.1, 10)
    time.sleep(0.05)  # Simulate rerank
    monitor.record_rerank(tracking, 0.05, 5)
    time.sleep(0.2)  # Simulate generation
    monitor.record_first_token(tracking)
    monitor.record_generation(tracking, 0.5, 100, 50)
    
    metrics = monitor.end_request(tracking, "llama3.2:1b", "BAAI/bge-large-en-v1.5")
    print(f"Metrics: {metrics}")
    
    # Get aggregated metrics
    agg = monitor.get_aggregated_metrics()
    print(f"Aggregated: {agg}")
