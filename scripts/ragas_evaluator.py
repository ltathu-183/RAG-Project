"""
Ragas-based Automated Quality Evaluation for RAG Systems
Implements LLM-as-a-Judge evaluation with 4 key metrics:
- Faithfulness (>0.90): Ensures LLM only answers based on retrieved context
- Answer Relevance (>0.85): Measures how directly the answer addresses the question
- Context Recall (>0.85): Measures if retrieval found all necessary documents
- Context Precision (>0.85): Measures if retrieval ranked documents correctly
"""

import os
import pandas as pd
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevance,
    context_recall,
    context_precision
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# KPI Thresholds
KPI_THRESHOLDS = {
    "faithfulness": 0.90,
    "answer_relevance": 0.85,
    "context_recall": 0.85,
    "context_precision": 0.85
}

class RagasEvaluator:
    """Automated RAG evaluation using Ragas framework with LLM-as-a-Judge"""
    
    def __init__(
        self,
        vector_db_path: str,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        llm_model: str = "llama3.2:1b",
        test_set_path: Optional[str] = None
    ):
        """
        Initialize Ragas Evaluator
        
        Args:
            vector_db_path: Path to FAISS vector database
            embedding_model: Name of embedding model
            llm_model: Name of LLM model
            test_set_path: Optional path to test set Excel file
        """
        self.vector_db_path = vector_db_path
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.test_set_path = test_set_path
        
        # Initialize components
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vector_db = None
        self.llm = OllamaLLM(model=llm_model)
        
        # Load vector database
        self._load_vector_db()
        
    def _load_vector_db(self):
        """Load FAISS vector database"""
        if os.path.exists(self.vector_db_path):
            logger.info(f"Loading vector database from {self.vector_db_path}")
            self.vector_db = FAISS.load_local(
                self.vector_db_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info("Vector database loaded successfully")
        else:
            raise FileNotFoundError(f"Vector database not found at {self.vector_db_path}")
    
    def load_test_set(self, test_set_path: str) -> pd.DataFrame:
        """
        Load test set from Excel file
        
        Expected columns: question, ground_truth, contexts (optional)
        
        Args:
            test_set_path: Path to test set Excel file
            
        Returns:
            DataFrame with test questions
        """
        if not os.path.exists(test_set_path):
            raise FileNotFoundError(f"Test set not found at {test_set_path}")
        
        df = pd.read_excel(test_set_path)
        logger.info(f"Loaded test set with {len(df)} questions")
        
        # Validate required columns
        required_cols = ['question', 'ground_truth']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        return df
    
    def generate_answer(self, question: str, k: int = 5) -> Dict[str, Any]:
        """
        Generate answer for a question using the RAG system
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer, contexts, and metadata
        """
        # Retrieve relevant documents
        docs = self.vector_db.similarity_search(question, k=k)
        contexts = [doc.page_content for doc in docs]
        
        # Build context string
        context_str = "\n\n".join([f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)])
        
        # Generate answer
        prompt_template = """Bạn là chuyên gia phân tích tài chính. Dựa vào thông tin sau:
{context}
Câu hỏi: {question}
Trả lời chuyên sâu (Tiếng Việt):"""
        
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        final_prompt = prompt.format(context=context_str, question=question)
        
        answer = self.llm.invoke(final_prompt)
        
        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "retrieved_docs": docs
        }
    
    def prepare_ragas_dataset(self, test_df: pd.DataFrame) -> Dataset:
        """
        Prepare dataset for Ragas evaluation
        
        Args:
            test_df: DataFrame with test questions
            
        Returns:
            HuggingFace Dataset for Ragas
        """
        data = []
        
        for idx, row in test_df.iterrows():
            question = row['question']
            ground_truth = row['ground_truth']
            
            logger.info(f"Processing question {idx + 1}/{len(test_df)}: {question}")
            
            # Generate answer and retrieve contexts
            result = self.generate_answer(question, k=5)
            
            data.append({
                "question": question,
                "answer": result['answer'],
                "contexts": result['contexts'],
                "ground_truth": ground_truth
            })
        
        return Dataset.from_list(data)
    
    def run_evaluation(
        self,
        test_set_path: Optional[str] = None,
        output_path: str = "ragas_evaluation_report.xlsx"
    ) -> Dict[str, Any]:
        """
        Run Ragas evaluation on test set
        
        Args:
            test_set_path: Path to test set (uses default if not provided)
            output_path: Path to save evaluation report
            
        Returns:
            Dictionary with evaluation results
        """
        # Load test set
        test_path = test_set_path or self.test_set_path
        if not test_path:
            raise ValueError("Test set path must be provided")
        
        test_df = self.load_test_set(test_path)
        
        # Prepare dataset
        logger.info("Preparing Ragas dataset...")
        dataset = self.prepare_ragas_dataset(test_df)
        
        # Run Ragas evaluation
        logger.info("Running Ragas evaluation...")
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevance,
                context_recall,
                context_precision
            ]
        )
        
        # Convert to DataFrame
        result_df = result.to_pandas()
        
        # Calculate overall scores
        scores = {
            "faithfulness": result_df['faithfulness'].mean(),
            "answer_relevance": result_df['answer_relevance'].mean(),
            "context_recall": result_df['context_recall'].mean(),
            "context_precision": result_df['context_precision'].mean()
        }
        
        # Check KPI compliance
        kpi_status = {}
        for metric, threshold in KPI_THRESHOLDS.items():
            kpi_status[metric] = {
                "score": scores[metric],
                "threshold": threshold,
                "passed": scores[metric] >= threshold
            }
        
        # Create comprehensive report
        report_data = []
        for idx, row in result_df.iterrows():
            report_data.append({
                "Question": row['question'],
                "Answer": row['answer'],
                "Ground Truth": row['ground_truth'],
                "Faithfulness": row['faithfulness'],
                "Answer Relevance": row['answer_relevance'],
                "Context Recall": row['context_recall'],
                "Context Precision": row['context_precision']
            })
        
        # Add summary rows
        report_df = pd.DataFrame(report_data)
        
        # Save report
        report_df.to_excel(output_path, index=False)
        logger.info(f"Evaluation report saved to {output_path}")
        
        # Print summary
        self._print_summary(scores, kpi_status)
        
        return {
            "scores": scores,
            "kpi_status": kpi_status,
            "detailed_results": result_df,
            "report_path": output_path
        }
    
    def _print_summary(self, scores: Dict[str, float], kpi_status: Dict[str, Dict]):
        """Print evaluation summary"""
        print("\n" + "=" * 60)
        print("RAGAS EVALUATION SUMMARY")
        print("=" * 60)
        
        for metric, status in kpi_status.items():
            score = status['score']
            threshold = status['threshold']
            passed = status['passed']
            status_icon = "✅" if passed else "❌"
            
            print(f"{status_icon} {metric.upper()}: {score:.4f} (Threshold: {threshold:.2f})")
        
        print("=" * 60)
        
        # Overall KPI compliance
        all_passed = all(status['passed'] for status in kpi_status.values())
        if all_passed:
            print("🎉 ALL KPIs MET! System meets quality standards.")
        else:
            failed_metrics = [m for m, s in kpi_status.items() if not s['passed']]
            print(f"⚠️  KPIs NOT MET for: {', '.join(failed_metrics)}")
        
        print("=" * 60)


def run_ragas_evaluation(
    vector_db_path: str = "vector_db/db_faiss",
    test_set_path: str = "RAG_Evaluation.xlsx",
    output_path: str = "ragas_evaluation_report.xlsx",
    embedding_model: str = "BAAI/bge-large-en-v1.5",
    llm_model: str = "llama3.2:1b"
):
    """
    Convenience function to run Ragas evaluation
    
    Args:
        vector_db_path: Path to vector database
        test_set_path: Path to test set Excel file
        output_path: Path to save evaluation report
        embedding_model: Name of embedding model
        llm_model: Name of LLM model
    """
    evaluator = RagasEvaluator(
        vector_db_path=vector_db_path,
        embedding_model=embedding_model,
        llm_model=llm_model,
        test_set_path=test_set_path
    )
    
    return evaluator.run_evaluation(output_path=output_path)


if __name__ == "__main__":
    # Run evaluation with default settings
    results = run_ragas_evaluation()
    
    # Print results
    print("\nEvaluation completed!")
    print(f"Report saved to: {results['report_path']}")
