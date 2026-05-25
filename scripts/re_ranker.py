from sentence_transformers import CrossEncoder
import logging
from typing import List, Any
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Use bge-rerank-large for better relevance ranking
# Alternative: 'BAAI/bge-reranker-v2-m3' for multilingual support
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")

# Lazy load the model to save memory
re_ranker_model = None

def get_reranker_model():
    """Lazy load the reranker model"""
    global re_ranker_model
    if re_ranker_model is None:
        logger.info(f"Loading reranker model: {RERANK_MODEL_NAME}")
        re_ranker_model = CrossEncoder(RERANK_MODEL_NAME)
    return re_ranker_model

def re_rank_results(query, documents, top_n=3, model_name=None):
    """
    Re-rank documents using Cross-Encoder for better relevance
    
    Args:
        query: Search query
        documents: List of documents to re-rank
        top_n: Number of top documents to return
        model_name: Optional custom model name
        
    Returns:
        Re-ranked list of documents
    """
    if not documents:
        return []
    
    # Get or create reranker model
    if model_name:
        model = CrossEncoder(model_name)
    else:
        model = get_reranker_model()
    
    # Create query-document pairs
    # For bge models, use the instruction format
    if "bge" in RERANK_MODEL_NAME.lower():
        pairs = [[query, doc.page_content] for doc in documents]
    else:
        pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict relevance scores
    scores = model.predict(pairs)
    
    # Assign scores and sort
    for i, doc in enumerate(documents):
        doc.metadata = doc.metadata or {}
        doc.metadata['re_rank_score'] = float(scores[i])
        doc.metadata['rerank_model'] = RERANK_MODEL_NAME
    
    # Sort by score (descending)
    sorted_docs = sorted(documents, key=lambda x: x.metadata['re_rank_score'], reverse=True)
    
    logger.info(f"Re-ranked {len(documents)} documents to {top_n} using {RERANK_MODEL_NAME}")
    return sorted_docs[:top_n]