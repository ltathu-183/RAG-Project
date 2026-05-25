from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Optional
import numpy as np
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridRetriever:
    """Hybrid search combining semantic (FAISS) and keyword (BM25) retrieval"""
    
    def __init__(self, vector_db: FAISS, documents: List[Any], bm25_weight: float = 0.4, embedding_model: str = "BAAI/bge-large-en-v1.5"):
        """
        Initialize hybrid retriever
        
        Args:
            vector_db: FAISS vector database
            documents: List of documents for BM25 indexing
            bm25_weight: Weight for BM25 scores (0-1), semantic weight = 1-bm25_weight
            embedding_model: Name of the embedding model to use
        """
        self.vector_db = vector_db
        self.bm25_weight = bm25_weight
        self.semantic_weight = 1 - bm25_weight
        self.embedding_model = embedding_model
        
        # Initialize BM25
        self._setup_bm25(documents)
        
    def _setup_bm25(self, documents: List[Any]):
        """Setup BM25 with enhanced tokenization for better keyword matching"""
        logger.info("Setting up BM25 index...")
        
        # Tokenize documents for BM25 with enhanced preprocessing
        tokenized_docs = []
        self.doc_mapping = {}  # Map from BM25 index to original document
        
        for i, doc in enumerate(documents):
            # Enhanced tokenization for better keyword matching
            # Preserve special patterns: dates, codes, numbers, Vietnamese words
            text = doc.page_content.lower()
            
            # Extract and preserve special patterns
            # Dates: DD/MM/YYYY, YYYY-MM-DD, etc.
            dates = re.findall(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}', text)
            # Codes/IDs: alphanumeric patterns
            codes = re.findall(r'\b[A-Za-z0-9]{2,}[-_]?[A-Za-z0-9]{2,}\b', text)
            # Numbers with units
            numbers = re.findall(r'\d+[,.\d]*\s*(%|vnđ|usd|eur|gb|mb|kg|g)?', text)
            
            # Tokenize while preserving special patterns
            tokens = re.findall(r'\w+', text)
            
            # Add special patterns as individual tokens
            tokens.extend(dates)
            tokens.extend(codes)
            tokens.extend([f"{num}{unit}" for num, unit in numbers if unit])
            
            # Remove duplicates while preserving order
            seen = set()
            unique_tokens = []
            for token in tokens:
                if token not in seen:
                    seen.add(token)
                    unique_tokens.append(token)
            
            tokenized_docs.append(unique_tokens)
            self.doc_mapping[i] = doc
            
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents
        
        logger.info(f"BM25 index created with {len(documents)} documents")
    
    def reciprocal_rank_fusion(self, semantic_results: List[Any], bm25_results: List[Any], k: int = 60) -> List[Any]:
        """
        Combine results using Reciprocal Rank Fusion (RRF)
        
        Args:
            semantic_results: Results from semantic search
            bm25_results: Results from BM25 search
            k: RRF parameter (typically 60)
            
        Returns:
            Combined and re-ranked results
        """
        # Create score dictionaries
        semantic_scores = {}
        bm25_scores = {}
        
        # Score semantic results
        for i, doc in enumerate(semantic_results):
            # Use similarity score if available, otherwise rank-based
            if hasattr(doc, 'metadata') and 'score' in doc.metadata:
                semantic_scores[doc.page_content] = doc.metadata['score']
            else:
                # Rank-based scoring: 1/(rank + k)
                semantic_scores[doc.page_content] = 1.0 / (i + k)
        
        # Score BM25 results
        for i, (doc, score) in enumerate(bm25_results):
            bm25_scores[doc.page_content] = score
        
        # Combine scores using RRF
        combined_scores = {}
        doc_map = {}  # Map content back to document
        
        # Add semantic scores
        for content, score in semantic_scores.items():
            combined_scores[content] = self.semantic_weight * score
            # Find corresponding document
            for doc in self.documents:
                if doc.page_content == content:
                    doc_map[content] = doc
                    break
        
        # Add BM25 scores
        for content, score in bm25_scores.items():
            if content in combined_scores:
                combined_scores[content] += self.bm25_weight * score
            else:
                combined_scores[content] = self.bm25_weight * score
                # Find corresponding document
                for doc in self.documents:
                    if doc.page_content == content:
                        doc_map[content] = doc
                        break
        
        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Return documents with combined scores
        final_results = []
        for content, combined_score in sorted_results:
            doc = doc_map.get(content)
            if doc:
                doc.metadata = doc.metadata or {}
                doc.metadata['hybrid_score'] = combined_score
                doc.metadata['semantic_score'] = semantic_scores.get(content, 0)
                doc.metadata['bm25_score'] = bm25_scores.get(content, 0)
                final_results.append(doc)
        
        return final_results
    
    def hybrid_search(self, query: str, k: int = 10) -> List[Any]:
        """
        Perform hybrid search combining semantic and keyword search
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of documents with hybrid scores
        """
        logger.info(f"Performing hybrid search for query: '{query}'")
        
        # Semantic search with query prefix for bge models
        query_with_prefix = f"Represent this sentence for searching relevant passages: {query}"
        semantic_results = self.vector_db.similarity_search(query_with_prefix, k=k*2)  # Get more for better fusion
        
        # Enhanced BM25 search with pattern-aware tokenization
        query_lower = query.lower()
        
        # Extract special patterns from query
        dates = re.findall(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}', query_lower)
        codes = re.findall(r'\b[A-Za-z0-9]{2,}[-_]?[A-Za-z0-9]{2,}\b', query_lower)
        numbers = re.findall(r'\d+[,.\d]*\s*(%|vnđ|usd|eur|gb|mb|kg|g)?', query_lower)
        
        # Tokenize query
        tokenized_query = re.findall(r'\w+', query_lower)
        
        # Add special patterns
        tokenized_query.extend(dates)
        tokenized_query.extend(codes)
        tokenized_query.extend([f"{num}{unit}" for num, unit in numbers if unit])
        
        # Remove duplicates
        tokenized_query = list(dict.fromkeys(tokenized_query))
        
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top BM25 results
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:k*2]
        bm25_results = []
        for idx in top_bm25_indices:
            if idx < len(self.documents):
                doc = self.documents[idx]
                score = bm25_scores[idx]
                bm25_results.append((doc, score))
        
        # Combine using RRF
        hybrid_results = self.reciprocal_rank_fusion(semantic_results, bm25_results)
        
        # Return top k results
        return hybrid_results[:k]
    
    def get_search_stats(self) -> Dict[str, Any]:
        """Get statistics about the hybrid retriever"""
        return {
            "total_documents": len(self.documents),
            "bm25_weight": self.bm25_weight,
            "semantic_weight": self.semantic_weight,
            "vector_db_type": type(self.vector_db).__name__,
            "bm25_type": type(self.bm25).__name__
        }

def create_hybrid_retriever(vector_db: FAISS, documents: List[Any], bm25_weight: float = 0.4, embedding_model: str = "BAAI/bge-large-en-v1.5") -> HybridRetriever:
    """
    Factory function to create hybrid retriever
    
    Args:
        vector_db: FAISS vector database
        documents: List of documents
        bm25_weight: Weight for BM25 (default 0.4)
        embedding_model: Name of embedding model (default bge-large-en-v1.5)
        
    Returns:
        Configured HybridRetriever instance
    """
    return HybridRetriever(vector_db, documents, bm25_weight, embedding_model)
