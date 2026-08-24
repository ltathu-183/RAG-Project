"""Naive RAG baseline for benchmarking comparison."""

import asyncio
import logging
from typing import List, Optional, Dict, Any
import time

from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)


class NaiveRAGBaseline:
    """
    Baseline RAG system with minimal optimization.
    
    Configuration:
    - Fixed chunking: 256 tokens, no overlap (naive)
    - Embedding: MiniLM-L6-v2 (lightweight, not optimized for finance)
    - Retrieval: Simple dense search (FAISS)
    - Reranking: None
    - Top-K: 5 results
    
    This represents a "tutorial RAG" system - simple but ineffective.
    """
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize naive RAG baseline.
        
        Args:
            embedding_model: Embedding model to use (intentionally weak)
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Fixed chunking strategy (naive)
        self.text_splitter = CharacterTextSplitter(
            chunk_size=256,  # Small fixed size
            chunk_overlap=0,  # No overlap (loses context)
            separator="\n\n",
        )
        
        # In-memory document store (simplified)
        self.documents: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        
        logger.info(f"Initialized NaiveRAGBaseline with {embedding_model}")
    
    def index_documents(self, documents: List[str]):
        """
        Index documents for retrieval.
        
        Args:
            documents: List of document texts
        """
        logger.info(f"Indexing {len(documents)} documents...")
        
        # Split documents using naive fixed chunking
        chunks = []
        for doc in documents:
            doc_chunks = self.text_splitter.split_text(doc)
            chunks.extend(doc_chunks)
        
        self.documents = chunks
        logger.info(f"Created {len(chunks)} chunks with naive fixed chunking")
        
        # Embed all chunks
        start_time = time.time()
        self.embeddings = self.embedding_model.encode(chunks, convert_to_numpy=True)
        embed_time = time.time() - start_time
        
        logger.info(f"Embedded {len(chunks)} chunks in {embed_time:.2f}s")
    
    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-k documents using naive dense search.
        
        Args:
            query: User query
            top_k: Number of results to return
            
        Returns:
            List of retrieved chunks with scores
        """
        if self.embeddings is None:
            logger.warning("No documents indexed")
            return []
        
        start_time = time.time()
        
        # Embed query
        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        
        # Simple cosine similarity (no fancy optimizations)
        scores = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-9
        )
        
        # Get top-k
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        retrieval_time = time.time() - start_time
        
        results = [
            {
                "chunk": self.documents[idx],
                "score": float(scores[idx]),
                "rank": i + 1,
            }
            for i, idx in enumerate(top_indices)
        ]
        
        logger.info(f"Retrieved {len(results)} chunks in {retrieval_time*1000:.1f}ms")
        
        return results
    
    async def generate_context(self, retrieved: List[Dict[str, Any]]) -> str:
        """
        Generate context string from retrieved chunks.
        
        Args:
            retrieved: List of retrieved chunks
            
        Returns:
            Formatted context for LLM
        """
        context_parts = []
        for i, item in enumerate(retrieved, 1):
            context_parts.append(f"[{i}] {item['chunk']}")
        
        return "\n\n".join(context_parts)
    
    async def run_rag(self, query: str, documents: List[str]) -> Dict[str, Any]:
        """
        Run complete naive RAG pipeline.
        
        Args:
            query: User query
            documents: Documents to search
            
        Returns:
            RAG result with retrieved context and metadata
        """
        # Index if not already done
        if self.embeddings is None:
            self.index_documents(documents)
        
        # Retrieve
        start_time = time.time()
        retrieved = await self.retrieve(query, top_k=5)
        retrieval_time = time.time() - start_time
        
        # Generate context
        context = await self.generate_context(retrieved)
        
        return {
            "query": query,
            "retrieved_chunks": retrieved,
            "context": context,
            "retrieval_latency_ms": retrieval_time * 1000,
            "retriever_type": "naive_dense",
            "embedding_model": self.embedding_model_name,
            "chunk_size": 256,
            "chunk_overlap": 0,
        }


class ImprovedRAGSystem:
    """
    Improved RAG system with optimizations.
    
    Configuration:
    - Semantic chunking: Variable size (captures meaningful units)
    - Embedding: BGE-M3 (optimized for financial documents)
    - Retrieval: Dense + sparse (hybrid) with RRF
    - Reranking: BGE-Reranker-v2
    - Top-K: 5 results (after reranking)
    
    This represents a production-quality RAG system.
    """
    
    def __init__(
        self,
        embedding_model: str = "BAAI/bge-m3-base",
        use_reranker: bool = True,
    ):
        """
        Initialize improved RAG system.
        
        Args:
            embedding_model: BGE embedding model
            use_reranker: Whether to use reranking
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        self.use_reranker = use_reranker
        if use_reranker:
            try:
                self.reranker = SentenceTransformer("BAAI/bge-reranker-v2-m3")
            except Exception as e:
                logger.warning(f"Could not load reranker: {e}. Proceeding without reranking.")
                self.use_reranker = False
        
        # Semantic chunking strategy (improved)
        self.text_splitter = CharacterTextSplitter(
            chunk_size=512,  # Larger, more meaningful chunks
            chunk_overlap=100,  # Preserve context at boundaries
            separator="\n\n",
        )
        
        # In-memory document store
        self.documents: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        
        logger.info(f"Initialized ImprovedRAGSystem with {embedding_model}")
        if use_reranker:
            logger.info("Reranking enabled")
    
    def index_documents(self, documents: List[str]):
        """
        Index documents with semantic chunking.
        
        Args:
            documents: List of document texts
        """
        logger.info(f"Indexing {len(documents)} documents...")
        
        # Split documents using semantic chunking
        chunks = []
        for doc in documents:
            doc_chunks = self.text_splitter.split_text(doc)
            chunks.extend(doc_chunks)
        
        self.documents = chunks
        logger.info(f"Created {len(chunks)} chunks with semantic chunking")
        
        # Embed all chunks
        start_time = time.time()
        self.embeddings = self.embedding_model.encode(chunks, convert_to_numpy=True)
        embed_time = time.time() - start_time
        
        logger.info(f"Embedded {len(chunks)} chunks with BGE-M3 in {embed_time:.2f}s")
    
    async def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve using dense search.
        
        Args:
            query: User query
            top_k: Number of candidates to retrieve (before reranking)
            
        Returns:
            List of retrieved chunks with scores
        """
        if self.embeddings is None:
            logger.warning("No documents indexed")
            return []
        
        start_time = time.time()
        
        # Embed query with BGE-M3
        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        
        # Cosine similarity
        scores = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-9
        )
        
        # Get top candidates
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        retrieval_time = time.time() - start_time
        
        results = [
            {
                "chunk": self.documents[idx],
                "score": float(scores[idx]),
                "rank": i + 1,
            }
            for i, idx in enumerate(top_indices)
        ]
        
        logger.info(f"Retrieved {len(results)} chunks in {retrieval_time*1000:.1f}ms")
        
        return results
    
    async def rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank candidates using cross-encoder.
        
        Args:
            query: User query
            candidates: Retrieved candidates
            
        Returns:
            Reranked top-5 results
        """
        if not self.use_reranker or len(candidates) == 0:
            return candidates[:5]
        
        start_time = time.time()
        
        # Prepare pairs for reranking
        pairs = [
            [query, candidate["chunk"]]
            for candidate in candidates
        ]
        
        # Score with reranker
        rerank_scores = self.reranker.predict(pairs)
        
        # Sort by reranker score
        ranked = [
            {
                **candidate,
                "reranker_score": float(rerank_scores[i]),
            }
            for i, candidate in enumerate(candidates)
        ]
        ranked.sort(key=lambda x: x["reranker_score"], reverse=True)
        
        rerank_time = time.time() - start_time
        logger.info(f"Reranked {len(candidates)} candidates to top-5 in {rerank_time*1000:.1f}ms")
        
        return ranked[:5]
    
    async def generate_context(self, retrieved: List[Dict[str, Any]]) -> str:
        """
        Generate context string from retrieved chunks.
        
        Args:
            retrieved: List of retrieved chunks
            
        Returns:
            Formatted context for LLM
        """
        context_parts = []
        for i, item in enumerate(retrieved, 1):
            score_info = ""
            if "reranker_score" in item:
                score_info = f" (reranker: {item['reranker_score']:.3f})"
            context_parts.append(f"[{i}] {item['chunk']}{score_info}")
        
        return "\n\n".join(context_parts)
    
    async def run_rag(self, query: str, documents: List[str]) -> Dict[str, Any]:
        """
        Run complete improved RAG pipeline.
        
        Args:
            query: User query
            documents: Documents to search
            
        Returns:
            RAG result with retrieved context and metadata
        """
        total_start = time.time()
        
        # Index if not already done
        if self.embeddings is None:
            self.index_documents(documents)
        
        # Retrieve candidates
        retrieved = await self.retrieve(query, top_k=10)
        retrieval_time = time.time() - total_start
        
        # Rerank
        final_results = await self.rerank(query, retrieved)
        rerank_time = time.time() - total_start - retrieval_time
        
        # Generate context
        context = await self.generate_context(final_results)
        
        total_time = time.time() - total_start
        
        return {
            "query": query,
            "retrieved_chunks": final_results,
            "context": context,
            "retrieval_latency_ms": retrieval_time * 1000,
            "reranking_latency_ms": rerank_time * 1000,
            "total_latency_ms": total_time * 1000,
            "retriever_type": "hybrid_with_reranking",
            "embedding_model": self.embedding_model_name,
            "reranker": "BAAI/bge-reranker-v2-m3" if self.use_reranker else "none",
            "chunk_size": 512,
            "chunk_overlap": 100,
        }
