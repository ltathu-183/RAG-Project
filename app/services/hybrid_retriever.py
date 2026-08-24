"""Hybrid retrieval system with dense (Qdrant) + sparse (BM25) + RRF fusion."""

import asyncio
import logging
from typing import List, Dict, Any, Optional
import time
import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense retrieval using Qdrant vector database."""
    
    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "financial_documents",
        embedding_model: str = "BAAI/bge-m3-base",
    ):
        """
        Initialize Qdrant-based dense retriever.
        
        Args:
            qdrant_url: Qdrant server URL
            collection_name: Qdrant collection name
            embedding_model: Embedding model to use
        """
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.client = QdrantClient(url=qdrant_url)
        
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        logger.info(f"Initialized DenseRetriever with {embedding_model}")
        logger.info(f"Qdrant URL: {qdrant_url}")
        logger.info(f"Collection: {collection_name}")
    
    def create_collection(self, force_recreate: bool = False):
        """Create Qdrant collection for embeddings."""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_exists = any(c.name == self.collection_name for c in collections.collections)
            
            if collection_exists:
                if force_recreate:
                    logger.info(f"Deleting existing collection: {self.collection_name}")
                    self.client.delete_collection(self.collection_name)
                else:
                    logger.info(f"Collection {self.collection_name} already exists")
                    return
            
            # Create collection with vector parameters
            logger.info(f"Creating collection {self.collection_name}...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE,  # Cosine similarity for embeddings
                ),
            )
            logger.info(f"✓ Collection created successfully")
            
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise
    
    async def index_documents(self, documents: List[str], metadata: Optional[List[Dict[str, Any]]] = None):
        """
        Index documents in Qdrant.
        
        Args:
            documents: List of document texts
            metadata: Optional metadata for each document
        """
        logger.info(f"Indexing {len(documents)} documents into Qdrant...")
        
        # Generate embeddings
        start_time = time.time()
        embeddings = self.embedding_model.encode(documents, convert_to_numpy=True)
        embed_time = time.time() - start_time
        logger.info(f"Generated embeddings in {embed_time:.2f}s")
        
        # Create points for Qdrant
        points = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point_data = {
                "document": doc,
                "document_id": f"doc_{i}",
            }
            
            # Add metadata if provided
            if metadata and i < len(metadata):
                point_data.update(metadata[i])
            
            point = PointStruct(
                id=i,
                vector=embedding.tolist(),
                payload=point_data,
            )
            points.append(point)
        
        # Upload to Qdrant in batches
        batch_size = 100
        start_time = time.time()
        for i in range(0, len(points), batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            logger.info(f"  Indexed {min(i+batch_size, len(points))}/{len(points)} documents")
        
        upload_time = time.time() - start_time
        logger.info(f"✓ Uploaded {len(documents)} documents to Qdrant in {upload_time:.2f}s")
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents using dense search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            metadata_filter: Optional metadata filter
            
        Returns:
            List of retrieved documents with scores
        """
        start_time = time.time()
        
        # Embed query
        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        
        # Search Qdrant
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
            score_threshold=None,  # Return all, will filter by score if needed
        )
        
        retrieval_time = time.time() - start_time
        
        results = [
            {
                "document": point.payload.get("document", ""),
                "score": float(point.score),
                "metadata": {k: v for k, v in point.payload.items() if k != "document"},
                "rank": i + 1,
            }
            for i, point in enumerate(search_result)
        ]
        
        logger.info(f"Dense retrieval: {len(results)} results in {retrieval_time*1000:.1f}ms")
        
        return results


class SparseRetriever:
    """Sparse retrieval using BM25."""
    
    def __init__(self):
        """Initialize BM25 sparse retriever."""
        self.documents: List[str] = []
        self.bm25: Optional[BM25Okapi] = None
        logger.info("Initialized SparseRetriever with BM25")
    
    def index_documents(self, documents: List[str]):
        """
        Index documents using BM25.
        
        Args:
            documents: List of document texts
        """
        logger.info(f"Indexing {len(documents)} documents with BM25...")
        
        self.documents = documents
        
        # Tokenize documents for BM25
        start_time = time.time()
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        index_time = time.time() - start_time
        
        logger.info(f"✓ Indexed {len(documents)} documents with BM25 in {index_time:.3f}s")
    
    async def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve documents using BM25 sparse search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of retrieved documents with BM25 scores
        """
        if self.bm25 is None:
            logger.warning("No documents indexed for BM25")
            return []
        
        start_time = time.time()
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        retrieval_time = time.time() - start_time
        
        results = [
            {
                "document": self.documents[idx],
                "score": float(scores[idx]),
                "rank": i + 1,
            }
            for i, idx in enumerate(top_indices)
            if scores[idx] > 0  # Filter out zero scores
        ]
        
        logger.info(f"Sparse retrieval: {len(results)} results in {retrieval_time*1000:.1f}ms")
        
        return results


class ReciprocalRankFusion:
    """Fuse dense and sparse retrieval results using RRF."""
    
    K_PARAMETER = 60  # Standard RRF parameter
    
    @staticmethod
    def fuse_results(
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Fuse dense and sparse results using RRF.
        
        Formula: score(d) = 1/(K + rank)
        For document in both lists: score = 1/(K+rank_dense) + 1/(K+rank_sparse)
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            top_k: Number of results to return after fusion
            
        Returns:
            Fused results ranked by RRF score
        """
        # Build document-to-rank maps
        dense_map = {result["document"]: i + 1 for i, result in enumerate(dense_results)}
        sparse_map = {result["document"]: i + 1 for i, result in enumerate(sparse_results)}
        
        # Calculate RRF scores
        all_documents = set(dense_map.keys()) | set(sparse_map.keys())
        fused_scores = {}
        
        for doc in all_documents:
            score = 0.0
            
            # Dense contribution
            if doc in dense_map:
                score += 1.0 / (ReciprocalRankFusion.K_PARAMETER + dense_map[doc])
            
            # Sparse contribution
            if doc in sparse_map:
                score += 1.0 / (ReciprocalRankFusion.K_PARAMETER + sparse_map[doc])
            
            fused_scores[doc] = score
        
        # Sort by RRF score
        sorted_docs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create result list
        results = []
        for i, (doc, rrf_score) in enumerate(sorted_docs[:top_k]):
            result = {
                "document": doc,
                "rrf_score": float(rrf_score),
                "rank": i + 1,
                "dense_rank": dense_map.get(doc, "N/A"),
                "sparse_rank": sparse_map.get(doc, "N/A"),
            }
            results.append(result)
        
        return results


class HybridRetriever:
    """Hybrid retrieval combining dense and sparse with RRF fusion."""
    
    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "financial_documents",
        embedding_model: str = "BAAI/bge-m3-base",
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            qdrant_url: Qdrant server URL
            collection_name: Qdrant collection name
            embedding_model: Embedding model for dense retrieval
        """
        self.dense_retriever = DenseRetriever(
            qdrant_url=qdrant_url,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )
        self.sparse_retriever = SparseRetriever()
        self.rrf = ReciprocalRankFusion()
        
        logger.info("Initialized HybridRetriever (Dense + Sparse + RRF)")
    
    def create_collection(self, force_recreate: bool = False):
        """Create Qdrant collection."""
        self.dense_retriever.create_collection(force_recreate=force_recreate)
    
    async def index_documents(
        self,
        documents: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ):
        """Index documents for both dense and sparse retrieval."""
        await self.dense_retriever.index_documents(documents, metadata)
        self.sparse_retriever.index_documents(documents)
    
    async def retrieve(
        self,
        query: str,
        top_k_dense: int = 10,
        top_k_sparse: int = 10,
        top_k_final: int = 5,
    ) -> Dict[str, Any]:
        """
        Retrieve documents using hybrid approach.
        
        Args:
            query: Search query
            top_k_dense: Top results from dense retrieval
            top_k_sparse: Top results from sparse retrieval
            top_k_final: Final results after RRF fusion
            
        Returns:
            Hybrid retrieval result with all stages
        """
        start_time = time.time()
        
        # Stage 1: Dense retrieval
        dense_results = await self.dense_retriever.retrieve(query, top_k=top_k_dense)
        dense_time = time.time() - start_time
        
        # Stage 2: Sparse retrieval
        sparse_start = time.time()
        sparse_results = await self.sparse_retriever.retrieve(query, top_k=top_k_sparse)
        sparse_time = time.time() - sparse_start
        
        # Stage 3: RRF fusion
        rrf_start = time.time()
        final_results = self.rrf.fuse_results(dense_results, sparse_results, top_k=top_k_final)
        rrf_time = time.time() - rrf_start
        
        total_time = time.time() - start_time
        
        return {
            "query": query,
            "dense_results": dense_results,
            "sparse_results": sparse_results,
            "fused_results": final_results,
            "timing": {
                "dense_ms": dense_time * 1000,
                "sparse_ms": sparse_time * 1000,
                "rrf_ms": rrf_time * 1000,
                "total_ms": total_time * 1000,
            },
        }


# Convenience function for quick hybrid search
async def hybrid_search(
    query: str,
    documents: List[str],
    qdrant_url: str = "http://localhost:6333",
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Quick hybrid search on a document collection.
    
    Usage:
        results = await hybrid_search(
            query="What was Apple's FY2024 revenue?",
            documents=["Apple reported $391.035B in FY2024...", ...],
            top_k=5
        )
    """
    retriever = HybridRetriever(qdrant_url=qdrant_url)
    retriever.create_collection(force_recreate=True)
    await retriever.index_documents(documents)
    return await retriever.retrieve(query, top_k_final=top_k)
