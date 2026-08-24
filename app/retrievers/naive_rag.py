import logging
import faiss
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from app.core.interfaces import BaseRetriever, DocumentChunk

logger = logging.getLogger(__name__)

class NaiveRAGRetriever(BaseRetriever):
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2", dimension: int = 384):
        self.model = SentenceTransformer(embedding_model_name)
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product (Cosine Similarity normalized)
        self.chunks: List[DocumentChunk] = []

    def build_index(self, raw_documents: List[str]) -> None:
        """Splits text into deterministic fixed-size character/token blocks with no tuning."""
        logger.info("Initializing Naive RAG fixed-size index allocation...")
        chunk_size = 512
        all_text_chunks = []
        
        for doc_idx, doc in enumerate(raw_documents):
            # Strict fixed-length slicing simulating lack of advanced structural parsing
            for i in range(0, len(doc), chunk_size):
                chunk_text = doc[i:i + chunk_size]
                all_text_chunks.append(DocumentChunk(
                    id=f"naive_{doc_idx}_{i}",
                    text=chunk_text,
                    metadata={"source_index": doc_idx}
                ))
        
        if not all_text_chunks:
            return
            
        self.chunks = all_text_chunks
        texts = [c.text for c in self.chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        self.index.add(embeddings.astype(np.float32))
        logger.info(f"Naive RAG Index populated with {self.index.ntotal} items.")

    async def retrieve(self, query: str, k: int = 3) -> List[DocumentChunk]:
        if self.index.ntotal == 0:
            logger.warning("Empty vector index. Returning empty result matrix.")
            return []
            
        query_vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(query_vector.astype(np.float32), k)
        
        retrieved_chunks = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.chunks):
                retrieved_chunks.append(self.chunks[idx])
        return retrieved_chunks