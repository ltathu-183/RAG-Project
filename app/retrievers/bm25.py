import logging
import re
from typing import List
from rank_bm25 import BM25Okapi
from app.core.interfaces import BaseRetriever, DocumentChunk

logger = logging.getLogger(__name__)

class BM25Retriever(BaseRetriever):
    def __init__(self):
        self.bm25: BM25Okapi = None
        self.chunks: List[DocumentChunk] = []

    def _tokenize(self, text: str) -> List[str]:
        # Production lowercase alphanumeric string tokenizer
        return re.sub(r'[^\w\s]', '', text.lower()).split()

    def build_index(self, raw_documents: List[str], chunk_size: int = 500) -> None:
        logger.info("Building BM25 classical lexical matching inverted index...")
        self.chunks = []
        
        for doc_idx, doc in enumerate(raw_documents):
            words = doc.split()
            for i in range(0, len(words), chunk_size):
                chunk_text = " ".join(words[i:i + chunk_size])
                self.chunks.append(DocumentChunk(
                    id=f"bm25_{doc_idx}_{i}",
                    text=chunk_text,
                    metadata={"source_index": doc_idx}
                ))
                
        if not self.chunks:
            return
            
        tokenized_corpus = [self._tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 baseline initialized with {len(self.chunks)} lexical blocks.")

    async def retrieve(self, query: str, k: int = 3) -> List[DocumentChunk]:
        if not self.bm25 or not self.chunks:
            return []

        tokenized_query = self._tokenize(query)
        # Fix: get_top_n expects a corpus of strings, not DocumentChunk objects.
        # Use get_scores() to get float scores and map back to chunks manually.
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top_indices if scores[i] > 0]