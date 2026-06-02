from abc import ABC, abstractmethod
from pydantic import BaseModel, Field
from typing import List, Dict, Any

class DocumentChunk(BaseModel):
    id: str = Field(..., description="Unique chunk hash or identifier")
    text: str = Field(..., description="Raw text slice content")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Source provenance data")

class BaseRetriever(ABC):
    """Unified interface required for all baseline and production retrieval engines."""
    
    @abstractmethod
    async def retrieve(self, query: str, k: int = 3) -> List[DocumentChunk]:
        """Synchronous or asynchronous chunk retrieval based on string queries."""
        pass