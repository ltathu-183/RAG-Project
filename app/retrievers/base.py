from abc import ABC, abstractmethod
from typing import List, Dict, Any
from pydantic import BaseModel, Field

class DocumentChunk(BaseModel):
    """Cấu trúc dữ liệu chuẩn hóa bắt buộc cho mọi thuật toán tìm kiếm."""
    id: str = Field(..., description="ID duy nhất của chunk dữ liệu")
    text: str = Field(..., description="Nội dung văn bản thô của chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Thông tin bổ sung (tên file, số trang, score...)")

class BaseRetriever(ABC):
    """Lớp trừu tượng bắt buộc mọi Retriever chạy ở Runtime phải tuân thủ."""
    
    @abstractmethod
    async def retrieve(self, query: str, k: int = 3) -> List[DocumentChunk]:
        """
        Tìm kiếm bất đồng bộ và trả về top-k chunks liên quan nhất cho câu hỏi.
        
        Args:
            query (str): Câu hỏi từ người dùng.
            k (int): Số lượng chunk tối đa muốn lấy ra.
            
        Returns:
            List[DocumentChunk]: Danh sách các chunk đã được chuẩn hóa cấu trúc.
        """
        pass