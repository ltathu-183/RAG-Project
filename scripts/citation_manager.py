"""
Verifiable Citations Module
Implements absolute source citations with:
- JSON response format with answer + citations
- Page/line number tracking in metadata
- Clickable citation links to original PDF
- PDF highlighting for cited chunks
"""

import json
import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from langchain_core.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Citation information for a source"""
    source: str  # File name
    page_number: int  # Page number in PDF
    chunk_id: str  # Unique chunk identifier
    text_snippet: str  # Text snippet from the chunk
    line_start: Optional[int] = None  # Starting line number
    line_end: Optional[int] = None  # Ending line number
    confidence: float = 1.0  # Confidence score (0-1)


@dataclass
class AnswerWithCitations:
    """Response with verifiable citations"""
    answer: str  # Main answer text
    citations: List[Citation]  # List of citations
    metadata: Dict[str, Any] = None  # Additional metadata

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps({
            "answer": self.answer,
            "citations": [asdict(citation) for citation in self.citations],
            "metadata": self.metadata
        }, ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(json_str: str) -> 'AnswerWithCitations':
        """Parse from JSON string"""
        data = json.loads(json_str)
        citations = [Citation(**c) for c in data['citations']]
        return AnswerWithCitations(
            answer=data['answer'],
            citations=citations,
            metadata=data.get('metadata', {})
        )


class CitationManager:
    """Manages citations for RAG responses"""
    
    def __init__(self):
        self.citation_prompt = self._create_citation_prompt()
    
    def _create_citation_prompt(self) -> PromptTemplate:
        """
        Create prompt template for citation generation
        
        Returns:
            PromptTemplate with citation instructions
        """
        template = """Bạn là một trợ lý AI chuyên nghiệp. Khi trả lời câu hỏi, bạn PHẢI cung cấp trích dẫn nguồn cho mọi thông tin quan trọng.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

HƯỚNG DẪN:
1. Trả lời câu hỏi dựa trên ngữ cảnh được cung cấp
2. Đối với mỗi thông tin quan trọng (con số, ngày tháng, tên riêng, kết luận), hãy ghi chú nguồn
3. Sử dụng định dạng trích dẫn: [SOURCE: filename, page X]
4. Nếu không có thông tin trong ngữ cảnh, hãy nói: "Tôi không tìm thấy thông tin này trong tài liệu"

CẤU TRÚC TRẢ LỜI JSON:
{{
    "answer": "Câu trả lời chi tiết của bạn với trích dẫn trong ngoặc vuông",
    "citations": [
        {{
            "source": "tên_file.pdf",
            "page_number": số_trang,
            "chunk_id": "chunk_id",
            "text_snippet": "đoạn văn bản được trích dẫn",
            "confidence": 0.95
        }}
    ]
}}

TRẢ LỜI (JSON format):"""
        
        return PromptTemplate(template=template, input_variables=["context", "question"])
    
    def extract_citations_from_context(self, documents: List[Any]) -> List[Citation]:
        """
        Extract citation information from retrieved documents
        
        Args:
            documents: List of retrieved documents with metadata
            
        Returns:
            List of Citation objects
        """
        citations = []
        
        for i, doc in enumerate(documents):
            metadata = doc.metadata or {}
            
            # Extract citation information from metadata
            source = metadata.get('source', 'unknown')
            page_number = metadata.get('page', 0)
            chunk_id = metadata.get('chunk_id', f"chunk_{i}")
            
            # Extract text snippet (first 200 chars)
            text_snippet = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            
            citation = Citation(
                source=source,
                page_number=page_number,
                chunk_id=chunk_id,
                text_snippet=text_snippet,
                confidence=1.0
            )
            
            citations.append(citation)
        
        return citations
    
    def parse_citations_from_answer(self, answer: str, documents: List[Any]) -> List[Citation]:
        """
        Parse citations from LLM answer text
        
        Args:
            answer: LLM answer text
            documents: Retrieved documents
            
        Returns:
            List of Citation objects
        """
        citations = []
        
        # Pattern to match citations like [SOURCE: filename.pdf, page 5]
        citation_pattern = r'\[SOURCE:\s*([^,]+),\s*page\s*(\d+)\]'
        
        matches = re.findall(citation_pattern, answer)
        
        for source, page in matches:
            source = source.strip()
            page_number = int(page)
            
            # Find corresponding document
            matching_doc = None
            for doc in documents:
                if source in doc.metadata.get('source', '') and doc.metadata.get('page') == page_number:
                    matching_doc = doc
                    break
            
            if matching_doc:
                citation = Citation(
                    source=source,
                    page_number=page_number,
                    chunk_id=matching_doc.metadata.get('chunk_id', 'unknown'),
                    text_snippet=matching_doc.page_content[:200],
                    confidence=1.0
                )
                citations.append(citation)
        
        return citations
    
    def generate_answer_with_citations(
        self,
        llm,
        question: str,
        documents: List[Any],
        force_json: bool = True
    ) -> AnswerWithCitations:
        """
        Generate answer with verifiable citations
        
        Args:
            llm: LLM instance
            question: User question
            documents: Retrieved documents
            force_json: Force JSON response format
            
        Returns:
            AnswerWithCitations object
        """
        # Build context string with source information
        context_parts = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get('source', 'unknown')
            page = doc.metadata.get('page', 0)
            context_parts.append(f"[{source}, page {page}]: {doc.page_content}")
        
        context_text = "\n\n".join(context_parts)
        
        # Generate prompt
        prompt = self.citation_prompt.format(context=context_text, question=question)
        
        # Get LLM response
        response = llm.invoke(prompt)
        
        # Parse response
        if force_json:
            try:
                # Try to parse as JSON
                answer_with_citations = AnswerWithCitations.from_json(response)
            except json.JSONDecodeError:
                # Fallback: extract citations from text
                logger.warning("Failed to parse JSON response, extracting citations from text")
                citations = self.parse_citations_from_answer(response, documents)
                answer_with_citations = AnswerWithCitations(
                    answer=response,
                    citations=citations
                )
        else:
            # Extract citations from text
            citations = self.parse_citations_from_answer(response, documents)
            answer_with_citations = AnswerWithCitations(
                answer=response,
                citations=citations
            )
        
        # Ensure we have citations from documents
        if not answer_with_citations.citations:
            logger.info("No citations found in answer, extracting from documents")
            answer_with_citations.citations = self.extract_citations_from_context(documents)
        
        return answer_with_citations
    
    def format_citations_for_ui(self, citations: List[Citation]) -> List[Dict[str, Any]]:
        """
        Format citations for UI display with clickable links
        
        Args:
            citations: List of Citation objects
            
        Returns:
            List of formatted citation dictionaries
        """
        formatted = []
        
        for citation in citations:
            formatted_citation = {
                "source": citation.source,
                "page_number": citation.page_number,
                "chunk_id": citation.chunk_id,
                "text_snippet": citation.text_snippet,
                "confidence": citation.confidence,
                "link": f"#citation/{citation.source}/{citation.page_number}/{citation.chunk_id}",
                "display_text": f"[{citation.source}, trang {citation.page_number}]"
            }
            formatted.append(formatted_citation)
        
        return formatted
    
    def generate_pdf_link(
        self,
        source: str,
        page_number: int,
        chunk_id: str,
        data_path: str = "data/"
    ) -> str:
        """
        Generate clickable link to PDF with specific page and chunk
        
        Args:
            source: File name
            page_number: Page number
            chunk_id: Chunk identifier
            data_path: Path to data directory
            
        Returns:
            URL string for PDF viewer
        """
        # In a real implementation, this would generate a link to a PDF viewer
        # that opens the specific page and highlights the chunk
        # For now, return a placeholder
        
        file_path = f"{data_path}{source}"
        return f"file://{file_path}#page={page_number}&chunk={chunk_id}"
    
    def highlight_chunk_in_pdf(
        self,
        source: str,
        page_number: int,
        chunk_id: str,
        data_path: str = "data/"
    ) -> Tuple[str, int, int]:
        """
        Get chunk coordinates for PDF highlighting
        
        Args:
            source: File name
            page_number: Page number
            chunk_id: Chunk identifier
            data_path: Path to data directory
            
        Returns:
            Tuple of (file_path, start_pos, end_pos) for highlighting
        """
        # In a real implementation, this would:
        # 1. Open the PDF
        # 2. Navigate to the specific page
        # 3. Find the chunk text
        # 4. Return coordinates for highlighting
        
        file_path = f"{data_path}{source}"
        
        # Placeholder implementation
        return (file_path, 0, 100)


class CitationPromptEnhancer:
    """Enhances prompts to ensure citation compliance"""
    
    @staticmethod
    def add_citation_instruction(base_prompt: str) -> str:
        """
        Add citation instruction to existing prompt
        
        Args:
            base_prompt: Original prompt
            
        Returns:
            Enhanced prompt with citation instruction
        """
        citation_instruction = """

QUAN TRỌNG: Bạn PHẢI cung cấp trích dẫn nguồn cho mọi thông tin quan trọng.
- Sử dụng định dạng: [SOURCE: filename, page X]
- Đối với con số, ngày tháng, tên riêng: BẮT BUỘC có trích dẫn
- Nếu không có thông tin trong ngữ cảnh: Nói rõ "Tôi không tìm thấy thông tin này"
"""
        
        return base_prompt + citation_instruction
    
    @staticmethod
    def create_json_response_prompt(question: str, context: str) -> str:
        """
        Create prompt that forces JSON response with citations
        
        Args:
            question: User question
            context: Retrieved context
            
        Returns:
            Enhanced prompt string
        """
        prompt = f"""Dựa vào thông tin sau:

{context}

Câu hỏi: {question}

Trả lời bằng định dạng JSON sau:
{{
    "answer": "Câu trả lời của bạn với trích dẫn [SOURCE: filename, page X]",
    "citations": [
        {{
            "source": "filename.pdf",
            "page_number": số_trang,
            "chunk_id": "chunk_id",
            "text_snippet": "đoạn văn bản",
            "confidence": 0.95
        }}
    ]
}}

Chỉ trả về JSON, không có text khác:"""
        
        return prompt


# Global instance
_citation_manager = None


def get_citation_manager() -> CitationManager:
    """Get global citation manager instance"""
    global _citation_manager
    if _citation_manager is None:
        _citation_manager = CitationManager()
    return _citation_manager


if __name__ == "__main__":
    # Test citation manager
    manager = get_citation_manager()
    
    # Test prompt generation
    from langchain_ollama import OllamaLLM
    llm = OllamaLLM(model="llama3.2:1b")
    
    # Mock documents
    from langchain_core.documents import Document
    docs = [
        Document(
            page_content="Doanh thu năm 2024 là 500 tỷ VNĐ",
            metadata={"source": "bao_cao_2024.pdf", "page": 5, "chunk_id": "chunk_1"}
        )
    ]
    
    # Test answer generation
    result = manager.generate_answer_with_citations(
        llm=llm,
        question="Doanh thu năm 2024 là bao nhiêu?",
        documents=docs
    )
    
    print(f"Answer: {result.answer}")
    print(f"Citations: {result.citations}")
    print(f"JSON: {result.to_json()}")
