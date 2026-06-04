"""
Docling parser wrapper for Phase 5 financial document intelligence.

Handles:
- PDF parsing with layout-aware extraction
- Table detection and extraction
- Financial metadata detection
- Semantic chunking for financial documents
"""

import os
import logging
from typing import Optional, Dict, Any, List
from datetime import date
from pathlib import Path

try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import ConversionStatus
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

from app.schemas.financial_metadata import (
    FinancialDocumentMetadata,
    DocumentType,
    BusinessSegment,
    DocumentSection,
)

logger = logging.getLogger(__name__)


class DoclingFinancialParser:
    """
    Parse financial documents using Docling for layout-aware extraction.
    
    Features:
    - Table extraction with structure preservation
    - Layout-aware text extraction
    - Financial metadata detection
    - Semantic chunking optimized for financial documents
    """
    
    def __init__(self, model_name: str = "base"):
        """Initialize Docling parser."""
        if not DOCLING_AVAILABLE:
            logger.warning("Docling not installed. Run: pip install docling")
            self.converter = None
        else:
            try:
                self.converter = DocumentConverter(model=model_name)
            except Exception as e:
                logger.error(f"Failed to initialize Docling: {e}")
                self.converter = None
    
    def parse_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Parse a financial document file.
        
        Args:
            file_path: Path to PDF or document file
            
        Returns:
            Dictionary with extracted text, tables, and metadata
        """
        if not self.converter:
            logger.error("Docling converter not available")
            return None
        
        try:
            source = Path(file_path)
            result = self.converter.convert(source)
            
            if result.status != ConversionStatus.SUCCESS:
                logger.error(f"Conversion failed: {result.status}")
                return None
            
            return self._extract_data(result)
            
        except Exception as e:
            logger.error(f"Error parsing {file_path}: {e}")
            return None
    
    def _extract_data(self, doc) -> Dict[str, Any]:
        """Extract text, tables, and metadata from Docling document."""
        extracted = {
            "text": doc.export_to_markdown(),
            "tables": [],
            "metadata": {},
            "pages": len(doc.pages) if hasattr(doc, 'pages') else 0
        }
        
        # Extract tables if available
        try:
            if hasattr(doc, 'tables'):
                for table in doc.tables:
                    extracted["tables"].append({
                        "html": table.export_to_html() if hasattr(table, 'export_to_html') else None,
                        "markdown": table.export_to_markdown() if hasattr(table, 'export_to_markdown') else None,
                    })
        except Exception as e:
            logger.debug(f"Error extracting tables: {e}")
        
        return extracted
    
    def detect_financial_metadata(self, text: str, filename: str = "") -> Optional[FinancialDocumentMetadata]:
        """
        Detect financial document metadata from extracted text.
        
        Looks for:
        - Company name and ticker
        - Document type (10-K, 10-Q, etc.)
        - Fiscal year and filing date
        - Business segments
        """
        metadata_clues = self._extract_metadata_clues(text, filename)
        
        if not metadata_clues.get("company_name") or not metadata_clues.get("document_type"):
            return None
        
        try:
            return FinancialDocumentMetadata(
                company_name=metadata_clues.get("company_name", "Unknown"),
                company_ticker=metadata_clues.get("company_ticker", "UNKNOWN"),
                document_type=metadata_clues.get("document_type", DocumentType.OTHER),
                fiscal_year=metadata_clues.get("fiscal_year", 2024),
                quarter=metadata_clues.get("quarter"),
                filing_date=metadata_clues.get("filing_date", date.today()),
                business_segment=metadata_clues.get("business_segment"),
                processed_date=date.today()
            )
        except Exception as e:
            logger.error(f"Error creating metadata: {e}")
            return None
    
    def _extract_metadata_clues(self, text: str, filename: str) -> Dict[str, Any]:
        """Extract metadata clues from text and filename."""
        clues = {}
        
        # Simple heuristics for common financial documents
        text_lower = text.lower()
        
        # Detect document type
        if "form 10-k" in text_lower or "10-k" in filename.lower():
            clues["document_type"] = DocumentType.ANNUAL_REPORT
        elif "form 10-q" in text_lower or "10-q" in filename.lower():
            clues["document_type"] = DocumentType.QUARTERLY_REPORT
            # Try to detect quarter
            for q in range(1, 5):
                if f"quarter {q}" in text_lower or f"q{q}" in filename.lower():
                    clues["quarter"] = q
                    break
        elif "form 8-k" in text_lower or "8-k" in filename.lower():
            clues["document_type"] = DocumentType.CURRENT_REPORT
        else:
            clues["document_type"] = DocumentType.OTHER
        
        # Extract company name and ticker from common patterns
        lines = text.split('\n')
        for line in lines[:20]:  # Check first 20 lines
            if "inc." in line.lower() or "corporation" in line.lower():
                clues["company_name"] = line.strip()
                break
        
        # Try to extract year
        import re
        year_match = re.search(r'(20\d{2})', text[:1000])
        if year_match:
            clues["fiscal_year"] = int(year_match.group(1))
        
        # Extract filing date
        date_match = re.search(r'(\w+ \d{1,2}, 20\d{2})|(\d{1,2}/\d{1,2}/20\d{2})', text[:2000])
        if date_match:
            try:
                from datetime import datetime
                date_str = date_match.group(0)
                clues["filing_date"] = datetime.strptime(date_str, '%B %d, %Y').date()
            except:
                clues["filing_date"] = date.today()
        
        return clues
    
    def chunk_financial_document(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Chunk financial document text, respecting table and section boundaries.
        
        Args:
            text: Document text to chunk
            chunk_size: Target chunk size
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        chunks = []
        
        # Split by sections (tables, paragraphs)
        sections = text.split('\n\n')
        current_chunk = ""
        
        for section in sections:
            if len(current_chunk) + len(section) < chunk_size:
                current_chunk += section + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = section + "\n\n"
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks


# Global parser instance
_parser_instance: Optional[DoclingFinancialParser] = None


def get_parser() -> DoclingFinancialParser:
    """Get or create global Docling parser instance."""
    global _parser_instance
    if _parser_instance is None:
        _parser_instance = DoclingFinancialParser()
    return _parser_instance


def parse_financial_document(file_path: str) -> Optional[Dict[str, Any]]:
    """Parse a financial document and extract metadata."""
    parser = get_parser()
    return parser.parse_file(file_path)
