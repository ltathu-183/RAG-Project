"""
Financial document metadata schema for Phase 5.

Supports domain-specific metadata extraction for financial documents
including annual reports (10-K), quarterly reports (10-Q), and other SEC filings.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import date
from enum import Enum


class DocumentType(str, Enum):
    """Financial document types supported."""
    ANNUAL_REPORT = "10-K"
    QUARTERLY_REPORT = "10-Q"
    CURRENT_REPORT = "8-K"
    REGISTRATION_STATEMENT = "S-1"
    PROSPECTUS = "S-3"
    INVESTOR_PRESENTATION = "investor_presentation"
    PROXY_STATEMENT = "DEF-14A"
    OTHER = "other"


class BusinessSegment(str, Enum):
    """Common business segments in financial documents."""
    PRODUCTS = "products"
    SERVICES = "services"
    SOFTWARE = "software"
    HARDWARE = "hardware"
    CLOUD = "cloud"
    CONSULTING = "consulting"
    MANUFACTURING = "manufacturing"
    RETAIL = "retail"
    FINANCIAL_SERVICES = "financial_services"
    HEALTHCARE = "healthcare"
    ENERGY = "energy"
    TELECOMMUNICATIONS = "telecommunications"
    OTHER = "other"


class DocumentSection(str, Enum):
    """Common sections in financial documents."""
    MD_AND_A = "MD&A"
    FINANCIAL_STATEMENTS = "financial_statements"
    NOTES_TO_FINANCIAL_STATEMENTS = "notes_to_statements"
    AUDIT_REPORT = "audit_report"
    RISK_FACTORS = "risk_factors"
    BUSINESS_OVERVIEW = "business_overview"
    EXECUTIVE_COMPENSATION = "executive_compensation"
    SELECTED_FINANCIAL_DATA = "selected_financial_data"
    LIQUIDITY_AND_CAPITAL_RESOURCES = "liquidity_and_capital"
    RESULTS_OF_OPERATIONS = "results_of_operations"
    OTHER = "other"


class FinancialDocumentMetadata(BaseModel):
    """Comprehensive metadata for financial documents."""
    
    # Company Information
    company_name: str = Field(..., description="Full legal company name")
    company_ticker: str = Field(..., description="Stock ticker symbol (e.g., AAPL)")
    company_cik: Optional[str] = Field(None, description="SEC Central Index Key")
    
    # Document Classification
    document_type: DocumentType = Field(..., description="Type of financial document")
    fiscal_year: int = Field(..., description="Fiscal year for the document")
    quarter: Optional[int] = Field(None, description="Quarter (1-4) for quarterly reports, None for annual")
    filing_date: date = Field(..., description="Date document was filed with SEC")
    
    # Content Classification
    business_segment: Optional[BusinessSegment] = Field(None, description="Primary business segment")
    section: Optional[DocumentSection] = Field(None, description="Document section")
    subsection: Optional[str] = Field(None, description="Specific subsection within section")
    
    # Financial Metadata
    currency: str = Field(default="USD", description="Currency code (ISO 4217)")
    fiscal_quarter_end: Optional[date] = Field(None, description="End date of fiscal period")
    
    # Document Reference
    source_url: Optional[str] = Field(None, description="URL to original document (e.g., SEC Edgar)")
    document_id: Optional[str] = Field(None, description="SEC Document ID or internal reference")
    processed_date: date = Field(..., description="When document was processed")
    
    # Extraction Metadata
    page_count: Optional[int] = Field(None, description="Total pages in document")
    word_count: Optional[int] = Field(None, description="Approximate word count")
    language: str = Field(default="en", description="ISO 639-1 language code")
    
    class Config:
        use_enum_values = True


class FinancialChunkMetadata(BaseModel):
    """Metadata for individual chunks from financial documents."""
    
    document_metadata: FinancialDocumentMetadata = Field(..., description="Parent document metadata")
    
    # Chunk Location
    page_number: Optional[int] = Field(None, description="Page number in original document")
    chunk_index: int = Field(..., description="Index of chunk within document")
    
    # Chunk Classification
    contains_financial_data: bool = Field(default=False, description="Whether chunk contains numerical financial data")
    contains_table: bool = Field(default=False, description="Whether chunk contains table data")
    key_metrics: list[str] = Field(default_factory=list, description="Key financial metrics mentioned")
    
    # Quality Metrics
    chunk_confidence: float = Field(default=1.0, description="Confidence score for extraction (0-1)")
