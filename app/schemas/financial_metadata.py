"""
Financial document schema definitions.

These are the structured objects the platform builds from raw PDFs.
Everything downstream (retrieval, citation, analysis) uses these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Optional, List, Dict, Any


# ── Enumerations ──────────────────────────────────────────────────────────────

class DocumentType(str, Enum):
    ANNUAL_REPORT      = "10-K"
    QUARTERLY_REPORT   = "10-Q"
    CURRENT_REPORT     = "8-K"
    EARNINGS_RELEASE   = "earnings_release"
    INVESTOR_PRES      = "investor_presentation"
    PROXY_STATEMENT    = "DEF-14A"
    OTHER              = "other"


class DocumentSection(str, Enum):
    """Standard sections found in SEC filings."""
    BUSINESS           = "Item 1 - Business"
    RISK_FACTORS       = "Item 1A - Risk Factors"
    PROPERTIES         = "Item 2 - Properties"
    LEGAL              = "Item 3 - Legal Proceedings"
    MDA                = "Item 7 - MD&A"
    QUANTITATIVE_RISK  = "Item 7A - Quantitative Risk"
    FINANCIAL_STMTS    = "Item 8 - Financial Statements"
    CONTROLS           = "Item 9A - Controls"
    EXHIBITS           = "Item 15 - Exhibits"
    NOTES              = "Notes to Financial Statements"
    UNKNOWN            = "unknown"


class BusinessSegment(str, Enum):
    """Common segment names — extend per company as needed."""
    PRODUCTS           = "Products"
    SERVICES           = "Services"
    CLOUD              = "Cloud"
    HARDWARE           = "Hardware"
    SOFTWARE           = "Software"
    GEOGRAPHIC_AMERICAS  = "Americas"
    GEOGRAPHIC_EMEA      = "Europe, Middle East & Africa"
    GEOGRAPHIC_APAC      = "Asia Pacific"
    CONSOLIDATED       = "Consolidated"
    OTHER              = "Other"


# ── Core metadata object ──────────────────────────────────────────────────────

@dataclass
class FinancialDocumentMetadata:
    """
    Structured metadata extracted from a financial document.
    Stored alongside every chunk so retrieval can filter by company/period.
    """
    company_name:    str
    company_ticker:  str
    document_type:   DocumentType
    fiscal_year:     int
    filing_date:     date
    processed_date:  date = field(default_factory=date.today)

    # Optional enrichment
    quarter:         Optional[int]            = None   # 1-4, None for annual
    business_segment: Optional[BusinessSegment] = None
    section:         Optional[DocumentSection] = None
    page_number:     Optional[int]            = None
    table_index:     Optional[int]            = None   # which table on that page
    source_filename: Optional[str]            = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a flat dict suitable for FAISS/Qdrant metadata payloads."""
        return {
            "company_name":    self.company_name,
            "company_ticker":  self.company_ticker,
            "document_type":   self.document_type.value,
            "fiscal_year":     self.fiscal_year,
            "quarter":         self.quarter,
            "filing_date":     self.filing_date.isoformat(),
            "processed_date":  self.processed_date.isoformat(),
            "business_segment": self.business_segment.value if self.business_segment else None,
            "section":         self.section.value if self.section else None,
            "page_number":     self.page_number,
            "table_index":     self.table_index,
            "source_filename": self.source_filename,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FinancialDocumentMetadata":
        """Reconstruct from a flat metadata dict (e.g. loaded back from vector store)."""
        return cls(
            company_name    = d.get("company_name", "Unknown"),
            company_ticker  = d.get("company_ticker", "UNKNOWN"),
            document_type   = DocumentType(d.get("document_type", "other")),
            fiscal_year     = int(d.get("fiscal_year", 0)),
            filing_date     = date.fromisoformat(d["filing_date"]) if d.get("filing_date") else date.today(),
            processed_date  = date.fromisoformat(d["processed_date"]) if d.get("processed_date") else date.today(),
            quarter         = d.get("quarter"),
            business_segment= BusinessSegment(d["business_segment"]) if d.get("business_segment") else None,
            section         = DocumentSection(d["section"]) if d.get("section") else None,
            page_number     = d.get("page_number"),
            table_index     = d.get("table_index"),
            source_filename = d.get("source_filename"),
        )


# ── Financial entity objects ──────────────────────────────────────────────────

@dataclass
class FinancialMetric:
    """
    A single extracted financial figure with its context.

    Example:
        FinancialMetric(name="Revenue", value=383.29, unit="USD_billions",
                        period="FY2023", gaap=True, source_page=45)
    """
    name:        str
    value:       float
    unit:        str            # e.g. "USD_millions", "percent", "ratio"
    period:      str            # e.g. "FY2023", "Q2 2024", "TTM"
    gaap:        bool = True
    prior_value: Optional[float] = None    # prior period for comparison
    yoy_change:  Optional[float] = None    # percentage, computed if both values present
    source_page: Optional[int]  = None
    source_table: Optional[int] = None
    notes:       Optional[str]  = None

    def __post_init__(self):
        if self.prior_value is not None and self.prior_value != 0 and self.yoy_change is None:
            self.yoy_change = round((self.value - self.prior_value) / abs(self.prior_value) * 100, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name":         self.name,
            "value":        self.value,
            "unit":         self.unit,
            "period":       self.period,
            "gaap":         self.gaap,
            "prior_value":  self.prior_value,
            "yoy_change":   self.yoy_change,
            "source_page":  self.source_page,
            "source_table": self.source_table,
            "notes":        self.notes,
        }


@dataclass
class ExtractedTable:
    """
    A table pulled from a document, kept as both markdown (for embedding)
    and HTML (for rendering).
    """
    page_number: int
    table_index: int            # ordinal on the page
    title:       Optional[str]  # caption if detectable
    markdown:    str            # used for embedding / LLM context
    html:        Optional[str]  # used for rendering in UI
    section:     Optional[DocumentSection] = None
    metrics:     List[FinancialMetric]     = field(default_factory=list)

    def to_chunk_text(self) -> str:
        """Return the text that should be embedded for this table."""
        header = f"[Table {self.table_index}, Page {self.page_number}]"
        if self.title:
            header += f" {self.title}"
        return f"{header}\n{self.markdown}"


@dataclass
class ParsedFinancialDocument:
    """
    The complete structured output of parsing one financial document.
    Produced by DoclingFinancialParser and consumed by DocumentService.
    """
    metadata:    FinancialDocumentMetadata
    full_text:   str                           # full markdown from Docling
    tables:      List[ExtractedTable]          = field(default_factory=list)
    sections:    Dict[DocumentSection, str]    = field(default_factory=dict)
    metrics:     List[FinancialMetric]         = field(default_factory=list)
    page_count:  int                           = 0
    parse_error: Optional[str]                 = None

    @property
    def succeeded(self) -> bool:
        return self.parse_error is None and bool(self.full_text)
