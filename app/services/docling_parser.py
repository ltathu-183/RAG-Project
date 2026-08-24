"""
Docling parser wrapper for financial document intelligence.

OCR modes:
    auto -> OCR only if PDF has no text
    on   -> always OCR
    off  -> never OCR
"""

from __future__ import annotations

import os
import logging
from typing import Optional, Dict, Any, List
from datetime import date
from pathlib import Path

try:
    from docling.document_converter import (
        DocumentConverter,
        PdfFormatOption,
    )
    from docling.datamodel.base_models import (
        ConversionStatus,
        InputFormat,
    )
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
    )

    DOCLING_AVAILABLE = True

except ImportError:
    DOCLING_AVAILABLE = False

from pypdf import PdfReader

from app.schemas.financial_metadata import (
    FinancialDocumentMetadata,
    DocumentType,
)

logger = logging.getLogger(__name__)


def is_text_pdf(file_path: str) -> bool:
    """
    Check whether PDF already contains extractable text.
    """

    try:
        reader = PdfReader(file_path)

        for page in reader.pages[:10]:
            text = page.extract_text()

            if text and len(text.strip()) > 100:
                return True

        return False

    except Exception:
        return False


class DoclingFinancialParser:
    """
    Parse financial documents using Docling.

    OCR modes:
        auto -> OCR only when text layer missing
        on   -> force OCR
        off  -> disable OCR
    """

    def __init__(
        self,
        model_name: str = "base",
        ocr_mode: str = "auto",
    ):
        if not DOCLING_AVAILABLE:
            logger.warning(
                "Docling not installed. Run: pip install docling"
            )

        self.model_name = model_name
        self.ocr_mode = ocr_mode

    def _create_converter(
        self,
        file_path: str,
        ocr_mode: Optional[str] = None,
    ) -> DocumentConverter:

        mode = ocr_mode or self.ocr_mode

        pipeline_options = PdfPipelineOptions()

        pipeline_options.do_table_structure = True

        if mode == "on":
            pipeline_options.do_ocr = True

        elif mode == "off":
            pipeline_options.do_ocr = False

        else:
            pipeline_options.do_ocr = not is_text_pdf(file_path)

        logger.info(
            f"{os.path.basename(file_path)} | "
            f"ocr_mode={mode} | "
            f"ocr_enabled={pipeline_options.do_ocr}"
        )

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

    def parse_file(
        self,
        file_path: str,
        ocr_mode: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Parse a financial document file.
        """

        if not DOCLING_AVAILABLE:
            logger.error("Docling converter not available")
            return None

        try:
            source = Path(file_path)

            converter = self._create_converter(
                file_path=file_path,
                ocr_mode=ocr_mode,
            )

            result = converter.convert(source)

            if result.status != ConversionStatus.SUCCESS:
                logger.error(
                    f"Conversion failed: {result.status}"
                )
                return None

            return self._extract_data(result.document)

        except Exception as e:
            logger.exception(
                f"Error parsing {file_path}: {e}"
            )
            return None

    def _extract_data(self, doc) -> Dict[str, Any]:
        """
        Extract text, tables and metadata.
        """

        extracted = {
            "text": doc.export_to_markdown(),
            "tables": [],
            "metadata": {},
            "pages": len(doc.pages)
            if hasattr(doc, "pages")
            else 0,
        }

        try:
            if hasattr(doc, "tables"):

                for table in doc.tables:

                    extracted["tables"].append(
                        {
                            "html": (
                                table.export_to_html()
                                if hasattr(
                                    table,
                                    "export_to_html",
                                )
                                else None
                            ),
                            "markdown": (
                                table.export_to_markdown()
                                if hasattr(
                                    table,
                                    "export_to_markdown",
                                )
                                else None
                            ),
                        }
                    )

        except Exception as e:
            logger.debug(
                f"Error extracting tables: {e}"
            )

        return extracted

    def detect_financial_metadata(
        self,
        text: str,
        filename: str = "",
    ) -> Optional[FinancialDocumentMetadata]:

        metadata_clues = self._extract_metadata_clues(
            text,
            filename,
        )

        if (
            not metadata_clues.get("company_name")
            or not metadata_clues.get("document_type")
        ):
            return None

        try:
            return FinancialDocumentMetadata(
                company_name=metadata_clues.get(
                    "company_name",
                    "Unknown",
                ),
                company_ticker=metadata_clues.get(
                    "company_ticker",
                    "UNKNOWN",
                ),
                document_type=metadata_clues.get(
                    "document_type",
                    DocumentType.OTHER,
                ),
                fiscal_year=metadata_clues.get(
                    "fiscal_year",
                    2024,
                ),
                quarter=metadata_clues.get(
                    "quarter",
                ),
                filing_date=metadata_clues.get(
                    "filing_date",
                    date.today(),
                ),
                business_segment=metadata_clues.get(
                    "business_segment",
                ),
                processed_date=date.today(),
            )

        except Exception as e:
            logger.error(
                f"Error creating metadata: {e}"
            )
            return None

    def _extract_metadata_clues(
        self,
        text: str,
        filename: str,
    ) -> Dict[str, Any]:

        import re
        from datetime import datetime

        clues = {}

        text_lower = text.lower()

        if (
            "form 10-k" in text_lower
            or "10-k" in filename.lower()
        ):
            clues["document_type"] = (
                DocumentType.ANNUAL_REPORT
            )

        elif (
            "form 10-q" in text_lower
            or "10-q" in filename.lower()
        ):
            clues["document_type"] = (
                DocumentType.QUARTERLY_REPORT
            )

        elif (
            "form 8-k" in text_lower
            or "8-k" in filename.lower()
        ):
            clues["document_type"] = (
                DocumentType.CURRENT_REPORT
            )

        else:
            clues["document_type"] = (
                DocumentType.OTHER
            )

        lines = text.split("\n")

        for line in lines[:20]:

            if (
                "inc." in line.lower()
                or "corporation" in line.lower()
            ):
                clues["company_name"] = (
                    line.strip()
                )
                break

        year_match = re.search(
            r"(20\d{2})",
            text[:1000],
        )

        if year_match:
            clues["fiscal_year"] = int(
                year_match.group(1)
            )

        date_match = re.search(
            r"(\w+ \d{1,2}, 20\d{2})|(\d{1,2}/\d{1,2}/20\d{2})",
            text[:2000],
        )

        if date_match:

            try:
                clues["filing_date"] = (
                    datetime.strptime(
                        date_match.group(0),
                        "%B %d, %Y",
                    ).date()
                )

            except Exception:
                clues["filing_date"] = (
                    date.today()
                )

        return clues

    def chunk_financial_document(
        self,
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200,
    ) -> List[str]:

        chunks = []

        sections = text.split("\n\n")

        current_chunk = ""

        for section in sections:

            if (
                len(current_chunk)
                + len(section)
                < chunk_size
            ):
                current_chunk += (
                    section + "\n\n"
                )

            else:

                if current_chunk:
                    chunks.append(
                        current_chunk.strip()
                    )

                current_chunk = (
                    section + "\n\n"
                )

        if current_chunk:
            chunks.append(
                current_chunk.strip()
            )

        return chunks


def get_parser(
    ocr_mode: str = "auto",
) -> DoclingFinancialParser:
    """
    Create parser instance.

    Avoid singleton because OCR mode
    may differ between requests.
    """

    return DoclingFinancialParser(
        ocr_mode=ocr_mode
    )


def parse_financial_document(
    file_path: str,
    ocr_mode: str = "auto",
) -> Optional[Dict[str, Any]]:

    parser = get_parser(
        ocr_mode=ocr_mode
    )

    return parser.parse_file(
        file_path=file_path,
        ocr_mode=ocr_mode,
    )
