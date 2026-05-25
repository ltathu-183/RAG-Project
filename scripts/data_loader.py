import os
import logging
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Any
import re
import hashlib
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def table_to_markdown(table_text: str) -> str:
    """
    Convert table text to Markdown format for better preservation of structure
    
    Args:
        table_text: Raw table text from PDF
        
    Returns:
        Markdown formatted table
    """
    lines = table_text.strip().split('\n')
    if len(lines) < 2:
        return table_text
    
    # Simple table to markdown conversion
    markdown_lines = []
    for i, line in enumerate(lines):
        # Split by multiple spaces or tabs
        cells = re.split(r'\s{2,}|\t', line.strip())
        if cells:
            markdown_line = '| ' + ' | '.join(cells) + ' |'
            markdown_lines.append(markdown_line)
            
            # Add separator after header (first row)
            if i == 0:
                separator = '| ' + ' | '.join(['---'] * len(cells)) + ' |'
                markdown_lines.append(separator)
    
    return '\n'.join(markdown_lines)

def compute_content_hash(content: str) -> str:
    """
    Compute SHA256 hash of content for change detection
    
    Args:
        content: Text content
        
    Returns:
        SHA256 hash string
    """
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def load_pdfs(data_path, use_hi_res=True, convert_tables=True, track_metadata=True):
    """
    Load PDFs with Layout-Aware Parsing for better table and structure preservation
    Enhanced with metadata tracking for citations and sync
    
    Args:
        data_path: Path to data directory
        use_hi_res: Use high-resolution strategy for better layout detection
        convert_tables: Convert tables to Markdown format
        track_metadata: Track detailed metadata for citations
        
    Returns:
        List of processed documents with enhanced metadata
    """
    all_docs = []
    if not os.path.exists(data_path) or not os.listdir(data_path):
        logger.warning(f"Data path {data_path} is empty or doesn't exist")
        return []

    strategy = "hi_res" if use_hi_res else "fast"
    logger.info(f"Loading PDFs with strategy: {strategy}")
    
    for file in os.listdir(data_path):
        if file.endswith(".pdf"):
            full_path = os.path.join(data_path, file)
            logger.info(f"Processing: {file}")
            
            try:
                # Layout-Aware Parsing with hi_res strategy
                loader = UnstructuredPDFLoader(
                    full_path, 
                    mode="elements", 
                    strategy=strategy,
                    extract_tables_in_html=True if convert_tables else False
                )
                docs = loader.load()
                
                # Process tables to Markdown if enabled
                if convert_tables:
                    for doc in docs:
                        if doc.metadata.get('category') == 'Table':
                            # Convert table content to Markdown
                            doc.page_content = table_to_markdown(doc.page_content)
                            doc.metadata['table_format'] = 'markdown'
                
                # Add enhanced metadata
                for doc in docs:
                    # Ensure source is set
                    if 'source' not in doc.metadata:
                        doc.metadata['source'] = file
                    
                    # Add processing timestamp
                    doc.metadata['processed_at'] = datetime.now().isoformat()
                    
                    # Add content hash for sync
                    if track_metadata:
                        doc.metadata['content_hash'] = compute_content_hash(doc.page_content)
                    
                    # Add line number tracking if available
                    if track_metadata and 'element_id' in doc.metadata:
                        doc.metadata['element_id'] = doc.metadata['element_id']
                
                all_docs.extend(docs)
                logger.info(f"Loaded {len(docs)} elements from {file}")
                
            except Exception as e:
                logger.error(f"Error processing {file}: {e}")
                continue

    # Enhanced chunking with table awareness and metadata preservation
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200, 
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len
    )
    
    # Split documents while preserving table structure and adding chunk metadata
    split_docs = []
    chunk_counter = 0
    
    for doc in all_docs:
        # If it's a table, keep it intact
        if doc.metadata.get('category') == 'Table':
            # Add chunk ID
            doc.metadata['chunk_id'] = f"{doc.metadata['source']}_table_{chunk_counter}"
            chunk_counter += 1
            split_docs.append(doc)
        else:
            # Split regular text
            chunks = text_splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                # Add chunk-specific metadata
                chunk.metadata['chunk_id'] = f"{doc.metadata['source']}_chunk_{chunk_counter}"
                chunk.metadata['chunk_index'] = i
                chunk_counter += 1
                
                # Preserve original metadata
                for key, value in doc.metadata.items():
                    if key not in chunk.metadata:
                        chunk.metadata[key] = value
                
                # Add content hash for chunk
                if track_metadata:
                    chunk.metadata['content_hash'] = compute_content_hash(chunk.page_content)
                
                split_docs.append(chunk)
    
    logger.info(f"Total documents after processing: {len(split_docs)}")
    logger.info(f"Total chunks created: {chunk_counter}")
    return split_docs