import zipfile
import uuid
import os
from pathlib import Path
import logging
from sqlalchemy.orm import Session

from app.config import settings
from app.db import repository as repo
from app.ingestion.pdf_loader import extract_pdf_pages
from app.ai.retriever import build_chunks, index_chunks

logger = logging.getLogger(__name__)

def process_zip_batch(zip_path: str, db: Session) -> dict:
    """
    Extracts a ZIP file of PDFs and maps them to existing products based on filename.
    Returns a summary dictionary.
    """
    extract_dir = settings.raw_dir / f"batch_{uuid.uuid4().hex[:8]}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    except Exception as e:
        logger.error(f"Failed to extract zip file: {e}")
        raise ValueError(f"Invalid ZIP file: {e}")

    results = {
        "matched": 0,
        "unmatched": 0,
        "errors": 0,
        "unmatched_files": []
    }

    # Find all PDFs recursively in the extracted directory
    for pdf_path in extract_dir.rglob("*.pdf"):
        filename = pdf_path.name
        product_id = pdf_path.stem  # the part before .pdf
        
        product = repo.get_product(db, product_id)
        if not product:
            logger.info(f"No matching product for {filename} (expected product_id: {product_id})")
            results["unmatched"] += 1
            results["unmatched_files"].append(filename)
            continue
            
        try:
            pages = extract_pdf_pages(str(pdf_path))
            if pages:
                chunks = build_chunks(pages, product_id, product.category)
                repo.add_chunks(db, chunks)
                index_chunks(chunks)
                results["matched"] += 1
            else:
                results["errors"] += 1
        except Exception as e:
            logger.error(f"Error processing {pdf_path}: {e}")
            results["errors"] += 1

    return results
