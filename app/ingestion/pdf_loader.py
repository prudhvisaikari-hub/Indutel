import pymupdf as fitz  # PyMuPDF
from pathlib import Path

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    OCR_AVAILABLE = False


def extract_pdf_pages(file_path: str) -> list[dict]:
    """Extract text per page. Falls back to OCR for pages with no text layer."""
    document = fitz.open(file_path)
    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()

        if not text and OCR_AVAILABLE:
            text = extract_ocr_page(_render_page_to_image(page))

        if text:
            pages.append({
                "source_id": Path(file_path).stem,
                "source_name": Path(file_path).name,
                "page": page_number,
                "text": text
            })

    document.close()
    return pages


def _render_page_to_image(page, zoom: float = 2.0):
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def extract_ocr_page(image) -> str:
    if not OCR_AVAILABLE:
        raise RuntimeError("pytesseract/Pillow not installed — OCR unavailable")
    return pytesseract.image_to_string(image)
