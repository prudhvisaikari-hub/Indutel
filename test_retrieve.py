import asyncio
from app.db.database import SessionLocal, init_db
from app.db import repository as repo
from app.ingestion.csv_loader import load_products_csv
from app.ingestion.pdf_loader import extract_pdf_pages
from app.ai.retriever import build_chunks, index_chunks, retrieve_context
from app.ai.vector_store import get_client

init_db()
db = SessionLocal()

# Load products
records = load_products_csv("data/raw/products.csv")
for record in records:
    if record["product_id"] == "MTR001":
        product = {
            "product_id": record["product_id"],
            "product_name": record.get("product_name", ""),
            "brand": record.get("brand"),
            "category": record.get("category", "Industrial Motor"),
            "description": record.get("description"),
            "attributes": {},
            "completeness_score": 0.0,
            "confidence_score": 0.0,
            "validation_status": "review_required",
            "warnings": [],
        }
        repo.create_or_update_product(db, product)

# Extract PDF
pages = extract_pdf_pages("data/raw/spec.pdf")
chunks = build_chunks(pages, "MTR001", "Industrial Motor")
repo.add_chunks(db, chunks)

# Now simulate retrieve_context
db_chunks = repo.get_chunks_for_product(db, "MTR001")
print("Number of chunks in DB:", len(db_chunks))

evidence = retrieve_context("MTR001", "power", chunks=db_chunks)
print("Evidence found:", len(evidence))
print("Evidence chunks:", evidence)
