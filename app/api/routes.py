import shutil

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session
import pandas as pd

from app.config import settings
from app.db.database import get_db
from app.db import repository as repo
from app.ingestion.csv_loader import load_products_csv
from app.ingestion.pdf_loader import extract_pdf_pages
from app.ingestion.web_loader import extract_url_text
from app.ingestion.batch_loader import process_zip_batch
from app.ai.retriever import build_chunks
from app.ai.extractor import extract_all_attributes
from app.ai.matching import match_product_to_document
from pydantic import BaseModel
from app.validation.units import normalize_value
from app.validation.rules import validate_motor
from app.validation.confidence import calculate_completeness, calculate_confidence, decide_status, has_conflicts
from app.models.product import MotorAttributes

router = APIRouter()

REQUIRED_FIELDS = ["power", "voltage", "frequency"]
MOTOR_ATTRIBUTES = list(MotorAttributes.model_fields.keys())

class URLRequest(BaseModel):
    url: str

class WebhookRequest(BaseModel):
    webhook_url: str


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    destination = settings.raw_dir / file.filename
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "uploaded", "path": str(destination)}


@router.post("/products/ingest")
async def ingest_products(filename: str, db: Session = Depends(get_db)):
    """Ingest a previously uploaded CSV of products into the database."""
    file_path = settings.raw_dir / filename
    if not file_path.exists():
        raise HTTPException(404, f"File not found: {filename}. Upload it first via /documents/upload")

    records = load_products_csv(str(file_path))
    ingested = []

    for record in records:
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
        ingested.append(product["product_id"])

    return {"ingested": ingested, "count": len(ingested)}


@router.post("/products/{product_id}/attach-document")
async def attach_document(product_id: str, filename: str, db: Session = Depends(get_db)):
    """Extract + chunk a PDF and associate it with a product for evidence retrieval."""
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    file_path = settings.raw_dir / filename
    if not file_path.exists():
        raise HTTPException(404, f"File not found: {filename}")

    pages = extract_pdf_pages(str(file_path))
    chunks = build_chunks(pages, product_id, product.category)
    added = repo.add_chunks(db, chunks)

    from app.ai.retriever import index_chunks
    index_chunks(chunks)

    return {"product_id": product_id, "pages_extracted": len(pages), "chunks_created": added}


@router.post("/products/{product_id}/attach-url")
async def attach_url(product_id: str, request: URLRequest, db: Session = Depends(get_db)):
    """Extract + chunk web text from a URL and associate it with a product for evidence retrieval."""
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    pages = extract_url_text(request.url)
    if not pages:
        raise HTTPException(400, "Could not extract any text from the provided URL")

    chunks = build_chunks(pages, product_id, product.category)
    added = repo.add_chunks(db, chunks)

    from app.ai.retriever import index_chunks
    index_chunks(chunks)

    return {"product_id": product_id, "pages_extracted": len(pages), "chunks_created": added}


@router.post("/documents/upload-batch")
async def upload_batch(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Accepts a ZIP file of PDFs, unzips it, and processes matching products."""
    if not file.filename.endswith(".zip"):
        raise HTTPException(400, "File must be a ZIP archive")

    destination = settings.raw_dir / file.filename
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        results = process_zip_batch(str(destination), db)
    except Exception as e:
        raise HTTPException(400, str(e))
        
    return results


@router.post("/products/match")
async def match_products(source_products: list[dict], candidate_documents: list[dict]):
    """Match a list of source-of-truth products against candidate document
    records (e.g. records parsed from a second catalog or supplier feed).

    Uses the exact-part-number -> SKU -> brand+name -> fuzzy-name order.
    Unmatched products are returned separately for human review rather than
    being force-matched.
    """
    matched, unmatched = [], []

    for product in source_products:
        match = match_product_to_document(product, candidate_documents)
        if match:
            matched.append({"product": product, "matched_document": match})
        else:
            unmatched.append(product)

    return {
        "matched": matched,
        "unmatched": unmatched,
        "match_rate": round(len(matched) / len(source_products), 3) if source_products else 0.0,
    }


@router.post("/products/{product_id}/extract-async")
async def extract_product_async(product_id: str, db: Session = Depends(get_db)):
    """Queue extraction as a background Celery job instead of blocking the
    request on the LLM call. Poll GET /tasks/{task_id} for the result."""
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    from app.worker.tasks import extract_product_task
    task = extract_product_task.delay(product_id)
    return {"task_id": task.id, "status": "queued"}


@router.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    from app.worker.celery_app import celery_app
    result = celery_app.AsyncResult(task_id)
    return {"task_id": task_id, "status": result.status, "result": result.result if result.ready() else None}


@router.post("/products/{product_id}/extract")
async def extract_product(product_id: str, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    chunks = repo.get_chunks_for_product(db, product_id)
    extracted = extract_all_attributes(product_id, product.product_name, MOTOR_ATTRIBUTES, chunks=chunks)

    attributes = {}
    for name, attribute_value in extracted.items():
        as_dict = attribute_value.model_dump()
        if as_dict.get("value") and as_dict.get("unit"):
            try:
                normalized = normalize_value(name, float(as_dict["value"]), as_dict["unit"])
                as_dict["normalized_value"] = normalized["normalized_value"]
            except (ValueError, TypeError):
                pass
        attributes[name] = as_dict

    repo.create_or_update_product(db, {"product_id": product_id, "attributes": attributes})
    return {"product_id": product_id, "attributes": attributes}


@router.post("/products/{product_id}/validate")
async def validate_product(product_id: str, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    product_dict = repo.product_to_dict(product)
    warnings = validate_motor(product_dict)
    completeness = calculate_completeness(product_dict["attributes"], REQUIRED_FIELDS)
    confidence = calculate_confidence(product_dict["attributes"])
    conflicts = has_conflicts(product_dict["attributes"])
    status = decide_status(confidence, warnings, conflicts, settings.confidence_approval_threshold)

    repo.create_or_update_product(db, {
        "product_id": product_id,
        "warnings": warnings,
        "completeness_score": completeness,
        "confidence_score": confidence,
        "validation_status": status,
    })

    return {
        "product_id": product_id,
        "warnings": warnings,
        "completeness_score": completeness,
        "confidence_score": confidence,
        "validation_status": status,
    }


@router.get("/products/{product_id}")
async def get_product(product_id: str, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")
    return repo.product_to_dict(product)


@router.get("/products")
async def list_products(db: Session = Depends(get_db)):
    products = [repo.product_to_dict(p) for p in repo.list_products(db)]
    return {"products": products, "count": len(products)}


@router.get("/products/{product_id}/evidence")
async def get_evidence(product_id: str, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    attributes = product.attributes or {}
    evidence = {name: attribute.get("evidence", []) for name, attribute in attributes.items()}
    return {"product_id": product_id, "evidence": evidence}


@router.get("/products/{product_id}/conflicts")
async def get_conflicts(product_id: str, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    attributes = product.attributes or {}
    conflicts = {name: a for name, a in attributes.items() if a.get("conflict")}
    return {"product_id": product_id, "conflicts": conflicts}


@router.post("/products/{product_id}/approve")
async def approve_product(product_id: str, corrected_attributes: dict | None = None, db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    attributes = dict(product.attributes or {})
    if corrected_attributes:
        for name, value in corrected_attributes.items():
            if name in attributes:
                attributes[name].update(value)

    repo.create_or_update_product(db, {
        "product_id": product_id,
        "attributes": attributes,
        "validation_status": "approved",
    })
    return {"product_id": product_id, "validation_status": "approved"}


@router.post("/products/{product_id}/reject")
async def reject_product(product_id: str, reason: str = "", db: Session = Depends(get_db)):
    product = repo.get_product(db, product_id)
    if not product:
        raise HTTPException(404, "Unknown product_id")

    warnings = list(product.warnings or [])
    if reason:
        warnings.append(f"Rejected: {reason}")

    repo.create_or_update_product(db, {
        "product_id": product_id,
        "validation_status": "rejected",
        "warnings": warnings,
    })
    return {"product_id": product_id, "validation_status": "rejected"}


@router.get("/exports/{export_format}")
async def export_catalog(export_format: str, db: Session = Depends(get_db)):
    if export_format not in {"json", "csv", "excel"}:
        raise HTTPException(400, "format must be one of: json, csv, excel")

    products = [repo.product_to_dict(p) for p in repo.list_products(db)]
    settings.exports_dir.mkdir(parents=True, exist_ok=True)

    if export_format == "json":
        import json
        out_path = settings.exports_dir / "catalog.json"
        out_path.write_text(json.dumps(products, indent=2))
        return {"path": str(out_path), "count": len(products)}

    flat_rows = []
    for product in products:
        row = {
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "brand": product.get("brand"),
            "category": product.get("category"),
            "completeness_score": product.get("completeness_score"),
            "confidence_score": product.get("confidence_score"),
            "validation_status": product.get("validation_status"),
        }
        for name, attribute in product.get("attributes", {}).items():
            row[f"{name}_value"] = attribute.get("value")
            row[f"{name}_normalized"] = attribute.get("normalized_value")
            row[f"{name}_unit"] = attribute.get("unit")
        flat_rows.append(row)

    df = pd.DataFrame(flat_rows)

    if export_format == "csv":
        out_path = settings.exports_dir / "catalog.csv"
        df.to_csv(out_path, index=False)
    else:
        out_path = settings.exports_dir / "catalog.xlsx"
        df.to_excel(out_path, index=False)

    return {"path": str(out_path), "count": len(products)}


@router.post("/exports/webhook")
async def export_webhook(request: WebhookRequest, db: Session = Depends(get_db)):
    """Pushes the validated catalog to an external webhook URL."""
    products = [repo.product_to_dict(p) for p in repo.list_products(db)]
    
    import requests
    try:
        response = requests.post(request.webhook_url, json={"catalog": products}, timeout=15)
        response.raise_for_status()
        return {"status": "success", "message": f"Successfully pushed {len(products)} products to webhook."}
    except Exception as e:
        raise HTTPException(500, f"Webhook push failed: {str(e)}")
