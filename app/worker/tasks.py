from app.worker.celery_app import celery_app
from app.db.database import SessionLocal
from app.db import repository as repo
from app.ai.extractor import extract_all_attributes
from app.validation.units import normalize_value
from app.validation.rules import validate_motor
from app.validation.confidence import calculate_completeness, calculate_confidence, decide_status, has_conflicts
from app.models.product import MotorAttributes
from app.config import settings

MOTOR_ATTRIBUTES = list(MotorAttributes.model_fields.keys())
REQUIRED_FIELDS = ["power", "voltage", "frequency"]


@celery_app.task(name="induintel.extract_product")
def extract_product_task(product_id: str) -> dict:
    """Background version of POST /products/{id}/extract — lets the API
    return immediately for large batches instead of blocking on the LLM."""
    db = SessionLocal()
    try:
        product = repo.get_product(db, product_id)
        if not product:
            return {"status": "error", "reason": "unknown product_id"}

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
        return {"status": "extracted", "product_id": product_id, "attributes": attributes}
    finally:
        db.close()


@celery_app.task(name="induintel.validate_product")
def validate_product_task(product_id: str) -> dict:
    """Background version of POST /products/{id}/validate."""
    db = SessionLocal()
    try:
        product = repo.get_product(db, product_id)
        if not product:
            return {"status": "error", "reason": "unknown product_id"}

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
        return {"status": "validated", "product_id": product_id, "validation_status": status}
    finally:
        db.close()


@celery_app.task(name="induintel.batch_extract")
def batch_extract_task(product_ids: list[str]) -> dict:
    """Fan out extraction across many products — this is the point of the
    queue: ingest 500 products, kick off 500 background jobs, poll instead
    of holding an HTTP connection open."""
    results = [extract_product_task(pid) for pid in product_ids]
    return {"processed": len(results), "results": results}
