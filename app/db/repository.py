import uuid
from sqlalchemy.orm import Session

from app.db.models import ProductORM, ChunkORM


def create_or_update_product(db: Session, product: dict) -> ProductORM:
    existing = db.get(ProductORM, product["product_id"])

    if existing:
        for key, value in product.items():
            setattr(existing, key, value)
        db.commit()
        db.refresh(existing)
        return existing

    orm_product = ProductORM(**product)
    db.add(orm_product)
    db.commit()
    db.refresh(orm_product)
    return orm_product


def get_product(db: Session, product_id: str) -> ProductORM | None:
    return db.get(ProductORM, product_id)


def list_products(db: Session) -> list[ProductORM]:
    return db.query(ProductORM).all()


def add_chunks(db: Session, chunks: list[dict]) -> int:
    orm_chunks = [
        ChunkORM(
            id=str(uuid.uuid4()),
            product_id=c["product_id"],
            text=c["text"],
            source_id=c["source_id"],
            source_name=c["source_name"],
            page=str(c.get("page")),
            category=c.get("category"),
        )
        for c in chunks
    ]
    db.add_all(orm_chunks)
    db.commit()
    return len(orm_chunks)


def get_chunks_for_product(db: Session, product_id: str) -> list[dict]:
    rows = db.query(ChunkORM).filter(ChunkORM.product_id == product_id).all()
    return [
        {
            "text": r.text,
            "source_id": r.source_id,
            "source_name": r.source_name,
            "page": r.page,
            "product_id": r.product_id,
            "category": r.category,
        }
        for r in rows
    ]


def product_to_dict(orm_product: ProductORM) -> dict:
    return {
        "product_id": orm_product.product_id,
        "product_name": orm_product.product_name,
        "brand": orm_product.brand,
        "category": orm_product.category,
        "description": orm_product.description,
        "attributes": orm_product.attributes or {},
        "completeness_score": orm_product.completeness_score,
        "confidence_score": orm_product.confidence_score,
        "validation_status": orm_product.validation_status,
        "warnings": orm_product.warnings or [],
    }
