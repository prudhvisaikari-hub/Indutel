from sqlalchemy import Column, String, Float, JSON
from app.db.database import Base


class ProductORM(Base):
    __tablename__ = "products"

    product_id = Column(String, primary_key=True, index=True)
    product_name = Column(String, nullable=False)
    brand = Column(String, nullable=True)
    category = Column(String, nullable=False)
    description = Column(String, nullable=True)

    attributes = Column(JSON, default=dict)
    completeness_score = Column(Float, default=0.0)
    confidence_score = Column(Float, default=0.0)
    validation_status = Column(String, default="review_required")
    warnings = Column(JSON, default=list)


class ChunkORM(Base):
    __tablename__ = "chunks"

    id = Column(String, primary_key=True)
    product_id = Column(String, index=True, nullable=False)
    text = Column(String, nullable=False)
    source_id = Column(String, nullable=False)
    source_name = Column(String, nullable=False)
    page = Column(String, nullable=True)
    category = Column(String, nullable=True)
