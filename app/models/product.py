from pydantic import BaseModel, Field
from typing import Optional, List


class Evidence(BaseModel):
    source_id: str
    source_name: str
    page: Optional[int] = None
    section: Optional[str] = None
    quote: str


class AttributeValue(BaseModel):
    value: Optional[str] = None
    normalized_value: Optional[str] = None
    unit: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: List[Evidence] = []
    reason_code: Optional[str] = None
    conflict: bool = False


class MotorAttributes(BaseModel):
    power: Optional[AttributeValue] = None
    voltage: Optional[AttributeValue] = None
    frequency: Optional[AttributeValue] = None
    phase: Optional[AttributeValue] = None
    speed: Optional[AttributeValue] = None
    efficiency_class: Optional[AttributeValue] = None
    protection_rating: Optional[AttributeValue] = None
    insulation_class: Optional[AttributeValue] = None
    dimensions: Optional[AttributeValue] = None
    weight: Optional[AttributeValue] = None
    operating_temperature: Optional[AttributeValue] = None


class ProductRecord(BaseModel):
    product_id: str
    product_name: str
    brand: Optional[str] = None
    category: str
    description: Optional[str] = None
    attributes: MotorAttributes
    completeness_score: float = 0.0
    confidence_score: float = 0.0
    validation_status: str = "review_required"
    warnings: List[str] = []
