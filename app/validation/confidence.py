def calculate_completeness(attributes: dict, required_fields: list[str]) -> float:
    if not required_fields:
        return 0.0

    available = sum(
        1 for field in required_fields
        if attributes.get(field) and attributes[field].get("value")
    )

    return round(available / len(required_fields), 3)


def calculate_confidence(attributes: dict) -> float:
    scores = [
        attribute["confidence"]
        for attribute in attributes.values()
        if attribute and attribute.get("confidence") is not None
    ]

    return round(sum(scores) / len(scores), 3) if scores else 0.0


def decide_status(confidence: float, warnings: list[str], conflicts: bool,
                   approval_threshold: float = 0.90) -> str:
    if conflicts:
        return "review_required"

    if warnings:
        return "review_required"

    if confidence >= approval_threshold:
        return "approved"

    return "review_required"


def has_conflicts(attributes: dict) -> bool:
    return any(a and a.get("conflict") for a in attributes.values())
