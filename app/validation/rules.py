REQUIRED_FIELDS = ["power", "voltage", "frequency"]

VALID_CATEGORIES = {"Industrial Motor"}


def _numeric(value) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).split()[0].replace(",", ""))
    except (ValueError, IndexError):
        return None


def validate_motor(product: dict) -> list[str]:
    warnings = []
    attributes = product.get("attributes", {})

    for field in REQUIRED_FIELDS:
        attribute = attributes.get(field) or {}
        if not attribute.get("value"):
            warnings.append(f"Required field missing: {field}")

    voltage = attributes.get("voltage") or {}
    voltage_numeric = _numeric(voltage.get("normalized_value"))
    if voltage.get("normalized_value") is not None:
        if voltage_numeric is None:
            warnings.append("Voltage is not numeric")
        elif voltage_numeric <= 0:
            warnings.append("Voltage must be positive")

    power = attributes.get("power") or {}
    power_numeric = _numeric(power.get("normalized_value"))
    if power.get("normalized_value") is not None:
        if power_numeric is None:
            warnings.append("Power is not numeric")
        elif power_numeric <= 0:
            warnings.append("Power must be positive")
        elif power_numeric > 10000:
            warnings.append("Power value is outside a plausible range for this category")

    speed = attributes.get("speed") or {}
    speed_numeric = _numeric(speed.get("value"))
    if speed_numeric is not None and (speed_numeric <= 0 or speed_numeric > 20000):
        warnings.append("Speed value is outside a plausible range")

    if product.get("category") and product["category"] not in VALID_CATEGORIES:
        warnings.append(f"Unsupported category for this pipeline: {product['category']}")

    for field, attribute in attributes.items():
        if attribute and attribute.get("conflict"):
            warnings.append(f"Conflicting values detected for: {field}")

    return warnings


def find_duplicate_model_numbers(products: list[dict]) -> list[str]:
    seen = set()
    duplicates = []
    for product in products:
        model = (product.get("brand", "") + "|" + product.get("product_name", "")).lower()
        if model in seen:
            duplicates.append(product.get("product_id", "unknown"))
        seen.add(model)
    return duplicates
