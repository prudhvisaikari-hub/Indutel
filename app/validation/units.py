from pint import UnitRegistry, UndefinedUnitError, DimensionalityError

ureg = UnitRegistry()

# Maps attribute -> target normalized unit
TARGET_UNITS = {
    "power": "kilowatt",
    "voltage": "volt",
    "frequency": "hertz",
    "speed": "rpm",
    "dimensions": "meter",
    "weight": "kilogram",
    "operating_temperature": "degC",
}

# pint doesn't know "rpm" by default
ureg.define("rpm = revolutions_per_minute")


def normalize_value(attribute: str, value: float, unit: str) -> dict:
    """Convert a raw (value, unit) pair to the standard unit for its attribute.

    Never guesses a unit — if the unit is missing or unrecognized, returns
    normalized_value=None with an explicit reason_code.
    """
    target = TARGET_UNITS.get(attribute)

    if not unit:
        return {"value": value, "original_unit": None, "normalized_value": None,
                "normalized_unit": target, "reason_code": "UNIT_MISSING"}

    if not target:
        return {"value": value, "original_unit": unit, "normalized_value": value,
                "normalized_unit": unit, "reason_code": "NO_NORMALIZATION_RULE"}

    try:
        quantity = value * ureg(unit)
        result = quantity.to(target)
        return {
            "value": value,
            "original_unit": unit,
            "normalized_value": round(result.magnitude, 4),
            "normalized_unit": target,
            "reason_code": "SUPPORTED",
        }
    except (UndefinedUnitError, DimensionalityError):
        return {"value": value, "original_unit": unit, "normalized_value": None,
                "normalized_unit": target, "reason_code": "UNIT_UNRECOGNIZED"}


def normalize_power(value: float, unit: str) -> dict:
    return normalize_value("power", value, unit)


def normalize_voltage(value: float, unit: str) -> dict:
    return normalize_value("voltage", value, unit)


def normalize_temperature(value: float, unit: str) -> dict:
    return normalize_value("operating_temperature", value, unit)
