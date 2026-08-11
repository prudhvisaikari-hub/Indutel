import pandas as pd
from pathlib import Path


REQUIRED_COLUMNS = ["product_id", "product_name", "brand", "category", "description"]


def load_products_csv(file_path: str) -> list[dict]:
    """Load a raw product CSV and return a list of product dicts.

    Missing optional columns are tolerated; missing required columns raise
    a clear error rather than failing silently downstream.
    """
    df = pd.read_csv(file_path, dtype=str).fillna("")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    records = df.to_dict(orient="records")

    for record in records:
        record["source_id"] = Path(file_path).stem
        record["source_name"] = Path(file_path).name

    return records


def detect_duplicates(records: list[dict]) -> list[tuple[str, str]]:
    """Return pairs of product_ids that share an identical product_name."""
    seen: dict[str, str] = {}
    duplicates = []

    for record in records:
        name = record.get("product_name", "").strip().lower()
        if not name:
            continue
        if name in seen:
            duplicates.append((seen[name], record["product_id"]))
        else:
            seen[name] = record["product_id"]

    return duplicates
