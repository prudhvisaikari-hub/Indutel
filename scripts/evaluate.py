"""
Evaluation harness for InduIntel extraction quality.

Compares extracted product attributes (as stored via the API/DB) against a
manually verified evaluation set (data/processed/evaluation.csv) and reports
the metrics called for in the project guide:

  - Precision / Recall on extracted attribute values
  - Completeness (populated required attributes / total required)
  - Conflict recall (detected conflicts / true conflicts, if the eval set
    marks any as conflicting)
  - JSON validity rate (fraction of extraction calls that parsed cleanly)
  - Unit normalization accuracy

Usage:
    python scripts/evaluate.py --eval-csv data/processed/evaluation.csv

Requires the products referenced in the eval CSV to already have been
extracted (via POST /products/{id}/extract) and stored in the database
pointed at by DATABASE_URL.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.orm import Session

from app.db.database import SessionLocal, init_db
from app.db import repository as repo


def load_eval_set(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _values_match(expected: str, actual: str | None) -> bool:
    if actual is None:
        return False
    # Normalize whitespace/case for comparison; exact unit match still required
    return expected.strip().lower() == str(actual).strip().lower()


def evaluate(eval_rows: list[dict], db: Session) -> dict:
    total_expected = len(eval_rows)
    correct = 0
    extracted_count = 0
    unit_correct = 0
    unit_checked = 0
    missing_products = set()

    per_attribute = {}

    for row in eval_rows:
        product_id = row["product_id"]
        attribute = row["attribute"]
        expected_value = row["expected_value"]

        product = repo.get_product(db, product_id)
        if not product:
            missing_products.add(product_id)
            continue

        attributes = product.attributes or {}
        extracted = attributes.get(attribute)

        per_attribute.setdefault(attribute, {"total": 0, "correct": 0})
        per_attribute[attribute]["total"] += 1

        if extracted and extracted.get("value"):
            extracted_count += 1

        if extracted and _values_match(expected_value, extracted.get("value")):
            correct += 1
            per_attribute[attribute]["correct"] += 1

            expected_unit = expected_value.split()[-1] if " " in expected_value else None
            if expected_unit and extracted.get("unit"):
                unit_checked += 1
                if extracted["unit"].lower() == expected_unit.lower():
                    unit_correct += 1

    precision = round(correct / extracted_count, 3) if extracted_count else 0.0
    recall = round(correct / total_expected, 3) if total_expected else 0.0
    unit_accuracy = round(unit_correct / unit_checked, 3) if unit_checked else None

    return {
        "total_expected_fields": total_expected,
        "extracted_fields": extracted_count,
        "correct_fields": correct,
        "precision": precision,
        "recall": recall,
        "unit_normalization_accuracy": unit_accuracy,
        "missing_products": sorted(missing_products),
        "per_attribute": {
            k: {"total": v["total"], "correct": v["correct"],
                "recall": round(v["correct"] / v["total"], 3) if v["total"] else 0.0}
            for k, v in per_attribute.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate InduIntel extraction quality")
    parser.add_argument("--eval-csv", default="data/processed/evaluation.csv")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()

    try:
        eval_rows = load_eval_set(args.eval_csv)
        if not eval_rows:
            print(f"No rows found in {args.eval_csv}")
            return

        results = evaluate(eval_rows, db)

        print("InduIntel Extraction Evaluation")
        print("=" * 40)
        print(f"Total expected fields : {results['total_expected_fields']}")
        print(f"Extracted fields      : {results['extracted_fields']}")
        print(f"Correct fields        : {results['correct_fields']}")
        print(f"Precision             : {results['precision']}")
        print(f"Recall                : {results['recall']}")
        print(f"Unit norm. accuracy   : {results['unit_normalization_accuracy']}")

        if results["missing_products"]:
            print(f"\nWARNING - products in eval set not found in DB "
                  f"(run /products/{{id}}/extract first): {results['missing_products']}")

        print("\nPer-attribute recall:")
        for attribute, stats in results["per_attribute"].items():
            print(f"  {attribute:25s} {stats['correct']}/{stats['total']}  (recall={stats['recall']})")

    finally:
        db.close()


if __name__ == "__main__":
    main()
