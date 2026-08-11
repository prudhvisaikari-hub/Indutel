from rapidfuzz.fuzz import ratio

FUZZY_MATCH_THRESHOLD = 0.85


def product_match_score(csv_name: str, document_name: str) -> float:
    return ratio(csv_name.lower(), document_name.lower()) / 100


def match_product_to_document(product: dict, documents: list[dict]) -> dict | None:
    """Match order: exact part number -> exact SKU -> brand+name -> fuzzy name.

    Embedding similarity and human review are the fallback layers, handled
    upstream by the retriever / review dashboard respectively.
    """
    part_number = product.get("manufacturer_part_number")
    if part_number:
        for doc in documents:
            if doc.get("manufacturer_part_number") == part_number:
                return doc

    sku = product.get("sku")
    if sku:
        for doc in documents:
            if doc.get("sku") == sku:
                return doc

    brand = (product.get("brand") or "").strip().lower()
    name = (product.get("product_name") or "").strip().lower()
    if brand and name:
        for doc in documents:
            if (doc.get("brand") or "").strip().lower() == brand and \
               (doc.get("product_name") or "").strip().lower() == name:
                return doc

    best_match, best_score = None, 0.0
    for doc in documents:
        score = product_match_score(product.get("product_name", ""), doc.get("product_name", ""))
        if score > best_score:
            best_match, best_score = doc, score

    if best_score >= FUZZY_MATCH_THRESHOLD:
        return best_match

    return None  # send to human review — do not guess a match
