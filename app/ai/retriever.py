from app.ai.embeddings import embed_texts, embed_text
from app.ai.vector_store import upsert_chunks, search_chunks

ATTRIBUTE_KEYWORDS = {
    "power": ["power", "output", "kw", "watt", "hp"],
    "voltage": ["voltage", "volt", "v"],
    "frequency": ["frequency", "hz"],
    "phase": ["phase", "3-phase", "three phase", "single phase"],
    "speed": ["speed", "rpm"],
    "efficiency_class": ["efficiency", "ie1", "ie2", "ie3", "ie4"],
    "protection_rating": ["ip rating", "protection", "ip55", "ip54", "ip65"],
    "insulation_class": ["insulation class", "class f", "class h"],
    "dimensions": ["dimension", "mm", "length", "width", "height"],
    "weight": ["weight", "kg", "lbs"],
    "operating_temperature": ["operating temperature", "ambient temperature", "°c", "°f"],
}


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if overlap >= chunk_size:
            break  # avoid infinite loop on bad config

    return chunks


def build_chunks(pages: list[dict], product_id: str, category: str) -> list[dict]:
    """Turn extracted PDF pages into metadata-tagged chunks ready for embedding."""
    all_chunks = []

    for page in pages:
        for piece in chunk_text(page["text"]):
            all_chunks.append({
                "text": piece,
                "source_id": page["source_id"],
                "source_name": page["source_name"],
                "page": page["page"],
                "product_id": product_id,
                "category": category,
            })

    return all_chunks


def index_chunks(chunks: list[dict]) -> None:
    if not chunks:
        return
    vectors = embed_texts([c["text"] for c in chunks])
    upsert_chunks(chunks, vectors)


def retrieve_context(product_id: str, attribute: str, chunks: list[dict] | None = None, top_k: int = 5) -> list[dict]:
    """Retrieve evidence for an attribute using vector search.

    If chunks are provided, we ensure they are indexed in Qdrant for the product,
    then perform a semantic vector search.
    """
    if chunks:
        from app.ai.vector_store import get_client
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from app.config import settings

        client = get_client()
        try:
            count_res = client.count(
                collection_name=settings.qdrant_collection,
                count_filter=Filter(
                    must=[FieldCondition(key="product_id", match=MatchValue(value=product_id))]
                )
            )
            if count_res.count == 0:
                index_chunks(chunks)
        except Exception:
            index_chunks(chunks)

    query = f"{attribute} specification value"
    query_vector = embed_text(query)
    return search_chunks(query_vector, product_id=product_id, top_k=top_k)
