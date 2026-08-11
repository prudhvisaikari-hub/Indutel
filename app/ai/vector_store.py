from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import uuid

from app.config import settings

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url) if settings.qdrant_url != ":memory:" \
            else QdrantClient(":memory:")

        collections = [c.name for c in _client.get_collections().collections]
        if settings.qdrant_collection not in collections:
            _client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=settings.embedding_dim,
                    distance=Distance.COSINE
                )
            )
    return _client


def upsert_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    client = get_client()
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)


def search_chunks(query_vector: list[float], product_id: str | None = None, top_k: int = 5) -> list[dict]:
    client = get_client()

    query_filter = None
    if product_id:
        query_filter = Filter(
            must=[FieldCondition(key="product_id", match=MatchValue(value=product_id))]
        )

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k
    )

    return [point.payload for point in response.points]
