import os
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from app.main import app
from app.db.database import Base, get_db
from app.db import models  # noqa: F401 registers ORM tables on Base.metadata


@pytest.fixture()
def client(tmp_path):
    """Fresh app + fresh SQLite DB per test, via dependency override —
    no monkeypatching of module-level singletons required."""
    db_path = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def _upload_and_ingest(client, csv_path):
    with open(csv_path, "rb") as f:
        upload = client.post("/documents/upload", files={"file": (os.path.basename(csv_path), f, "text/csv")})
    assert upload.status_code == 200

    ingest = client.post("/products/ingest", params={"filename": os.path.basename(csv_path)})
    assert ingest.status_code == 200
    return ingest.json()


def test_health(client):
    assert client.get("/health").json() == {"status": "healthy"}


def test_ingest_and_list(client):
    result = _upload_and_ingest(client, "data/raw/products.csv")
    assert result["count"] == 3

    listed = client.get("/products").json()
    assert listed["count"] == 3


def test_validate_flags_missing_required_fields(client):
    _upload_and_ingest(client, "data/raw/products.csv")
    result = client.post("/products/MTR001/validate").json()
    assert result["validation_status"] == "review_required"
    assert any("power" in w for w in result["warnings"])


def test_unknown_product_returns_404(client):
    assert client.get("/products/DOES_NOT_EXIST").status_code == 404
    assert client.post("/products/DOES_NOT_EXIST/validate").status_code == 404


def test_approve_and_reject_flow(client):
    _upload_and_ingest(client, "data/raw/products.csv")

    approved = client.post("/products/MTR001/approve").json()
    assert approved["validation_status"] == "approved"

    rejected = client.post("/products/MTR002/reject", params={"reason": "bad data"}).json()
    assert rejected["validation_status"] == "rejected"


def test_export_json_and_csv(client):
    _upload_and_ingest(client, "data/raw/products.csv")

    json_export = client.get("/exports/json")
    assert json_export.status_code == 200
    assert os.path.exists(json_export.json()["path"])

    csv_export = client.get("/exports/csv")
    assert csv_export.status_code == 200
    assert os.path.exists(csv_export.json()["path"])


def test_export_rejects_bad_format(client):
    assert client.get("/exports/xml").status_code == 400


def test_data_persists_across_fresh_client_same_db(tmp_path):
    """Two independent TestClients pointed at the same SQLite file — proves
    data survives a process restart, which the in-memory dict version couldn't."""
    db_path = tmp_path / "persist_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as first_client:
            _upload_and_ingest(first_client, "data/raw/products.csv")

        # Second, independent client instance — same DB file
        with TestClient(app) as second_client:
            listed = second_client.get("/products").json()
            assert listed["count"] == 3
    finally:
        app.dependency_overrides.clear()


def test_match_endpoint_separates_matched_and_unmatched(client):
    source = [
        {"product_id": "A", "product_name": "AC Motor X100", "brand": "Demo"},
        {"product_id": "B", "product_name": "Totally Unrelated Thing", "brand": "Nobody"},
    ]
    candidates = [{"product_name": "AC Motor X100", "brand": "Demo"}]

    response = client.post("/products/match", json={"source_products": source, "candidate_documents": candidates})
    assert response.status_code == 200
    body = response.json()
    assert len(body["matched"]) == 1
    assert len(body["unmatched"]) == 1
    assert body["matched"][0]["product"]["product_id"] == "A"
