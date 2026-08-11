from unittest.mock import patch

from app.validation.units import normalize_value
from app.validation.rules import validate_motor
from app.validation.confidence import calculate_completeness, calculate_confidence, decide_status
from app.ai.retriever import chunk_text, ATTRIBUTE_KEYWORDS
from app.ai.matching import product_match_score
from app.ingestion.csv_loader import load_products_csv, detect_duplicates


def test_normalize_power_watts_to_kilowatts():
    result = normalize_value("power", 5500, "watt")
    assert result["normalized_value"] == 5.5
    assert result["reason_code"] == "SUPPORTED"


def test_normalize_missing_unit_does_not_guess():
    result = normalize_value("power", 5.5, "")
    assert result["normalized_value"] is None
    assert result["reason_code"] == "UNIT_MISSING"


def test_normalize_unrecognized_unit():
    result = normalize_value("power", 5.5, "bananas")
    assert result["normalized_value"] is None
    assert result["reason_code"] == "UNIT_UNRECOGNIZED"


def test_validate_motor_flags_missing_required_fields():
    product = {"category": "Industrial Motor", "attributes": {}}
    warnings = validate_motor(product)
    assert any("power" in w for w in warnings)
    assert any("voltage" in w for w in warnings)
    assert any("frequency" in w for w in warnings)


def test_validate_motor_flags_negative_voltage():
    product = {
        "category": "Industrial Motor",
        "attributes": {
            "power": {"value": "5.5", "normalized_value": 5.5},
            "voltage": {"value": "-415", "normalized_value": -415},
            "frequency": {"value": "50", "normalized_value": 50},
        },
    }
    warnings = validate_motor(product)
    assert any("positive" in w for w in warnings)


def test_completeness_and_confidence_scores():
    attributes = {
        "power": {"value": "5.5", "confidence": 0.9},
        "voltage": {"value": "415", "confidence": 0.8},
        "frequency": {"value": None, "confidence": 0.0},
    }
    completeness = calculate_completeness(attributes, ["power", "voltage", "frequency"])
    confidence = calculate_confidence(attributes)

    assert completeness == round(2 / 3, 3)
    assert confidence == round((0.9 + 0.8 + 0.0) / 3, 3)


def test_decide_status_review_required_on_conflict():
    status = decide_status(confidence=0.99, warnings=[], conflicts=True)
    assert status == "review_required"


def test_decide_status_approved_when_clean_and_confident():
    status = decide_status(confidence=0.95, warnings=[], conflicts=False)
    assert status == "approved"


def test_chunk_text_respects_overlap():
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=900, overlap=150)
    assert len(chunks) > 1
    assert all(len(c) <= 900 for c in chunks)


def test_attribute_keywords_cover_all_motor_fields():
    expected_fields = {"power", "voltage", "frequency", "speed", "protection_rating"}
    assert expected_fields.issubset(ATTRIBUTE_KEYWORDS.keys())


def test_product_match_score_identical_names():
    assert product_match_score("AC Motor X100", "AC Motor X100") == 1.0


def test_product_match_score_different_names():
    assert product_match_score("AC Motor X100", "Totally Different Product") < 0.6


def test_load_products_csv_and_detect_duplicates(tmp_path):
    csv_content = (
        "product_id,product_name,brand,category,description\n"
        "MTR001,Motor A,Demo,Industrial Motor,desc\n"
        "MTR002,Motor A,Demo,Industrial Motor,desc\n"
    )
    csv_path = tmp_path / "products.csv"
    csv_path.write_text(csv_content)

    records = load_products_csv(str(csv_path))
    assert len(records) == 2

    duplicates = detect_duplicates(records)
    assert duplicates == [("MTR001", "MTR002")]


# ---------------------------------------------------------------------------
# Extractor tests: the LLM call itself is mocked (no live credentials in
# this environment), but everything around it — prompt construction, JSON
# parsing, the correction retry, evidence-object construction, and the
# "never fabricate on failure" fallback — is exercised for real.
# ---------------------------------------------------------------------------

from app.ai.extractor import extract_attribute, _parse_json, _strip_json_fences


def test_strip_json_fences():
    fenced = "```json\n{\"a\": 1}\n```"
    assert _strip_json_fences(fenced) == '{"a": 1}'


def test_parse_json_valid():
    assert _parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_invalid_returns_none():
    assert _parse_json("not json at all") is None


def test_extract_attribute_no_evidence_returns_missing_without_calling_llm():
    with patch("app.ai.extractor._call_llm") as mock_call:
        result = extract_attribute("Motor X100", "power", [])
        mock_call.assert_not_called()
    assert result.reason_code == "MISSING"
    assert result.confidence == 0.0


def test_extract_attribute_parses_valid_llm_response():
    fake_response = (
        '{"value": "5.5", "normalized_value": "5.5", "unit": "kW", '
        '"confidence": 0.95, "source_id": "catalog", "page": 2, '
        '"quote": "Rated output power: 5.5 kW", "reason_code": "SUPPORTED", "conflict": false}'
    )
    evidence_chunks = [{"text": "Rated output power: 5.5 kW", "source_id": "catalog",
                         "source_name": "catalog.pdf", "page": 2}]

    with patch("app.ai.extractor._call_llm", return_value=fake_response) as mock_call:
        result = extract_attribute("Motor X100", "power", evidence_chunks)
        assert mock_call.call_count == 1

    assert result.value == "5.5"
    assert result.unit == "kW"
    assert result.confidence == 0.95
    assert result.evidence[0].quote == "Rated output power: 5.5 kW"


def test_extract_attribute_retries_once_on_invalid_json_then_succeeds():
    valid = (
        '{"value": "415", "normalized_value": "415", "unit": "V", '
        '"confidence": 0.9, "source_id": "catalog", "page": 2, '
        '"quote": "415 V", "reason_code": "SUPPORTED", "conflict": false}'
    )
    evidence_chunks = [{"text": "415 V", "source_id": "catalog", "source_name": "catalog.pdf", "page": 2}]

    with patch("app.ai.extractor._call_llm", side_effect=["not valid json", valid]) as mock_call:
        result = extract_attribute("Motor X100", "voltage", evidence_chunks)
        assert mock_call.call_count == 2  # one bad attempt + one correction retry

    assert result.value == "415"


def test_extract_attribute_never_fabricates_after_failed_retry():
    evidence_chunks = [{"text": "415 V", "source_id": "catalog", "source_name": "catalog.pdf", "page": 2}]

    with patch("app.ai.extractor._call_llm", side_effect=["garbage", "still garbage"]) as mock_call:
        result = extract_attribute("Motor X100", "voltage", evidence_chunks)
        assert mock_call.call_count == 2

    assert result.reason_code == "EXTRACTION_FAILED"
    assert result.value is None
    assert result.confidence == 0.0
