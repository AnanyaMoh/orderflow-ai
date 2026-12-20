import pytest
from fastapi.testclient import TestClient

from orderflow.api import create_app
from orderflow.extract import ExtractionError
from orderflow.pipeline import Pipeline

NEW_ORDER = """Subject: Order

Please find our order below.
PO number: PO-48213
- 500 pcs paper labels 100x50 mm
Please deliver by 2027-03-15.

Regards,
Jan Peeters
Purchasing, Van Damme Foods NV
"""


class StubClassifier:
    def __init__(self, intent, confidence=0.99):
        self.intent, self.confidence = intent, confidence

    def predict(self, text):
        return self.intent, self.confidence


class FailingLLM:
    name = "llm"

    def extract(self, email):
        raise ExtractionError("boom")


def test_complete_order_is_auto_accepted():
    res = Pipeline(StubClassifier("new_order")).process(NEW_ORDER)
    assert not res.needs_review and res.issues == [] and res.extractor == "rules"


def test_missing_required_fields_are_flagged():
    res = Pipeline(StubClassifier("new_order")).process("Subject: x\n\nPlease order some labels for us soon.")
    assert res.needs_review
    assert {"missing_po_number", "missing_items", "missing_delivery_date"} <= set(res.issues)


def test_cancellation_only_needs_a_po_number():
    assert not Pipeline(StubClassifier("cancellation")).process(NEW_ORDER).needs_review


def test_low_confidence_is_flagged():
    res = Pipeline(StubClassifier("new_order", 0.55)).process(NEW_ORDER)
    assert res.needs_review and any("low_intent_confidence" in i for i in res.issues)


def test_llm_failure_falls_back_to_rules_and_flags():
    res = Pipeline(StubClassifier("new_order"), llm=FailingLLM()).process(NEW_ORDER)
    assert res.extractor == "rules_fallback" and res.order.po_number == "PO-48213"
    assert res.needs_review and any("llm_extraction_failed" in i for i in res.issues)


@pytest.fixture
def client():
    return TestClient(create_app(Pipeline(StubClassifier("new_order"))))


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_process_endpoint(client):
    body = client.post("/process", json={"email": NEW_ORDER}).json()
    assert body["intent"] == "new_order" and body["order"]["po_number"] == "PO-48213"
    assert body["order"]["items"][0]["quantity"] == 500 and body["needs_review"] is False


def test_process_rejects_too_short_email(client):
    assert client.post("/process", json={"email": "hi"}).status_code == 422


def test_missing_model_gives_503(monkeypatch, tmp_path):
    monkeypatch.setenv("ORDERFLOW_MODEL", str(tmp_path / "nope.pt"))
    assert TestClient(create_app()).post("/process", json={"email": NEW_ORDER}).status_code == 503
