import json

import pytest
import requests

from orderflow.extract import ExtractionError, LLMExtractor, groq_complete

VALID = {"customer": "Acme NV", "po_number": "PO-12345", "delivery_date": "2027-03-15",
         "items": [{"description": "paper labels 100x50 mm", "quantity": 500, "unit": "pcs"}]}


def scripted(*replies):
    calls = []

    def complete(messages):
        calls.append(messages)
        return replies[min(len(calls) - 1, len(replies) - 1)]

    complete.calls = calls
    return complete


def test_valid_json_is_parsed():
    order = LLMExtractor(scripted(json.dumps(VALID))).extract("email")
    assert order.po_number == "PO-12345" and order.items[0].quantity == 500


def test_code_fences_are_stripped():
    assert LLMExtractor(scripted("```json\n" + json.dumps(VALID) + "\n```")).extract("e").customer == "Acme NV"


def test_retries_with_error_feedback_then_succeeds():
    complete = scripted("not json at all", json.dumps(VALID))
    order = LLMExtractor(complete).extract("email")
    assert order.customer == "Acme NV" and len(complete.calls) == 2
    assert "invalid" in complete.calls[1][-1]["content"]  # the error was fed back to the model


@pytest.mark.parametrize("bad_item", [
    {"description": "paper labels", "quantity": 0, "unit": "pcs"},       # quantity must be > 0
    {"description": "paper labels", "quantity": 5, "unit": "kilos"},     # unit not allowed
])
def test_schema_violations_are_rejected(bad_item):
    bad = {**VALID, "items": [bad_item]}
    with pytest.raises(ExtractionError):
        LLMExtractor(scripted(json.dumps(bad)), max_attempts=2).extract("email")


def test_gives_up_after_max_attempts():
    complete = scripted("nope")
    with pytest.raises(ExtractionError):
        LLMExtractor(complete, max_attempts=3).extract("email")
    assert len(complete.calls) == 3


def test_http_client_retries_then_raises(monkeypatch):
    attempts, sleeps = [], []

    def boom(*a, **k):
        attempts.append(1)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(ExtractionError):
        groq_complete("key", retries=3, sleep=sleeps.append)([{"role": "user", "content": "x"}])
    assert len(attempts) == 3 and sleeps == [1, 2]  # exponential backoff between attempts
