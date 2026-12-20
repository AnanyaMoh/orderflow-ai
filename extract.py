"""Structured extraction: turn an email into an Order.

Two extractors share one output schema:
  * RuleExtractor  - deterministic regexes; works offline, used as baseline and fallback.
  * LLMExtractor   - asks an LLM for JSON, validates it against the Order schema and
                     retries with the validation error fed back; raises ExtractionError
                     when it cannot get valid output.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Callable

import requests
from pydantic import ValidationError

from .schemas import LineItem, Order

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}


class ExtractionError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- rules
def _month(name: str) -> int | None:
    return MONTHS.get(name.lower())


def parse_date(text: str) -> date | None:
    """First date in `text`. Numeric dates are read day-first (15/03/2027 = 15 March)."""
    found: list[tuple[int, date]] = []

    def add(match: re.Match, y: int, m: int | None, d: int) -> None:
        try:
            if m:
                found.append((match.start(), date(y, m, d)))
        except ValueError:
            pass

    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        add(m, int(m[1]), int(m[2]), int(m[3]))
    for m in re.finditer(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", text):
        add(m, int(m[3]), int(m[2]), int(m[1]))
    for m in re.finditer(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\b", text):
        add(m, int(m[3]), _month(m[2]), int(m[1]))
    for m in re.finditer(r"\b([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})\b", text):
        add(m, int(m[3]), _month(m[1]), int(m[2]))
    return min(found, key=lambda x: x[0])[1] if found else None


PO_PATTERNS = [re.compile(r"\b(PO[-/][A-Z0-9/\-]*\d)\b"), re.compile(r"\b(45\d{8})\b")]
COMPANY_RE = re.compile(
    r"((?:[A-Z][\w&'\-]*\s)+(?:NV|BV|GmbH|AB|SpA|SAS|Ltd|Sp\. z o\.o\.))")
UNIT = r"(?P<unit>rolls|pcs|boxes)"
QTY = r"(?P<qty>\d[\d.,]*)"
BULLET = r"^\s*(?:[-*\u2022]\s*)?"
ITEM_RES = [
    re.compile(BULLET + QTY + r"\s+" + UNIT + r"\s+(?:of\s+)?(?P<desc>.+?)\s*[.;]?\s*$", re.I),
    re.compile(BULLET + r"Item:\s*(?P<desc>.+?)\s*\|\s*Qty:\s*" + QTY + r"\s+" + UNIT + r"\s*[.;]?\s*$", re.I),
]
DELIVERY_KEYS = re.compile(r"deliver|on site|ship", re.I)
OLD_DATE_KEYS = re.compile(r"original|previous|instead of|was planned", re.I)


class RuleExtractor:
    name = "rules"

    def extract(self, email: str) -> Order:
        lines = email.splitlines()
        return Order(customer=self._customer(email), po_number=self._po(email),
                     delivery_date=self._delivery(lines), items=self._items(lines))

    @staticmethod
    def _po(text: str) -> str | None:
        for pattern in PO_PATTERNS:
            if m := pattern.search(text):
                return m.group(1)
        return None

    @staticmethod
    def _customer(text: str) -> str | None:
        matches = COMPANY_RE.findall(text)
        return matches[-1].strip() if matches else None  # signature sits at the bottom

    @staticmethod
    def _delivery(lines: list[str]) -> date | None:
        for line in lines:
            if DELIVERY_KEYS.search(line) and not OLD_DATE_KEYS.search(line):
                if d := parse_date(line):
                    return d
        return None

    @staticmethod
    def _items(lines: list[str]) -> list[LineItem]:
        items = []
        for line in lines:
            for pattern in ITEM_RES:
                if m := pattern.match(line):
                    qty = int(re.sub(r"[.,]", "", m["qty"]))
                    try:
                        items.append(LineItem(description=m["desc"].strip(), quantity=qty,
                                              unit=m["unit"].lower()))
                    except ValidationError:
                        pass
                    break
        return items


# ------------------------------------------------------------------------------- LLM
SYSTEM_PROMPT = (
    "You extract purchase-order data from customer emails sent to a manufacturer of "
    "self-adhesive labels. Reply with ONE JSON object and nothing else, with keys: "
    'customer (string or null), po_number (string or null), delivery_date ("YYYY-MM-DD" or null), '
    'items (list of {"description": string, "quantity": integer, "unit": "rolls" | "pcs" | "boxes"}). '
    "Use null or [] when a value is absent; never guess. Numeric dates are day-first "
    "(15/03/2027 is 15 March 2027). If both an original and a new delivery date appear, "
    "return the new one. Quantities like 5.000 or 5,000 are five thousand."
)

Complete = Callable[[list[dict]], str]


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    return raw


class LLMExtractor:
    name = "llm"

    def __init__(self, complete: Complete, max_attempts: int = 3):
        self.complete, self.max_attempts = complete, max_attempts

    def extract(self, email: str) -> Order:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": email}]
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            raw = self.complete(messages)
            try:
                return Order.model_validate(json.loads(_strip_fences(raw)))
            except (json.JSONDecodeError, ValidationError) as err:
                last_error = err
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That reply was invalid: {err}. "
                                                "Return only the corrected JSON object."},
                ]
        raise ExtractionError(f"no valid JSON after {self.max_attempts} attempts: {last_error}")


def groq_complete(api_key: str, model: str = "llama-3.3-70b-versatile", timeout: float = 20.0,
                  retries: int = 3, sleep: Callable[[float], None] = time.sleep) -> Complete:
    """Chat-completion function for Groq's OpenAI-compatible API (timeouts + backoff retries)."""
    url = "https://api.groq.com/openai/v1/chat/completions"

    def complete(messages: list[dict]) -> str:
        payload = {"model": model, "messages": messages, "temperature": 0,
                   "response_format": {"type": "json_object"}}
        for attempt in range(retries):
            try:
                resp = requests.post(url, json=payload, timeout=timeout,
                                     headers={"Authorization": f"Bearer {api_key}"})
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except (requests.RequestException, KeyError, ValueError) as err:
                if attempt == retries - 1:
                    raise ExtractionError(f"LLM request failed: {err}") from err
                sleep(2 ** attempt)
        raise ExtractionError("unreachable")

    return complete
