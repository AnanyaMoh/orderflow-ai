"""Data contracts shared by the classifier, the extractors, the API and the UI."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

INTENTS = ["new_order", "order_change", "cancellation", "quote_request"]
Unit = Literal["rolls", "pcs", "boxes"]


class LineItem(BaseModel):
    description: str = Field(min_length=3)
    quantity: int = Field(gt=0)
    unit: Unit


class Order(BaseModel):
    customer: str | None = None
    po_number: str | None = None
    delivery_date: date | None = None
    items: list[LineItem] = Field(default_factory=list)


class ProcessResult(BaseModel):
    intent: str
    intent_confidence: float
    order: Order
    extractor: str  # "rules" | "llm" | "rules_fallback"
    issues: list[str]
    needs_review: bool
