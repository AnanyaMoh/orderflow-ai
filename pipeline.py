"""End-to-end pipeline: classify -> extract -> validate -> auto-accept or flag for review."""
from __future__ import annotations

import os
from pathlib import Path

from .extract import ExtractionError, LLMExtractor, RuleExtractor, groq_complete
from .intent import IntentClassifier
from .schemas import ProcessResult

REQUIRED_FIELDS = {
    "new_order": ["customer", "po_number", "items", "delivery_date"],
    "order_change": ["po_number", "items"],
    "cancellation": ["po_number"],
    "quote_request": ["items"],
}


class Pipeline:
    def __init__(self, classifier, llm: LLMExtractor | None = None, min_confidence: float = 0.8):
        self.classifier, self.llm, self.min_confidence = classifier, llm, min_confidence
        self.rules = RuleExtractor()

    def process(self, email: str) -> ProcessResult:
        intent, confidence = self.classifier.predict(email)
        issues: list[str] = []

        extractor = self.rules.name
        if self.llm is not None:
            try:
                order, extractor = self.llm.extract(email), self.llm.name
            except ExtractionError as err:
                order, extractor = self.rules.extract(email), "rules_fallback"
                issues.append(f"llm_extraction_failed ({err}); used rule-based fallback")
        else:
            order = self.rules.extract(email)

        if confidence < self.min_confidence:
            issues.append(f"low_intent_confidence ({confidence:.2f})")
        for field in REQUIRED_FIELDS[intent]:
            if not getattr(order, field):
                issues.append(f"missing_{field}")

        return ProcessResult(intent=intent, intent_confidence=round(confidence, 4), order=order,
                             extractor=extractor, issues=issues, needs_review=bool(issues))


def build_default_pipeline(model_path: str | Path | None = None) -> Pipeline:
    """Load the trained classifier; use the Groq LLM extractor when GROQ_API_KEY is set."""
    path = Path(model_path or os.getenv("ORDERFLOW_MODEL", "models/intent.pt"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m orderflow.train` first")
    llm = None
    if key := os.getenv("GROQ_API_KEY"):
        llm = LLMExtractor(groq_complete(key))
    return Pipeline(IntentClassifier.load(path), llm)
