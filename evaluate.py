"""Evaluate on the held-out test split.

    python -m orderflow.evaluate             # intent + extraction + end-to-end, offline
    python -m orderflow.evaluate --llm 50    # also score the Groq LLM extractor on 50 emails
                                             # (needs GROQ_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .extract import ExtractionError, LLMExtractor, RuleExtractor, groq_complete
from .intent import IntentClassifier
from .pipeline import REQUIRED_FIELDS, Pipeline
from .schemas import INTENTS, Order
from .synth import read_jsonl


def item_key(items) -> list[tuple]:
    return sorted((i["description"].lower(), i["quantity"], i["unit"]) if isinstance(i, dict)
                  else (i.description.lower(), i.quantity, i.unit) for i in items)


def field_matches(pred: Order, truth: dict) -> dict[str, bool]:
    return {
        "customer": (pred.customer or "").casefold() == (truth["customer"] or "").casefold(),
        "po_number": pred.po_number == truth["po_number"],
        "delivery_date": (pred.delivery_date.isoformat() if pred.delivery_date else None) == truth["delivery_date"],
        "items": item_key(pred.items) == item_key(truth["items"]),
    }


def score_extractor(extract, records) -> dict:
    per_field = {k: [] for k in ["customer", "po_number", "delivery_date", "items"]}
    all_ok = []
    for r in records:
        try:
            m = field_matches(extract(r["text"]), r["truth"])
        except ExtractionError:
            m = {k: False for k in per_field}
        for k, v in m.items():
            per_field[k].append(v)
        all_ok.append(all(m.values()))
    out = {k: round(float(np.mean(v)), 4) for k, v in per_field.items()}
    out["all_fields_correct"] = round(float(np.mean(all_ok)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="models/intent.pt")
    ap.add_argument("--llm", type=int, default=0, help="score the LLM extractor on N test emails")
    args = ap.parse_args()

    train, test = read_jsonl(f"{args.data_dir}/train.jsonl"), read_jsonl(f"{args.data_dir}/test.jsonl")
    clf = IntentClassifier.load(args.model)
    y_true = [r["intent"] for r in test]
    texts = [r["text"] for r in test]

    # --- intent: PyTorch model vs. TF-IDF + logistic regression baseline
    pred = [INTENTS[i] for i in clf.predict_proba(texts).argmax(1)]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    base = LogisticRegression(max_iter=1000).fit(tfidf.fit_transform([r["text"] for r in train]),
                                                 [r["intent"] for r in train])
    base_pred = base.predict(tfidf.transform(texts))
    intent = {
        "pytorch": {"accuracy": round(accuracy_score(y_true, pred), 4),
                    "macro_f1": round(f1_score(y_true, pred, average="macro"), 4)},
        "tfidf_logreg_baseline": {"accuracy": round(accuracy_score(y_true, base_pred), 4),
                                  "macro_f1": round(f1_score(y_true, base_pred, average="macro"), 4)},
        "confusion_matrix": {"labels": INTENTS,
                             "matrix": confusion_matrix(y_true, pred, labels=INTENTS).tolist()},
    }
    print(classification_report(y_true, pred, digits=3))

    # --- extraction (rule-based, offline)
    extraction = {"rules": score_extractor(RuleExtractor().extract, test)}

    # --- end to end: how many emails would be auto-accepted, and how often are they right?
    # "Right" = intent correct and every field the pipeline requires for that intent matches.
    pipe = Pipeline(clf)
    auto_ok, auto_n, errors, errors_flagged = 0, 0, 0, 0
    for r in test:
        res = pipe.process(r["text"])
        fields = field_matches(res.order, r["truth"])
        correct = res.intent == r["intent"] and all(fields[f] for f in REQUIRED_FIELDS[r["intent"]])
        if res.intent != r["intent"]:
            errors += 1
            errors_flagged += res.needs_review
        if not res.needs_review:
            auto_n += 1
            auto_ok += correct
    end_to_end = {"auto_accept_rate": round(auto_n / len(test), 4),
                  "auto_accept_accuracy": round(auto_ok / auto_n, 4) if auto_n else None,
                  "sent_to_review": len(test) - auto_n,
                  "intent_errors": errors, "intent_errors_sent_to_review": errors_flagged}

    report = {"test_emails": len(test), "intent": intent, "extraction": extraction,
              "end_to_end": end_to_end}

    if args.llm:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise SystemExit("set GROQ_API_KEY to score the LLM extractor")
        llm = LLMExtractor(groq_complete(key))
        report["extraction"][f"llm_first_{args.llm}"] = score_extractor(llm.extract, test[:args.llm])

    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
