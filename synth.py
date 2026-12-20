"""Synthetic customer emails for a self-adhesive label manufacturer.

Real order emails are private, so this module generates stand-ins with:
  * four intents (new order, order change, cancellation, quote request),
  * varied phrasing, PO-number, date and quantity formats,
  * signature / disclaimer noise,
  * "confuser" sentences that sound like a different intent.

Everything is seeded, so datasets are reproducible.
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

from .schemas import INTENTS

COMPANIES = [
    "Van Damme Foods NV", "Nordic Beverage AB", "Atlas Cosmetics GmbH",
    "Bianchi Pharma SpA", "Lumiere Organics SAS", "Hartmann Chemie GmbH",
    "Janssens Drinks BV", "Brightwater Ltd", "Kowalski Packaging Sp. z o.o.",
    "Verhoeven Wines NV",
    # deliberately without a legal suffix: harder for rule-based extraction
    "Brouwerij De Linde", "Maison Delacroix", "Sunrise Naturals",
]
PEOPLE = ["Jan Peeters", "Sofie Claes", "Marco Bianchi", "Anna Kowalska",
          "Lars Nilsson", "Eva Hartmann", "Tom Willems", "Claire Dubois"]
ROLES = ["Purchasing", "Purchasing Manager", "Supply Chain", "Procurement", "Buyer"]
PRODUCTS = [
    "paper labels 100x50 mm", "PP labels 80x120 mm", "thermal transfer labels 76x51 mm",
    "wine bottle labels 90x70 mm", "freezer-grade labels 60x40 mm",
    "pharma labels 40x25 mm", "shrink sleeves 60x140 mm", "adhesive roll labels 105x148 mm",
]
UNITS = ["rolls", "pcs", "boxes"]

GREETINGS = ["Dear Sir or Madam", "Hello", "Hi team", "Good morning", "Dear colleagues"]
CLOSINGS = ["Best regards", "Kind regards", "Many thanks", "With best wishes", "Regards"]
DISCLAIMER = ("This e-mail may contain confidential information. If you are not the "
              "intended recipient, please delete it and notify the sender.")

OPENERS = {
    "new_order": [
        "Please find our order below.",
        "We would like to place the following order.",
        "Kindly confirm and process this new purchase order.",
        "Please produce and ship the following labels.",
        "Following our recent quote, we are happy to confirm the order below.",
        "We herewith order the following:",
    ],
    "order_change": [
        "We need to change our existing order.",
        "Please update the quantities on the order below.",
        "Could you amend the order? The new quantities are as follows.",
        "There is a change to the order we placed last week.",
        "Instead of the original quantities, please produce the following.",
        "This is not a new order, only an amendment.",
    ],
    "cancellation": [
        "Please cancel the order mentioned below.",
        "We have to cancel the following purchase order, sorry for the inconvenience.",
        "Our production plan changed, so we need to withdraw this order.",
        "Kindly stop production of this order and confirm the cancellation.",
        "Unfortunately we no longer need the goods of the order below.",
    ],
    "quote_request": [
        "Could you send us a quotation for the following items?",
        "We would like to receive a price offer for these labels.",
        "Please quote your best price and lead time for:",
        "We are evaluating suppliers and need a quote for the items below.",
        "Can you let us know the price for the following?",
    ],
}
# Terse openers that say nothing about the intent: the model must rely on structure
# (is there a PO number? line items?) and on the rest of the email.
NEUTRAL_OPENERS = [
    "Please see the details below.", "See below.", "Details below:",
    "As discussed by phone:", "Following up on our call:",
]
NEUTRAL_RATE = 0.3

# Sentences that sound like another intent, to keep the classifier honest.
CONFUSERS = {
    "new_order": [
        "Please confirm the date, as the last order was delayed.",
        "If the artwork changed since last time, tell us.",
        "We might have to cancel if the date cannot be met.",
        "This replaces the earlier quote, please change nothing else.",
        "Please cancel the old artwork file, the new one is attached.",
    ],
    "order_change": [
        "Please do not cancel the order, we only need to change it.",
        "Maybe send us a new order confirmation afterwards.",
        "Treat this as a new order if the change is not possible.",
        "Please cancel the old quantities and use these.",
    ],
    "cancellation": [
        "We may place a new order later this year.",
        "Could you send a quote for next year's volumes?",
        "Please do not change anything else on our account.",
    ],
    "quote_request": [
        "If the price works, we will place the order right away.",
        "We might change the quantities after your quote.",
        "Please treat this as a new order once you confirm the price.",
        "We will cancel our current supplier if the price is right.",
    ],
}
# Reference/delivery lines are shared across intents, so they don't give the label away.
PO_LINES = ["PO number: {po}", "Purchase order {po}", "Our reference: {po}", "Order no. {po}",
            "Regarding {po}", "Re: purchase order {po}"]
SHARED_DELIVERY = ["Requested delivery date: {d}", "Please deliver by {d}.",
                   "We need the goods on site on {d}.", "Delivery required: {d}"]
DELIVERY_LINES = {
    "new_order": SHARED_DELIVERY,
    "order_change": SHARED_DELIVERY + ["New delivery date: {d}", "Please deliver on {d} instead."],
    "quote_request": SHARED_DELIVERY + ["We would need delivery by {d}.", "Target delivery: {d}"],
}
SUBJECTS_GENERIC = ["Labels", "Question", "Hello", "Order", "Re: previous email", "Request"]
SUBJECTS = {
    "new_order": ["New order", "Purchase order {po}"],
    "order_change": ["Order change", "Amendment {po}"],
    "cancellation": ["Cancellation {po}", "Order cancelled"],
    "quote_request": ["Quotation request", "Price request"],
}


def make_po(rng: random.Random) -> str:
    kind = rng.choice(["dash", "sap", "slash"])
    if kind == "dash":
        return f"PO-{rng.randint(10000, 99999)}"
    if kind == "sap":
        return f"45{rng.randint(0, 99_999_999):08d}"
    return f"PO/2027/{rng.randint(1, 9999):04d}"


def random_date(rng: random.Random) -> date:
    return date(2027, 1, 11) + timedelta(days=rng.randint(0, 260))


def format_date(rng: random.Random, d: date) -> str:
    fmt = rng.choice(["%d %B %Y", "%B %d, %Y", "%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y"])
    return d.strftime(fmt)


def format_qty(rng: random.Random, n: int) -> str:
    if n < 1000:
        return str(n)
    style = rng.choice(["plain", "comma", "dot"])
    if style == "plain":
        return str(n)
    return f"{n:,}".replace(",", "," if style == "comma" else ".")


def make_item(rng: random.Random, desc: str) -> dict:
    unit = rng.choice(UNITS)
    if unit == "pcs":
        qty = rng.choice(range(500, 50_001, 500))
    elif unit == "rolls":
        qty = rng.randint(5, 200)
    else:
        qty = rng.randint(2, 40)
    return {"description": desc, "quantity": qty, "unit": unit}


def item_line(rng: random.Random, item: dict, bullet: str) -> str:
    q = format_qty(rng, item["quantity"])
    style = rng.randint(0, 2)
    if style == 0:
        return f"{bullet}{q} {item['unit']} {item['description']}"
    if style == 1:
        return f"{bullet}{q} {item['unit']} of {item['description']}"
    return f"{bullet}Item: {item['description']} | Qty: {q} {item['unit']}"


def build_email(rng: random.Random, intent: str, idx: int) -> dict:
    company, person, role = rng.choice(COMPANIES), rng.choice(PEOPLE), rng.choice(ROLES)
    po = make_po(rng)
    bullet = rng.choice(["- ", "* ", "\u2022 ", ""])

    items: list[dict] = []
    delivery: date | None = None
    old_delivery: date | None = None
    if intent == "new_order":
        items = [make_item(rng, p) for p in rng.sample(PRODUCTS, rng.randint(1, 4))]
        delivery = random_date(rng) if rng.random() < 0.9 else None
    elif intent == "order_change":
        items = [make_item(rng, p) for p in rng.sample(PRODUCTS, rng.randint(1, 3))]
        if rng.random() < 0.6:
            delivery = random_date(rng)
            if rng.random() < 0.5:
                old_delivery = delivery - timedelta(days=rng.randint(5, 30))
    elif intent == "quote_request":
        items = [make_item(rng, p) for p in rng.sample(PRODUCTS, rng.randint(1, 4))]
        delivery = random_date(rng) if rng.random() < 0.4 else None

    has_po = intent != "quote_request"
    opener = (rng.choice(NEUTRAL_OPENERS) if rng.random() < NEUTRAL_RATE
              else rng.choice(OPENERS[intent]))
    lines = [f"{rng.choice(GREETINGS)},", "", opener]
    if rng.random() < 0.4:
        lines.append(rng.choice(CONFUSERS[intent]))
    lines.append("")
    if has_po:
        lines.append(rng.choice(PO_LINES).format(po=po))
    lines += [item_line(rng, it, bullet) for it in items]
    if delivery:
        lines.append(rng.choice(DELIVERY_LINES[intent]).format(d=format_date(rng, delivery)))
    if old_delivery:
        lines.append(f"Originally the delivery was planned for {format_date(rng, old_delivery)}.")
    lines += ["", f"{rng.choice(CLOSINGS)},", person, f"{role}, {company}"]
    if rng.random() < 0.5:
        lines.append(f"Tel. +32 {rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)}")
    if rng.random() < 0.3:
        lines += ["", DISCLAIMER]

    subject = (rng.choice(SUBJECTS_GENERIC) if rng.random() < 0.5
               else rng.choice(SUBJECTS[intent]).format(po=po))
    return {
        "id": f"E{idx:05d}",
        "text": f"Subject: {subject}\n\n" + "\n".join(lines),
        "intent": intent,
        "truth": {
            "customer": company,
            "po_number": po if has_po else None,
            "delivery_date": delivery.isoformat() if delivery else None,
            "items": items,
        },
    }


def make_dataset(n: int = 3000, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records = [build_email(rng, INTENTS[i % len(INTENTS)], i) for i in range(n)]
    rng.shuffle(records)
    return records


def split(records: list[dict], seed: int = 7, val: float = 0.15, test: float = 0.15):
    recs = records[:]
    random.Random(seed).shuffle(recs)
    n_val, n_test = int(len(recs) * val), int(len(recs) * test)
    return recs[n_val + n_test:], recs[:n_val], recs[n_val:n_val + n_test]


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
