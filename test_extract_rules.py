from datetime import date

from orderflow.extract import RuleExtractor, parse_date

EMAIL = """Subject: Order

Hello,

Please find our order below.

PO number: PO-48213
- 5.000 pcs paper labels 100x50 mm
* 20 rolls of PP labels 80x120 mm
Item: pharma labels 40x25 mm | Qty: 12 boxes
Please deliver by 15/03/2027.
Originally the delivery was planned for 01/03/2027.

Best regards,
Jan Peeters
Purchasing, Van Damme Foods NV
"""


def test_extracts_all_fields():
    order = RuleExtractor().extract(EMAIL)
    assert order.customer == "Van Damme Foods NV"
    assert order.po_number == "PO-48213"
    assert order.delivery_date == date(2027, 3, 15)  # not the "originally" date
    assert [(i.description, i.quantity, i.unit) for i in order.items] == [
        ("paper labels 100x50 mm", 5000, "pcs"),       # 5.000 = five thousand (EU style)
        ("PP labels 80x120 mm", 20, "rolls"),
        ("pharma labels 40x25 mm", 12, "boxes"),
    ]


def test_sap_style_po_number():
    assert RuleExtractor().extract("Re: purchase order 4512345678, please cancel").po_number == "4512345678"


def test_missing_fields_are_none_or_empty():
    order = RuleExtractor().extract("Hello, can you call me back about the weather? Thanks, Sam")
    assert order.po_number is None and order.delivery_date is None and order.items == []


def test_date_formats_and_invalid_dates():
    assert parse_date("on March 5, 2027") == date(2027, 3, 5)
    assert parse_date("5 March 2027") == date(2027, 3, 5)
    assert parse_date("2027-03-05") == date(2027, 3, 5)
    assert parse_date("05.03.2027") == date(2027, 3, 5)
    assert parse_date("31/02/2027") is None  # not a real date
