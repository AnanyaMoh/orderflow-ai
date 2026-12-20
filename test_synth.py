from orderflow.schemas import INTENTS
from orderflow.synth import make_dataset, split


def test_dataset_is_reproducible():
    assert make_dataset(40, seed=1) == make_dataset(40, seed=1)
    assert make_dataset(40, seed=1) != make_dataset(40, seed=2)


def test_all_intents_present_and_truth_is_consistent():
    records = make_dataset(80, seed=3)
    assert {r["intent"] for r in records} == set(INTENTS)
    for r in records:
        t = r["truth"]
        if r["intent"] == "cancellation":
            assert t["po_number"] and t["items"] == []
        if r["intent"] == "quote_request":
            assert t["po_number"] is None and t["items"]
        if r["intent"] in ("new_order", "order_change"):
            assert t["po_number"] and t["items"]


def test_split_has_no_overlap():
    train, val, test = split(make_dataset(200, seed=4), seed=4)
    ids = [r["id"] for r in train + val + test]
    assert len(ids) == len(set(ids)) == 200
