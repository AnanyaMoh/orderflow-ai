import numpy as np

from orderflow.intent import IntentClassifier, encode, featurize, train_model
from orderflow.schemas import INTENTS
from orderflow.synth import make_dataset, split


def test_featurize_drops_numbers_and_adds_bigrams():
    assert featurize("Cancel PO-48213 now") == ["cancel", "po", "now", "cancel_po", "po_now"]


def test_unknown_words_map_to_unk():
    assert encode("zzz qqq", {"<unk>": 0}) == [0]


def test_train_predict_and_save_roundtrip(tmp_path):
    train, val, test = split(make_dataset(600, seed=5), seed=5)
    clf, history = train_model([r["text"] for r in train], [r["intent"] for r in train],
                               [r["text"] for r in val], [r["intent"] for r in val], epochs=8, seed=5)
    assert history[-1]["val_acc"] > 0.8  # learns well above the 25% chance level

    texts = [r["text"] for r in test[:10]]
    probs = clf.predict_proba(texts)
    assert probs.shape == (10, len(INTENTS)) and np.allclose(probs.sum(1), 1, atol=1e-5)

    clf.save(tmp_path / "m.pt")
    again = IntentClassifier.load(tmp_path / "m.pt")
    assert np.allclose(again.predict_proba(texts), probs, atol=1e-6)
    label, conf = again.predict(texts[0])
    assert label in INTENTS and 0 < conf <= 1
