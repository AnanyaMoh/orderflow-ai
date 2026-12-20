"""Intent classifier: which kind of order email is this?

A small PyTorch model: unigram + bigram features -> EmbeddingBag (mean) -> MLP.
Trained from scratch on the synthetic dataset, with early stopping on validation loss.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .schemas import INTENTS

WORD_RE = re.compile(r"[a-z']+")  # words only: numbers, dates and PO codes are dropped


def featurize(text: str) -> list[str]:
    words = WORD_RE.findall(text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]:
    counts = Counter(tok for t in texts for tok in set(featurize(t)))
    vocab = {"<unk>": 0}
    for tok, c in sorted(counts.items()):  # sorted -> deterministic ids
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab[t] for t in featurize(text) if t in vocab] or [0]


def to_batch(id_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [len(x) for x in id_lists]
    offsets = torch.tensor([0] + lengths[:-1]).cumsum(0)
    flat = torch.tensor([i for x in id_lists for i in x], dtype=torch.long)
    return flat, offsets


class IntentNet(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, dim: int = 64, hidden: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(ids, offsets))


class IntentClassifier:
    def __init__(self, model: IntentNet, vocab: dict[str, int], dim: int = 64, hidden: int = 64):
        self.model, self.vocab, self.dim, self.hidden = model.eval(), vocab, dim, hidden

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        self.model.eval()
        out = []
        for s in range(0, len(texts), batch_size):
            flat, off = to_batch([encode(t, self.vocab) for t in texts[s:s + batch_size]])
            out.append(torch.softmax(self.model(flat, off), dim=-1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(INTENTS)))

    def predict(self, text: str) -> tuple[str, float]:
        probs = self.predict_proba([text])[0]
        i = int(probs.argmax())
        return INTENTS[i], float(probs[i])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "vocab": self.vocab, "labels": INTENTS,
                    "dim": self.dim, "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path: str | Path) -> "IntentClassifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = IntentNet(len(ckpt["vocab"]), len(ckpt["labels"]), ckpt["dim"], ckpt["hidden"])
        model.load_state_dict(ckpt["state"])
        return cls(model, ckpt["vocab"], ckpt["dim"], ckpt["hidden"])


def _loss_and_acc(model, X, y, loss_fn):
    model.eval()
    with torch.no_grad():
        flat, off = to_batch(X)
        logits = model(flat, off)
        target = torch.tensor(y)
        return loss_fn(logits, target).item(), (logits.argmax(1) == target).float().mean().item()


def train_model(train_texts, train_labels, val_texts, val_labels, *, epochs: int = 40,
                lr: float = 3e-3, batch_size: int = 64, seed: int = 7, patience: int = 6,
                dim: int = 64, hidden: int = 64):
    """Train and return (IntentClassifier, history). Keeps the best-validation-loss weights."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocab = build_vocab(train_texts)
    to_id = {label: i for i, label in enumerate(INTENTS)}
    X_tr = [encode(t, vocab) for t in train_texts]
    y_tr = [to_id[label] for label in train_labels]
    X_va = [encode(t, vocab) for t in val_texts]
    y_va = [to_id[label] for label in val_labels]

    model = IntentNet(len(vocab), len(INTENTS), dim, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_state, stale, history = float("inf"), None, 0, []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(X_tr)))
        rng.shuffle(order)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            flat, off = to_batch([X_tr[i] for i in idx])
            target = torch.tensor([y_tr[i] for i in idx])
            opt.zero_grad()
            loss_fn(model(flat, off), target).backward()
            opt.step()
        val_loss, val_acc = _loss_and_acc(model, X_va, y_va, loss_fn)
        history.append({"epoch": epoch, "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)})
        if val_loss < best_loss - 1e-4:
            best_loss, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return IntentClassifier(model, vocab, dim, hidden), history
