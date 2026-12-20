"""Generate the synthetic dataset, split it, train the intent classifier and save it.

    python -m orderflow.train                # defaults: 3000 emails, seed 7
"""
from __future__ import annotations

import argparse
import time

from .intent import train_model
from .synth import make_dataset, split, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3000, help="number of synthetic emails")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="models/intent.pt")
    args = ap.parse_args()

    train, val, test = split(make_dataset(args.n, args.seed), args.seed)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        write_jsonl(f"{args.data_dir}/{name}.jsonl", part)
    print(f"emails: train={len(train)} val={len(val)} test={len(test)}")

    t0 = time.time()
    clf, history = train_model([r["text"] for r in train], [r["intent"] for r in train],
                               [r["text"] for r in val], [r["intent"] for r in val], seed=args.seed)
    best = min(history, key=lambda h: h["val_loss"])
    print(f"trained {len(history)} epochs in {time.time() - t0:.1f}s | vocab={len(clf.vocab)} | "
          f"best epoch {best['epoch']}: val_loss={best['val_loss']} val_acc={best['val_acc']}")
    clf.save(args.model)
    print(f"saved {args.model}")


if __name__ == "__main__":
    main()
