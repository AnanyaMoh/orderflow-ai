# OrderFlow AI

Triage and structured extraction for customer order emails, built around the kind of workflow an ERP system for
label and packaging manufacturers has to automate: *is this a new order, a change, a cancellation or a quote
request, and what exactly does it say?*

A PyTorch classifier decides the intent. An extractor (rule-based offline, or an LLM with schema validation and
retries) pulls out customer, PO number, delivery date and line items. A validation layer then either
auto-accepts the email or sends it to a human with the reasons.

```
email ──► intent classifier (PyTorch) ──┐
                                        ├─► validation ──► auto-accept
email ──► extractor (LLM │ rules) ──────┘   (required fields per intent,      or
           └─ schema check + retry          confidence threshold)          needs review + reasons
```

## Results (held-out test split, 450 synthetic emails)

| Stage | Result |
|---|---|
| Intent, PyTorch model | accuracy **98.2%**, macro-F1 0.982 |
| Intent, TF-IDF + logistic regression baseline | accuracy 97.6%, macro-F1 0.976 |
| Extraction, rule-based | PO number 100%, delivery date 100%, line items 100%, customer 79.8% |
| End to end (confidence threshold 0.8) | **90.2%** auto-accepted, **99.0%** of those correct; 44 emails sent to review |

Reproduce with `python -m orderflow.train && python -m orderflow.evaluate`. Seeds are fixed; tiny differences
across machines are possible.

**How to read these numbers**

- The data is synthetic (see `orderflow/synth.py`). Real order emails are private, so the generator produces
  four intents with varied phrasing, PO/date/quantity formats, signature and disclaimer noise, terse emails that
  never state their intent, and look-alike sentences ("please do not cancel...").
- The rule extractor was written alongside the generator, so its 100% fields only show it handles the formats
  I designed for. They are not an estimate of performance on real mail. That is what the LLM path is for.
- The rules miss `customer` when the company name has no legal suffix (NV, GmbH...). The pipeline notices a
  missing customer on new orders and flags them instead of guessing.
- The review threshold (0.8) was chosen on the validation split, not the test split. At 0.8, auto-accept accuracy
  on validation rose from 99.5% to 99.8% compared with 0.7, for about half a point less throughput.
- Only 4 of the 8 intent mistakes were caught by review. Almost all errors are new order vs order change, where
  the email genuinely does not say which it is. A real deployment would need more signals, such as matching the
  PO number against existing orders.
- Evaluate the LLM extractor on your own key with `GROQ_API_KEY=... python -m orderflow.evaluate --llm 50`. It
  is not scored in the table above.

## Quick start

```bash
pip install -r requirements.txt
python -m orderflow.train            # generate data, train, save models/intent.pt
python -m orderflow.evaluate         # metrics -> reports/metrics.json
pytest                               # 26 tests

uvicorn orderflow.api:app --reload   # API: POST /process, GET /health
streamlit run app.py                 # review UI
```

Optional LLM extraction: `export GROQ_API_KEY=...`. Without a key everything runs offline with the rule-based
extractor. If the LLM returns invalid JSON, the extractor re-prompts with the validation error (up to 3
attempts). If it still fails or the request errors out, the pipeline falls back to the rules and flags the email.

```bash
curl -X POST localhost:8000/process -H 'content-type: application/json' \
  -d '{"email": "Subject: Cancellation\n\nPlease cancel purchase order PO-48213.\n\nRegards,\nJan Peeters\nPurchasing, Van Damme Foods NV"}'
```

## Design notes

- **Model**: unigram + bigram features (numbers and dates removed) into `EmbeddingBag` (mean), then a small MLP.
  Adam, early stopping on validation loss, best weights restored. Checkpoints load with `weights_only=True`.
- **Contracts**: `schemas.py` defines the `Order` and `ProcessResult` models (Pydantic). LLM output is only
  accepted if it validates, for example quantity > 0 and unit in `rolls|pcs|boxes`.
- **Validation rules** (`pipeline.py`): new orders need customer, PO number, items and delivery date; changes
  need PO and items; cancellations need a PO; quotes need items.
- **Testing**: the LLM client is injected, so tests use scripted fake replies to cover retry, fence-stripping,
  schema rejection and HTTP backoff without network access.

## Limitations and next steps

- English only. Dutch, French and German emails are the obvious next step for Belgian customers.
- Plain-text emails only. PDF/attachment order forms need an OCR or layout step first.
- Evaluate on real, anonymised emails and compare the LLM extractor with the rules.
- Match extracted PO numbers against the ERP to separate new orders from changes.
- Log every human correction in the review queue as new training data.

## Layout

```
orderflow/  schemas.py synth.py intent.py extract.py pipeline.py api.py train.py evaluate.py
tests/      26 tests          app.py   Streamlit UI          data/ models/ reports/   generated
```
