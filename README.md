# 🛡️ DataSentinel — AI data health check for CRM/marketing datasets

**Problem.** Before a data or marketing team hands a contact dataset to a client
(or loads it into a campaign), someone has to answer: _is this data safe to
deliver?_ Deterministic rules catch malformed emails and duplicate IDs, but the
expensive mistakes are **semantic** — an organisation name sitting in a
`first_name` field, a contact who asked to be left alone but is still flagged as
marketable, a personal Gmail address on a corporate record. Those read fine to a
regex.

**DataSentinel** runs a batch through three layers and returns a validated,
structured **Pass / Review / Block** report — putting an LLM in the pipeline
_only where judgement is actually required_, and proving it works with a fixed
evaluation set.

This is a data pipeline with structured output and evaluation, **not** a chatbot.

---

## Architecture — the LLM only does the layer it's good at

```
CRM batch (CSV)
   │
   ▼  ① rules.py     required fields · email format · bad values · dup IDs   → deterministic, free
   │
   ▼  ② stats.py     null-rate / duplicate-rate vs a clean baseline          → distribution drift, deterministic
   │
   ▼  ③ ai_checks.py cheap heuristics NOMINATE suspicious rows; the LLM      → semantic issues, paid
   │                 ADJUDICATES + classifies them (only suspects are sent)
   │
   ▼  ④ llm.py       OpenAI-compatible client · JSON mode · Pydantic         → structured-output guarantee
   │                 validation · automatic retry on invalid output
   │
   ▼  pipeline.py    → HealthReport (JSON):  Pass / Review / Block
```

Two kinds of drift are handled explicitly — the direct answer to _"how do you
know an AI step has drifted?"_:

- **Data-distribution drift** → layer ② computes it with pandas; the LLM never
  guesses at statistics.
- **LLM-step drift** → `eval/` holds a fixed gold set; re-run `evaluate.py`
  after any prompt/model change and watch precision / recall / F1.

## The five semantic issues (what makes the LLM earn its place)

The sample batch (`sample_data/batch.csv`) intentionally embeds these — each is
invisible to a rule but obvious to a reader:

| #   | reason_code              | Example in the data                                                           |
| --- | ------------------------ | ----------------------------------------------------------------------------- |
| 1   | `PERSON_ORG_FIELD_MIXUP` | `first_name = "Jindalee Freight Pty Ltd"` on a _person_ record                |
| 2   | `EMAIL_DOMAIN_MISMATCH`  | `kvwines@gmail.com` on a record whose website is `kangaroovalleywines.com.au` |
| 3   | `CONSENT_CONFLICT`       | notes say _"asked us to STOP contacting her"_ but `consent = granted`         |
| 4   | `SEGMENT_MISMATCH`       | an individual hobbyist tagged `campaign_segment = enterprise`                 |
| 5   | `FIELD_MAPPING_ERROR`    | free text (`"Met Dave at the expo…"`) sitting in the `website` field          |

Plus hard errors for the **rules** layer to catch as a contrast (invalid email,
negative revenue, unparseable date, missing required field, duplicate ID) and a
**stats** drift signal (phone completeness collapses vs the baseline).

## Structured-output contract (`core/schema.py`)

Every issue is a `Finding`; a batch is a `HealthReport`. Fixed enums for
`severity` / `source` / `reason_code` / `batch_status` plus `extra="forbid"`
mean an LLM that invents a field or a category **fails validation and is
retried** — reliability is enforced, not hoped for.

## Quick start

```bash
# 1. create the environment (uv) and install deps
uv venv
uv pip install -r requirements.txt

# 2. add your key
cp .env.example .env        # then edit .env and set AIHUBMIX_API_KEY

# 3. run the pipeline on the sample batch
#    (rules + drift only — no key/network needed)
.venv/Scripts/python.exe cli.py sample_data/batch.csv --baseline sample_data/baseline.csv --no-llm

#    full run including the LLM semantic layer
.venv/Scripts/python.exe cli.py sample_data/batch.csv --baseline sample_data/baseline.csv

# 4. measure quality against the gold set
.venv/Scripts/python.exe eval/evaluate.py

# 5. tests
.venv/Scripts/python.exe -m pytest -q

# 6. dashboard
.venv/Scripts/python.exe -m streamlit run app.py
```

> On macOS/Linux the interpreter is `.venv/bin/python` instead of
> `.venv/Scripts/python.exe`.

## Why it's built this way (engineering signals)

- **Filter cheaply, spend on the LLM sparingly.** Rules/stats run first;
  heuristics nominate only ambiguous rows, so token cost scales with the number
  of _genuinely suspicious_ records, not the dataset size. The report carries
  `token_cost` and `latency_ms`.
- **Aggregate, don't dump.** The stats layer feeds the model computed metrics,
  never millions of raw rows.
- **Provider-agnostic.** `core/llm.py` speaks the OpenAI wire format; repoint
  `AIHUBMIX_BASE_URL` to switch gateway/model without touching calling code.
- **Reliability by construction.** JSON mode + Pydantic validation + retry, with
  `source` pinned in code so the model can't misattribute a finding.
- **Evaluation as evidence.** `evaluate.py` reports precision / recall / F1 per
  layer against a fixed gold set — a concrete answer to _"how do you know it
  works?"_

## Project layout

```
datasentinel/
├── core/
│   ├── schema.py      # Pydantic output contract: Finding / HealthReport
│   ├── rules.py       # ① deterministic checks
│   ├── stats.py       # ② baseline / distribution-drift checks
│   ├── ai_checks.py   # ③ suspicious-row nomination + LLM semantic QA
│   ├── llm.py         # ④ provider-agnostic client + validation + retry
│   └── pipeline.py    # orchestration → HealthReport → Pass/Review/Block
├── cli.py             # `python cli.py <batch.csv> [--baseline ...] [--no-llm]`
├── app.py             # Streamlit report dashboard
├── eval/
│   ├── dataset/gold_labels.csv
│   └── evaluate.py    # precision / recall / F1 per layer
├── sample_data/       # baseline.csv (clean) + batch.csv (issues embedded)
├── tests/             # pytest: schema / rules / stats / pipeline
└── requirements.txt
```
