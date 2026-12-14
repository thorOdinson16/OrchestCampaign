# OrchestCampaign

An auditable budget-allocation agent for ad campaigns. Each request asks a question like
*"Which creative should we fund, where, and how much?"* along with a budget, an objective and a guardrail metric.
The agent answers with a funding plan, the metrics behind it, the records it relied on, and a
short written rationale.

Every decision is made by deterministic Python. A language model is used for three narrow jobs only:
describing creative images and video frames, judging a few visual rules, and writing the
rationale. Every number in the rationale is checked against the engine's facts, so the text cannot
invent a figure.

## Features

- **Point-in-time evidence.** Only data that was knowable at the request's `as_of` cutoff counts.
  The agent uses the latest report published by then. A result that settles later is marked
  `pending`, and a missing report or zero denominator is marked `unavailable`.
- **Constraint-aware allocation.** Funds only confirmed results that meet the guardrail limit and
  ranks them by the objective (cost per outcome, net value, or confirmed outcomes per dollar). It
  fills whole dollars under per-market caps, dated ad limits, shared caps and the budget.
- **Contract terms parsed from plain English.** Handles minimum sample sizes, dated unit values,
  signed contribution terms, indivisible media blocks and full-budget reservations, required
  creative, option bundles, worst-case audits of pending results, and separate zero-misroute
  checks.
- **Creative inspection.** Checks handoff rules (for example "the price must be visible before the
  CTA") against the video frames that actually played in each ad's delivery window. The model must
  cite a frame timestamp that the engine then validates.
- **Experiment design.** Reports completed A/B tests and proposes new ones, with cost and
  deadline-fit estimates from the signed terms.
- **Full traceability.** Every data lookup is a named tool call logged to a per-request JSONL trace,
  and an independent evaluator recomputes every metric from the raw records.

## Repository layout

```
src/
  main.py            entry point: requests -> output.csv, traces, usage report
  data.py            in-memory store and the named, trace-logging retrieval tools
  intent.py          request families and special terms parsed from the question text
  metrics.py         point-in-time cells: spend, outcomes, guardrail rate, status
  allocate.py        eligibility, caps, special rules and greedy whole-dollar fill
  bespoke.py         option bundles, worst-case audits, zero-misroute checks
  creative_match.py  required-creative matching on media slug and copy
  test_timing.py     proposed-test timing (start + delivery + review days)
  asks.py            computes explicit asks (stress tests, cushions, per-$100 rates, ...)
  writer.py          builds the output columns, evidence citations and the rationale
  llm.py             OpenAI Responses API client: disk cache, retries, token accounting
  captions.py        structured captions for images and sampled video frames
  creative_gate.py   frame-level handoff checks and storefront-crop checks
  config.py          model names, reasoning effort per task, prices, paths
  evaluation/main.py independent evaluator (PASS / WARN / FAIL per request)
  compare_samples.py column-by-column diff against reference plans
  diagnostics.py     coverage report of handled vs unhandled request terms
  captions.json      precomputed captions (so runs reproduce without an API key)
  creative_checks.json  precomputed visual verdicts
```

## Data

The dataset is **not included** in this repository. The code expects it in `dataset/` at the
repository root:

```
dataset/
  marketing_requests.csv          one row per request: case_id, campaign_id, question, as_of,
                                  budget_usd, objective, success_event, secondary metric/limit, ...
  sample_marketing_requests.csv   requests with reference plans
  sample_output.csv               reference plans for the samples
  campaign_briefs/*.md            one brief per client
  media/<client>/*                ad images and videos
  ads.sqlite  case_scopes.sqlite  delivery_report.sqlite  outcome_reports.sqlite
  secondary_reports.sqlite  ad_limits.sqlite  ab_tests.sqlite  video_segment_metrics.sqlite
```

Lookups follow the join path `case_id → scopes → deliveries → outcome and secondary reports`.

## Setup

Requires Python 3.10+. There are no third-party dependencies: the OpenAI API is called over HTTPS
with `urllib`. Rebuilding video captions needs `ffmpeg` on the PATH.

```bash
cp .env.example .env   # optional: set OPENAI_API_KEY for model-written rationales
```

Without a key, the agent runs fully offline and uses a deterministic rationale template. The key is
read from `.env` at the repository root (fallback `src/.env`), and it never appears in traces,
logs or reports.

## Usage

```bash
python src/main.py                    # all requests -> output.csv, src/traces/, src/evaluation/usage_report.md
python src/main.py --no-llm           # offline, template rationales
python src/main.py --cases case_36    # selected requests only
python src/evaluation/main.py         # -> src/evaluation/evaluation.md
```

To check against the reference plans:

```bash
python src/main.py --requests dataset/sample_marketing_requests.csv --out src/reports/sample_output.csv \
    --traces src/reports/sample_traces --usage src/reports/sample_usage.md
python src/compare_samples.py -v
```

To rebuild the precomputed captions (needs a key):

```bash
python src/captions.py
```

## Output

`output.csv` has one row per request with these columns:

| column | contents |
|---|---|
| `allocations_json` | funded `(ad_variant_id, scope, allocation_usd)` triples |
| `unallocated_budget_usd` | budget deliberately left unspent |
| `decision_metrics_json` | primary and guardrail metric per ad and market, with status (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`) and pass/fail against the limit |
| `creative_recommendations_json` | creative keeps and edits, citing frame timestamps or visual details |
| `comparisons_json` | completed A/B tests and proposed tests with cost and deadline fit |
| `evidence_refs_json` | the records each claim rests on |
| `rationale` | 2–3 sentences; every number is validated against the facts |

The JSON cells are compact arrays. `null` means a value cannot be reported yet; `0` means a measured
zero. The writer validates the file and fails loudly rather than emitting a malformed row.

## Evaluation

`src/evaluation/main.py` checks each request independently of the engine:

- **Evidence.** Every cited record exists, belongs to the request, is dated on or before the
  cutoff, and was retrieved in the trace.
- **Reasoning.** Every decision metric is recomputed from the raw tables. A test result credits a
  single change only when it was the only difference between the arms.
- **Decision.** Funded ads are eligible and confirmed and within the guardrail, and the minimum
  sample size, all caps and the budget hold. Indivisible blocks are booked whole.
- **Text.** Rationale numbers appear in the facts, and every explicit ask is answered.

Results on 500 requests:

| run | PASS | WARN | FAIL |
|---|---|---|---|
| with model-written rationales | 454 | 46 | 0 |
| offline template mode | 0 | 500 | 0 |

In the model-written run, the remaining warnings are judgement flags. In 42 requests one market
with no cap takes more than half the budget, and 4 required-creative matches are narrow. In
offline mode, every request is also flagged as a template rationale.

On the 37 reference plans, allocations match 37/37, decision metrics 270/270 entries, and
evidence recall is 740/752.

## Cost and determinism

- The default model is `gpt-6-luna`, with reasoning effort `none` for rationales. A cold full run
  is about 500 short calls, a few US cents. The usage report lists live calls, cache hits and
  tokens, plus the estimated cost.
- Allocations, metrics, comparisons and evidence never depend on the model.
- Visual verdicts and captions are stored in `src/captions.json` and `src/creative_checks.json`
  and reused.
- Model calls are cached on disk by prompt hash in `src/cache/llm/`, so reruns are identical.
- If the API rejects a parameter, the client drops temperature or steps the reasoning effort up
  to `low`. Empty outputs are never cached.
