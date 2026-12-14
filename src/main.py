"""Campaign-plan agent: one command produces output.csv, per-case traces and usage_report.md.

  python src/main.py                       # full run -> output.csv at the repo root
  python src/main.py --no-llm              # template-only (no API key needed)
  python src/main.py --requests dataset/sample_marketing_requests.csv --out src/reports/sample_output.csv

Deterministic Python makes every decision (retrieval, as_of filtering, metrics, limits,
allocation). The LLM (if OPENAI_API_KEY is set) only words the rationale, validated against facts.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import config
import llm
from allocate import plan_case
from data import DATASET, ROOT, Store, Tools, load_requests
from intent import parse
from writer import HEADER, build_row


def cell(v) -> str:
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return "" if v is None else str(v)


def validate_csv(path: Path, reqs: list[dict]) -> None:
    """Fail loudly on any contract violation. Never patches the file."""
    raw = path.read_bytes()
    errors = []
    if b"\r" in raw:
        errors.append("CR found: line endings must be LF")
    text = raw.decode("utf-8")  # raises if not UTF-8
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if rows[0] != HEADER:
        errors.append(f"header mismatch: {rows[0]}")
    data = rows[1:]
    want = [r["case_id"] for r in reqs]
    got = [r[0] for r in data]
    if len(data) != len(want):
        errors.append(f"{len(data)} data rows, expected {len(want)}")
    if sorted(got) != sorted(want) or len(set(got)) != len(got):
        errors.append(f"case_id coverage mismatch: missing {sorted(set(want) - set(got))[:5]}, extra {sorted(set(got) - set(want))[:5]}")
    for r in data:
        if len(r) != len(HEADER):
            errors.append(f"{r[0]}: {len(r)} fields")
            continue
        rec = dict(zip(HEADER, r))
        for col in HEADER:
            if col.endswith("_json"):
                try:
                    v = json.loads(rec[col])
                except json.JSONDecodeError as e:
                    errors.append(f"{rec['case_id']} {col}: invalid JSON ({e})")
                    continue
                if not isinstance(v, list) or not all(isinstance(o, dict) for o in v):
                    errors.append(f"{rec['case_id']} {col}: not an array of objects")
                if rec[col] != json.dumps(v, ensure_ascii=False, separators=(",", ":")):
                    errors.append(f"{rec['case_id']} {col}: JSON not compact")
        try:
            float(rec["unallocated_budget_usd"])
        except ValueError:
            errors.append(f"{rec['case_id']}: unallocated_budget_usd not numeric")
        if not rec["rationale"].strip():
            errors.append(f"{rec['case_id']}: empty rationale")
    if errors:
        raise SystemExit("output.csv validation FAILED:\n  " + "\n  ".join(errors[:50]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    ap.add_argument("--out", default=str(ROOT / "output.csv"))
    ap.add_argument("--usage", default=str(config.CODE_DIR / "evaluation" / "usage_report.md"))
    ap.add_argument("--no-llm", action="store_true", help="template-only rationale, no API calls")
    ap.add_argument("--traces", default=str(config.TRACE_DIR))
    ap.add_argument("--cases", default="", help="comma-separated case_ids to run (smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N requests (smoke tests)")
    args = ap.parse_args(argv)

    use_llm = not args.no_llm and llm.available()
    mode = "llm" if use_llm else "template-only"
    store = Store()
    reqs = load_requests(Path(args.requests))
    if args.cases:
        keep = set(args.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in keep]
    if args.limit:
        reqs = reqs[: args.limit]
    trace_dir = Path(args.traces)
    trace_dir.mkdir(parents=True, exist_ok=True)
    import data as _data
    _data.TRACE_DIR = trace_dir
    t0 = time.time()
    rows = []
    rmodes = Counter()
    for i, req in enumerate(reqs, 1):
        tools = Tools(store, req["case_id"])
        tools.get_brief(req["campaign_id"])
        intent = parse(req)
        tools.calls.append({"tool": "parse_intent", "args": {"case_id": req["case_id"]}, "source_ids": [],
                            "family": intent.family, "terms": [t.__dict__ for t in intent.terms],
                            "unparsed": intent.unparsed})
        plan = plan_case(tools, req, intent=intent)
        row, meta = build_row(tools, req, plan, intent, use_llm)
        rows.append(row)
        rm = meta["rationale_meta"]
        rmodes["llm_first_try" if rm.get("mode") == "llm" and rm.get("attempt") == 1 else
               "llm_after_retry" if rm.get("mode") == "llm" else
               "template_after_rejected_numbers" if rm.get("rejected_numbers") else
               "template_after_missing_asks" if rm.get("missing_ask_numbers") else
               "template_after_empty_output" if rm.get("empty_output") else
               "template_after_api_error" if rm.get("llm_error") else "template_only"] += 1
        tools.calls.append({"tool": "final_plan", "source_ids": [], **meta, "row": row})
        tools.flush()
        if i % 50 == 0:
            print(f"  {i}/{len(reqs)} plans", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for r in rows:
            w.writerow([cell(r[h]) for h in HEADER])
    validate_csv(out, reqs)

    usage = Path(args.usage)
    usage.parent.mkdir(parents=True, exist_ok=True)
    usage.write_text(llm.usage_report_md(len(reqs), mode, {"Rationale outcomes": dict(rmodes)}),
                     encoding="utf-8", newline="\n")
    print("rationale outcomes:", dict(rmodes))
    if llm.USAGE.rejected_params:
        print("rejected params:", {k: sorted(v) for k, v in llm.USAGE.rejected_params.items()})
    if llm.USAGE.errors:
        print(f"API errors: {len(llm.USAGE.errors)}; first: {llm.USAGE.errors[0]}")
    print(f"wrote {out} ({len(rows)} rows, mode={mode}, {time.time() - t0:.1f}s); usage -> {usage}; traces -> {trace_dir}")


if __name__ == "__main__":
    main()
