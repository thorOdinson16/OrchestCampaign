"""Evaluator for the campaign-plan agent.

Reads output.csv, the per-case traces (src/traces/<case_id>.jsonl) and the raw dataset, and
writes evaluation/evaluation.md with one verdict per case:

  Evidence   every cited record exists, belongs to the case (scopes, campaign, peers or a
             named reference), is dated on or before as_of, and was retrieved in the trace;
             the campaign brief was retrieved.
  Reasoning  every decision metric is recomputed independently from the raw records;
             analyzed comparisons credit an element only when it is the only change;
             proposed tests carry cost/fit fields when prices are given and fits_deadline
             when a result-by date is given.
  Decision   funded pairs are eligible, confirmed and within the secondary limit (or pass a
             stated override rule); min-N passes; scope, ad and shared caps hold; allocations
             sum to budget - unallocated; indivisible blocks are booked whole.
  Text       rationale numbers appear in the facts; each detected ask is answered.
  Flags      narrow required-creative matches, one uncapped scope taking > 50% of budget,
             template-fallback rationales.

PASS = no failures or flags; WARN = flags or unanswered asks only; FAIL = any failed check.

  python src/evaluation/main.py [--output output.csv] [--traces src/traces]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from data import DATASET, ROOT, Store, load_requests  # noqa: E402
from metrics import NON_QUALIFYING  # noqa: E402  (shared definition of non-qualifying report rows)

TOL = 0.011


def num_close(a, b, tol=TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ independent recomputation
def latest(rows, as_of, key, value, count_field):
    vis = [r for r in rows if r[key] == value and r["reported_on"] <= as_of
           and not NON_QUALIFYING.search(r.get("measurement_definition") or "")]
    if not vis:
        return None, "unavailable"
    r = max(vis, key=lambda r: (r["reported_on"], r["report_id"]))
    if r[count_field] is None:
        return r, "pending" if (r.get("settles_on") or "") > as_of else "unavailable"
    return r, "confirmed"


def recompute(store: Store, req: dict, ad: str, scope: str, delivery_ids: list[str] | None = None) -> dict:
    as_of = req["as_of"]
    ds = [store.deliveries[d] for d in delivery_ids] if delivery_ids else \
        [d for d in store.by_delivery_report_scope_id.get(scope, []) if d["ad_id"] == ad and d["delivery_date"] <= as_of]
    spend, outs, o_st, num, den, s_st = 0.0, 0, "confirmed", 0, 0, "confirmed"
    rank = {"confirmed": 0, "partial_window": 1, "pending": 2, "unavailable": 3}
    for d in ds:
        spend += d["spend_usd"]
        o, st = latest(store.by_outcome_reports_delivery_id.get(d["delivery_id"], []), as_of, "event", req["success_event"], "count")
        o_st = max(o_st, st, key=rank.get)
        outs = outs + o["count"] if st == "confirmed" and outs is not None else None
        s, st2 = latest(store.by_secondary_reports_delivery_id.get(d["delivery_id"], []), as_of, "metric", req["secondary_metric"], "numerator")
        if st2 == "confirmed" and not s["denominator"]:
            st2 = "unavailable"
        s_st = max(s_st, st2, key=rank.get)
        if st2 == "confirmed" and num is not None:
            num += s["numerator"]; den += s["denominator"]
        else:
            num = den = None
    if not ds:
        o_st = s_st = "unavailable"
        outs = num = den = None
    rate = round(num / den * 100, 2) if (s_st == "confirmed" and den) else None
    return {"spend": round(spend, 2), "outcomes": outs if o_st == "confirmed" else None, "o_status": o_st,
            "rate": rate, "s_status": s_st, "num": num if s_st == "confirmed" else None,
            "den": den if s_st == "confirmed" else None}


def primary(req, r, values: dict, ad: str):
    if r["outcomes"] is None:
        return None
    if req["objective"] == "max_confirmed_outcomes":
        return r["outcomes"]
    if req["objective"] == "net_value":
        v = values.get(ad, float(req["outcome_value_usd"]) if req["outcome_value_usd"] else None)
        if v is None:
            return None
        inc = float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0
        return round(r["outcomes"] * (v - inc) - r["spend"], 2)
    return round(r["spend"] / r["outcomes"], 2) if r["outcomes"] else None


def passes(v, op, lim):
    return {"<=": v <= lim + 1e-9, ">=": v >= lim - 1e-9, "<": v < lim, ">": v > lim}[op]


# ------------------------------------------------------------------ per-case evaluation
def load_trace(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def step_ref(trace, pred) -> list[str]:
    return [f"#{i + 1} {c['tool']}({','.join(f'{v}' for v in (c.get('args') or {}).values())})"
            for i, c in enumerate(trace) if pred(c)][:4]


def record_date_ok(store, sid, as_of, req):
    """(exists, date_ok, belongs) for one cited source id."""
    case_scopes = {s["scope_id"] for s in store.by_case_scopes_case_id.get(req["case_id"], [])}
    case_deliv = {d["delivery_id"] for s in case_scopes for d in store.by_delivery_report_scope_id.get(s, [])}
    named = set(re.findall(r"delivery_\d+", req["question"]))

    def deliv_ok(did):
        d = store.deliveries.get(did)
        if not d:
            return False
        ad = store.ads.get(d["ad_id"], {})
        return did in case_deliv or did in named or ad.get("ad_source") == "peer"

    if sid == req["case_id"]:
        return True, True, True
    if sid == req["campaign_id"]:
        return sid in store._briefs, True, True
    if sid.startswith("scope_"):
        return sid in store.scopes, True, sid in case_scopes
    if sid.startswith("delivery_"):
        d = store.deliveries.get(sid)
        return bool(d), bool(d) and d["delivery_date"] <= as_of, deliv_ok(sid)
    if sid.startswith("outcome-report_") or sid.startswith("secondary-report_"):
        tbl = "outcome_reports" if sid.startswith("outcome") else "secondary_reports"
        r = next((x for x in store.t[tbl] if x["report_id"] == sid), None)
        return bool(r), bool(r) and r["reported_on"] <= as_of, bool(r) and deliv_ok(r["delivery_id"])
    if sid.startswith("ad-limit_"):
        r = next((x for x in store.t["ad_limits"] if x["limit_id"] == sid), None)
        return bool(r), bool(r) and r["effective_on"] <= as_of and r["reported_on"] <= as_of, bool(r) and r["scope_id"] in case_scopes
    if sid.startswith("ab-test_"):
        rows = store.by_ab_tests_comparison_id.get(sid, [])
        return bool(rows), bool(rows) and all(r["reported_on"] <= as_of for r in rows), \
            any(r["delivery_id"] in case_deliv for r in rows)
    if sid.startswith("video-segment_"):
        r = next((x for x in store.t["video_segment_metrics"] if x["segment_report_id"] == sid), None)
        return bool(r), bool(r) and r["reported_on"] <= as_of, bool(r) and deliv_ok(r["delivery_id"])
    if sid.startswith("ad_"):
        a = store.ads.get(sid)
        return bool(a), True, bool(a) and (a["campaign_id"] == req["campaign_id"] or a["ad_source"] == "peer")
    return False, False, False


def evaluate_case(store: Store, req: dict, row: dict, trace: list[dict]) -> dict:
    fails, warns, steps = [], [], []
    as_of, budget = req["as_of"], float(req["budget_usd"])
    final = next((c for c in trace if c["tool"] == "final_plan"), {})
    intent = next((c for c in trace if c["tool"] == "parse_intent"), {})
    checks = final.get("checks", [])
    facts = final.get("facts", {})
    traced = {i for c in trace for i in (c.get("source_ids") or []) if i}
    allocs = json.loads(row["allocations_json"])
    dms = json.loads(row["decision_metrics_json"])
    comps = json.loads(row["comparisons_json"])
    ev = json.loads(row["evidence_refs_json"])

    # ---------------- Evidence
    if not any(c["tool"] == "get_brief" and c.get("n_rows") for c in trace):
        fails.append("campaign brief not retrieved")
    bad_ev = []
    for e in ev:
        sid = e["source_id"]
        exists, date_ok, belongs = record_date_ok(store, sid, as_of, req)
        if not exists:
            bad_ev.append(f"{sid} does not exist")
        elif not date_ok:
            bad_ev.append(f"{sid} is dated after as_of")
        elif not belongs:
            bad_ev.append(f"{sid} is outside the case's scopes/campaign")
        if sid not in traced and sid not in (req["case_id"],):
            bad_ev.append(f"{sid} cited but not retrieved in the trace")
    if bad_ev:
        fails.append("evidence: " + "; ".join(bad_ev[:4]))
        steps += step_ref(trace, lambda c: c["tool"] == "final_plan")

    # ---------------- Reasoning: recompute decision metrics
    values = {}
    for ck in checks:
        if ck["check"] == "unit_values" and ck.get("effective_at_cutoff"):
            values.update(ck["values"])
        if ck["check"] == "signed_contribution":
            values[ck["ad_id"]] = ck["contribution_per_outcome_usd"]
    ref_ids = {ck["delivery_id"] for ck in checks if ck["check"] == "reference_delivery" and ck.get("delivery_id")}
    mism = []
    for m in dms:
        ad, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        if m.get("eligible") is False:
            rid = [d for d in ref_ids if store.deliveries.get(d, {}).get("ad_id") == ad and store.deliveries[d]["scope_id"] == sid]
            r = recompute(store, req, ad, sid, rid or None)
        else:
            r = recompute(store, req, ad, sid)
        pv = primary(req, r, values, ad)
        sec = m["secondary"]
        meets = passes(r["rate"], req["secondary_operator"], float(req["secondary_limit_pct"])) if r["rate"] is not None else None
        problems = []
        if not num_close(m.get("spend_usd"), r["spend"]):
            problems.append(f"spend {m.get('spend_usd')} vs {r['spend']}")
        if m.get("qualifying_outcomes") != r["outcomes"]:
            problems.append(f"outcomes {m.get('qualifying_outcomes')} vs {r['outcomes']}")
        if not num_close(m["primary"]["value"], pv, 0.02):
            problems.append(f"primary {m['primary']['value']} vs {pv}")
        if m["primary"]["status"] != r["o_status"] and not (r["o_status"] == "confirmed" and pv is None):
            problems.append(f"primary status {m['primary']['status']} vs {r['o_status']}")
        if not num_close(sec["value"], r["rate"]):
            problems.append(f"secondary {sec['value']} vs {r['rate']}")
        if sec["status"] != r["s_status"]:
            problems.append(f"secondary status {sec['status']} vs {r['s_status']}")
        if sec["meets_limit"] != meets:
            problems.append(f"meets_limit {sec['meets_limit']} vs {meets}")
        if problems:
            mism.append(f"{ad}/{sid}: " + ", ".join(problems))
    if mism:
        fails.append("metrics: " + "; ".join(mism[:3]))
        steps += step_ref(trace, lambda c: c["tool"] in ("get_outcomes", "get_secondary"))

    for c in comps:
        if c["status"] == "analyzed":
            iso = len(c.get("varied", [])) == 1
            if c.get("single_element_isolated") != iso:
                fails.append(f"{c['comparison_id']}: isolation flag disagrees with varied list")
            if not iso and "can be credited to that element" in c.get("finding", ""):
                fails.append(f"{c['comparison_id']}: credits one element although several changed")
            if iso and "full ads" in c.get("finding", ""):
                warns.append(f"{c['comparison_id']}: single change not credited")
    q = req["question"]
    priced = bool(re.search(r"\$\d+(?:\.\d+)?(?: of media)?(?:-| )(?:for |per[- ])(?:each )?arm|per arm|setup fee", q)) or \
        any("result date" in (c.get("reason") or "").lower() for c in [])
    dated = bool(re.search(r"(?:by|review is on|review on) (?:January|February|March|April|May|June|July|August|September|October|November|December) \d+", q))
    props = [c for c in comps if c["status"] == "proposed"]
    if priced:
        if not props:
            fails.append("test prices given but no proposed comparison")
        elif not all(k in props[0] for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget")):
            fails.append("proposed test lacks cost/fit fields although prices are given")
        elif not num_close(props[0]["available_for_test_usd"], float(row["unallocated_budget_usd"])):
            fails.append("available_for_test_usd differs from the unallocated rollout budget")
    if dated and props and "result_date" in props[0] and "fits_deadline" not in props[0]:
        fails.append("result-by date given but fits_deadline missing")
    if dated and (props and "fits_deadline" in props[0]):
        rd, rb = props[0].get("result_date"), props[0].get("result_by")
        if rd and rb and props[0]["fits_deadline"] != (rd <= rb):
            fails.append("fits_deadline inconsistent with result_date and result_by")

    # ---------------- Decision
    total = sum(float(a["allocation_usd"]) for a in allocs)
    if not num_close(total, budget - float(row["unallocated_budget_usd"]), 0.01):
        fails.append(f"allocations sum {total} != budget {budget} - unallocated {row['unallocated_budget_usd']}")
    if total > budget + 0.01:
        fails.append("allocations exceed the budget")
    per_scope = defaultdict(float)
    mode = final.get("mode", "greedy")
    overrides = {(ck["ad_id"], ck["scope_id"]) for ck in checks if ck["check"] == "worst_case_rate" and ck.get("passes")}
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
        per_scope[sid] += amt
        sc = store.scopes.get(sid)
        if not sc or sc["case_id"] != req["case_id"] or sc["eligible"] != 1:
            fails.append(f"{ad}/{sid} funded in an ineligible or foreign scope")
            continue
        if store.ads.get(ad, {}).get("ad_source") != "campaign":
            fails.append(f"{ad} is not a client ad")
        r = recompute(store, req, ad, sid)
        if mode != "options":
            if r["o_status"] != "confirmed" or not r["outcomes"]:
                fails.append(f"{ad}/{sid} funded without confirmed qualifying outcomes")
            ok_sec = r["rate"] is not None and passes(r["rate"], req["secondary_operator"], float(req["secondary_limit_pct"]))
            if not ok_sec and (ad, sid) not in overrides:
                fails.append(f"{ad}/{sid} funded although the secondary limit is not met ({r['rate']}, {r['s_status']})")
        lims = [l for l in store.by_ad_limits_scope_id.get(sid, []) if l["ad_id"] == ad
                and l["effective_on"] <= as_of and l["reported_on"] <= as_of]
        if lims:
            lim = max(lims, key=lambda l: (l["effective_on"], l["reported_on"]))
            if lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + 0.01:
                fails.append(f"{ad}/{sid} ${amt:g} exceeds ad limit {lim['limit_id']} ${lim['max_spend_usd']:g}")
            if re.search(r"indivisible|no partial placement|full \$[\d,.]+ booking", lim["reason"], re.I) and \
                    abs(amt - (lim["max_spend_usd"] or 0)) > 0.01:
                fails.append(f"{ad}/{sid} indivisible block booked partially (${amt:g} of ${lim['max_spend_usd']:g})")
        for ck in checks:
            if ck["check"] == "min_n_outcomes" and ck["ad_id"] == ad and ck["scope_id"] == sid and not ck["passes"]:
                fails.append(f"{ad}/{sid} funded below the min-N rule")
        if (r["outcomes"] or 0) and any(t["kind"] == "min_n_outcomes" for t in intent.get("terms", [])):
            n = next(t["params"]["n"] for t in intent["terms"] if t["kind"] == "min_n_outcomes")
            if r["outcomes"] < n:
                fails.append(f"{ad}/{sid} has {r['outcomes']} outcomes, below the required {n}")
    for sid, amt in per_scope.items():
        cap = store.scopes.get(sid, {}).get("max_spend_usd")
        if cap is not None and amt > cap + 0.01:
            fails.append(f"{sid} funded ${amt:g} above its ${cap:g} cap")
        if cap is None and amt > 0.5 * budget:
            warns.append(f"uncapped {sid} takes ${amt:g} of ${budget:g}")
    for ck in checks:
        if ck["check"] == "shared_cap":
            used = sum(float(a["allocation_usd"]) for a in allocs
                       if a["ad_variant_id"] in ck["covers"] or a["scope"]["scope_id"] in ck["covers"])
            if used > ck["cap_usd"] + 0.01:
                fails.append(f"shared cap ${ck['cap_usd']:g} exceeded (${used:g})")
        if ck["check"] == "required_creative":
            sc = sorted((s["score"] for s in ck["scores"]), reverse=True)
            if len(sc) > 1 and sc[0] - sc[1] <= 2:
                warns.append(f"required-creative match is narrow ({sc[0]} vs {sc[1]})")
            if any(a["ad_variant_id"] not in ck["matching_ads"] for a in allocs):
                fails.append("funded ad does not match the required creative")
    if fails and not steps:
        steps += step_ref(trace, lambda c: c["tool"] in ("get_scopes", "get_ad_limits"))

    # ---------------- Text
    rmeta = final.get("rationale_meta", {})
    sys.path.insert(0, str(CODE))
    from writer import validate_numbers
    bad = validate_numbers(row["rationale"], facts) if facts else []
    if bad:
        fails.append(f"rationale numbers not in facts: {bad}")
    if rmeta.get("mode") != "llm":
        warns.append("rationale is the deterministic template (" +
                     ("rejected numbers" if rmeta.get("rejected_numbers") else
                      "missing ask numbers" if rmeta.get("missing_ask_numbers") else
                      "empty output" if rmeta.get("empty_output")
                      else "API error" if rmeta.get("llm_error") else "no LLM") + ")")
    import asks as asks_mod
    from writer import _numbers
    detected = [k for k, _ in asks_mod.detect(req["question"])]
    have = _numbers(row["rationale"])
    unanswered = []
    for k in detected:
        a = next((x for x in facts.get("asks", []) if x.get("kind") == k), None)
        keys = [str(n).rstrip("0").rstrip(".") if "." in str(n) else str(n) for n in (a or {}).get("key_numbers") or []]
        if not a or not a.get("answered"):
            unanswered.append(k)
        elif a.get("statement") and keys and not all(x in have for x in keys):
            unanswered.append(k + " (computed, not stated in rationale)")
    if unanswered:
        warns.append("ask not answered: " + ", ".join(unanswered))

    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    if not steps:
        steps = step_ref(trace, lambda c: c["tool"] in ("get_scopes", "final_plan"))
    return {"case_id": req["case_id"], "verdict": verdict, "fails": fails, "warns": warns, "steps": steps,
            "family": intent.get("family", "?"), "asks": len(detected), "asks_answered": len(detected) - len(unanswered)}




# ------------------------------------------------------------------ sample scoring
def score_samples(sample_out: Path) -> list[str]:
    if not sample_out.exists():
        return [f"Sample run not found at `{sample_out}`; run the agent on the samples first."]
    import compare_samples
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        compare_samples.main(sample_out, False)
    return ["```text"] + buf.getvalue().rstrip().splitlines() + ["```"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    ap.add_argument("--output", default=str(ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(CODE / "traces"))
    ap.add_argument("--sample-output", default=str(CODE / "reports" / "sample_output.csv"))
    ap.add_argument("--out", default=str(HERE / "evaluation.md"))
    args = ap.parse_args(argv)
    store = Store()
    reqs = load_requests(Path(args.requests))
    with open(args.output, encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    results = []
    for req in reqs:
        tp = Path(args.traces) / f"{req['case_id']}.jsonl"
        row = rows.get(req["case_id"])
        if row is None or not tp.exists():
            results.append({"case_id": req["case_id"], "verdict": "FAIL", "fails": ["missing output row or trace"],
                            "warns": [], "steps": [], "family": "?", "asks": 0, "asks_answered": 0})
            continue
        results.append(evaluate_case(store, req, row, load_trace(tp)))

    v = Counter(r["verdict"] for r in results)
    fam = defaultdict(Counter)
    for r in results:
        fam[r["family"]][r["verdict"]] += 1
    def _norm(x):
        x = re.sub(r"\b(?:ad|scope|delivery|ab-test|ad-limit|outcome-report|secondary-report)_\d+", "ID", x.split(":")[0])
        return re.sub(r"\$?\d+(?:\.\d+)?", "N", x)
    reasons = Counter(_norm(x) for r in results for x in r["fails"] + r["warns"])
    asks = sum(r["asks"] for r in results)
    answered = sum(r["asks_answered"] for r in results)
    out = ["# Evaluation", "",
           f"Requests: {len(results)}. Output: `{Path(args.output).name}`. Traces: `{Path(args.traces).name}/`.", "",
           "## Summary", "", "| verdict | cases |", "|---|---|"]
    out += [f"| {k} | {v.get(k, 0)} |" for k in ("PASS", "WARN", "FAIL")]
    out += ["", f"Detected question asks: {asks}; answered: {answered}.", "",
            "| family | PASS | WARN | FAIL |", "|---|---|---|---|"]
    for f_, c in sorted(fam.items(), key=lambda x: -sum(x[1].values())):
        out.append(f"| {f_} | {c.get('PASS', 0)} | {c.get('WARN', 0)} | {c.get('FAIL', 0)} |")
    out += ["", "Most common reasons:", ""] + [f"- {k}: {n}" for k, n in reasons.most_common(12)]
    out += ["", "## Samples compared with `dataset/sample_output.csv`", ""] + score_samples(Path(args.sample_output))
    out += ["", "## Checks", "", __doc__.split("Evaluator for the campaign-plan agent.")[1].split("python src")[0].strip(), "",
            "## Verdicts", "", "| case | verdict | reason | trace steps |", "|---|---|---|---|"]
    for r in results:
        reason = "; ".join(r["fails"] + r["warns"]) or "all checks passed"
        out.append(f"| {r['case_id']} | {r['verdict']} | {reason.replace('|', '/')} | {'; '.join(r['steps']).replace('|', '/')} |")
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: {dict(v)}; asks {answered}/{asks} answered")


if __name__ == "__main__":
    main()
