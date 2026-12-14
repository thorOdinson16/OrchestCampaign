"""Diff a sample run (src/reports/sample_output.csv) against dataset/sample_output.csv, column by column.

  python src/main.py --requests dataset/sample_marketing_requests.csv --out src/reports/sample_output.csv --traces src/reports/sample_traces --usage src/reports/sample_usage.md
  python src/compare_samples.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from data import DATASET

HERE = Path(__file__).resolve().parent


def load(p):
    with open(p, encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def main(mine_path=HERE / "reports" / "sample_output.csv", verbose="-v" in sys.argv):
    gold, mine = load(DATASET / "sample_output.csv"), load(mine_path)
    stats = Counter()
    notes = []
    for cid, g in gold.items():
        m = mine[cid]
        ga, ma = json.loads(g["allocations_json"]), json.loads(m["allocations_json"])
        key = lambda a: sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in a)
        stats["allocations_ok"] += key(ga) == key(ma)
        stats["unallocated_ok"] += abs(float(g["unallocated_budget_usd"]) - float(m["unallocated_budget_usd"])) < 0.01
        # decision metrics: same (ad, scope) set and same values/status
        gd = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in json.loads(g["decision_metrics_json"])}
        md = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in json.loads(m["decision_metrics_json"]) if x.get("eligible", True)}
        stats["dm_set_ok"] += set(gd) == set(md)
        for k, gx in gd.items():
            stats["dm_entries"] += 1
            mx = md.get(k)
            if not mx:
                continue
            same = True
            for part in ("primary", "secondary"):
                for f in ("value", "status") + (("meets_limit",) if part == "secondary" else ()):
                    a, b = gx[part].get(f), mx[part].get(f)
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        same &= abs(a - b) < 0.011
                    else:
                        same &= a == b
            for f in ("spend_usd", "qualifying_outcomes"):
                if f in gx:
                    a, b = gx[f], mx.get(f)
                    same &= (a == b) if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) else abs(a - b) < 0.011
            stats["dm_entries_ok"] += same
            if not same and verbose:
                notes.append(f"{cid} dm {k}: gold {gx['primary']} {gx['secondary'].get('value')} | mine {mx['primary']} {mx['secondary'].get('value')}")
        # evidence ids: recall of gold ids, precision of mine
        ge = [x["source_id"] for x in json.loads(g["evidence_refs_json"])]
        me = [x["source_id"] for x in json.loads(m["evidence_refs_json"])]
        stats["ev_gold"] += len(set(ge))
        stats["ev_mine"] += len(set(me))
        stats["ev_hit"] += len(set(ge) & set(me))
        if verbose and set(ge) - set(me):
            notes.append(f"{cid} evidence missing {sorted(set(ge) - set(me))}")
        # comparisons
        gc, mc = json.loads(g["comparisons_json"]), json.loads(m["comparisons_json"])
        gs, ms = Counter(c["status"] for c in gc), Counter(c["status"] for c in mc)
        stats["cmp_status_ok"] += gs == ms
        stats["cmp_ids_ok"] += {c["comparison_id"] for c in gc if c["status"] == "analyzed"} == {c["comparison_id"] for c in mc if c["status"] == "analyzed"}
        for c in gc:
            if c["status"] == "proposed" and "estimated_cost_usd" in c:
                mp = next((x for x in mc if x["status"] == "proposed"), {})
                stats["cost_cases"] += 1
                stats["cost_ok"] += all(mp.get(k) == c[k] for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"))
                if verbose and not all(mp.get(k) == c[k] for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget")):
                    notes.append(f"{cid} cost gold {[c.get(k) for k in ('estimated_cost_usd','available_for_test_usd','fits_budget')]} mine {[mp.get(k) for k in ('estimated_cost_usd','available_for_test_usd','fits_budget')]}")
        if verbose and gs != ms:
            notes.append(f"{cid} comparisons gold {dict(gs)} mine {dict(ms)}")
        # creative recommendations
        gcr, mcr = json.loads(g["creative_recommendations_json"]), json.loads(m["creative_recommendations_json"])
        stats["cr_presence_ok"] += bool(gcr) == bool(mcr)
        for x in gcr:
            stats["cr_gold"] += 1
            y = next((y for y in mcr if y.get("ad_variant_id") == x.get("ad_variant_id")), None)
            stats["cr_ad_ok"] += y is not None
            if y and x.get("reference") and y.get("reference") == x.get("reference"):
                stats["cr_ref_ok"] += 1
        stats["rationale_nonempty"] += bool(m["rationale"].strip())
    n = len(gold)
    print(f"Sample diff over {n} cases (column: matches)")
    print(f"  allocations_json            {stats['allocations_ok']}/{n}")
    print(f"  unallocated_budget_usd      {stats['unallocated_ok']}/{n}")
    print(f"  decision_metrics (ad,scope) {stats['dm_set_ok']}/{n} cases; values/status {stats['dm_entries_ok']}/{stats['dm_entries']} entries")
    print(f"  evidence_refs ids           recall {stats['ev_hit']}/{stats['ev_gold']} gold ids; precision {stats['ev_hit']}/{stats['ev_mine']} of mine")
    print(f"  comparisons status counts   {stats['cmp_status_ok']}/{n}; analyzed ids {stats['cmp_ids_ok']}/{n}; test cost fields {stats['cost_ok']}/{stats['cost_cases']}")
    print(f"  creative_recommendations    presence {stats['cr_presence_ok']}/{n}; ad match {stats['cr_ad_ok']}/{stats['cr_gold']}; same reference {stats['cr_ref_ok']}/{stats['cr_gold']}")
    print(f"  rationale                   non-empty {stats['rationale_nonempty']}/{n} (wording not comparable; see evaluator)")
    for x in notes:
        print("   ", x)


if __name__ == "__main__":
    main()
