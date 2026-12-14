"""Milestone check: compare deterministic allocations with dataset/sample_output.csv."""
from __future__ import annotations

import csv
import json
import sys

from allocate import plan_case
from data import DATASET, Store, Tools, load_requests
from intent import parse


def norm(allocs):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)


def main(verbose: bool = False):
    store = Store()
    reqs = load_requests(DATASET / "sample_marketing_requests.csv")
    with open(DATASET / "sample_output.csv", encoding="utf-8", newline="") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    ok = 0
    for req in reqs:
        cid = req["case_id"]
        p = plan_case(Tools(store, cid, trace=False), req, intent=parse(req))
        g = gold[cid]
        exp, got = norm(json.loads(g["allocations_json"])), norm(p.allocations)
        eu, gu = float(g["unallocated_budget_usd"]), p.unallocated
        match = exp == got and abs(eu - gu) < 0.01
        ok += match
        if not match or verbose:
            print(f"{'OK ' if match else 'BAD'} {cid} [{req['objective']}] exp={exp} u={eu} | got={got} u={gu}")
    print(f"\n{ok}/{len(reqs)} sample allocations match")


if __name__ == "__main__":
    main("-v" in sys.argv)
