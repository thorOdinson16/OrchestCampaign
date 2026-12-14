"""Pre-writer diagnostics over all requests.

Writes src/reports/coverage.md with:
  - intent coverage: special terms per case, whether a handler exists, unhandled by family
  - binding-cap diagnostic: allocations where ad remaining_capacity x cost/outcome binds
  - uncapped-scope diagnostic: an uncapped scope taking > 50% of the budget
Run: python src/diagnostics.py [--requests dataset/marketing_requests.csv]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from allocate import plan_case
from data import DATASET, Store, Tools, load_requests
from intent import parse

REPORTS = Path(__file__).resolve().parent / "reports"


def norm(s: str) -> str:
    s = re.sub(r"[‘“\"][^’”\"]*[’”\"]", "Q", s)
    s = re.sub(r"20\d\d-\d\d-\d\d", "DATE", s)
    s = re.sub(r"\b(ad|scope|delivery|ab-test|arm)_\d+", "ID", s)
    s = re.sub(r"\$\d[\d,]*(?:\.\d+)?", "$N", s)
    return re.sub(r"\d+(?:\.\d+)?", "N", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    args = ap.parse_args()
    store = Store()
    reqs = load_requests(Path(args.requests))
    intents = {r["case_id"]: parse(r) for r in reqs}

    out: list[str] = ["# Pre-writer diagnostics", "", f"Requests: {len(reqs)} (`{Path(args.requests).name}`)", ""]

    # ---- term coverage ------------------------------------------------------
    term_cases: dict[tuple, set] = defaultdict(set)
    for it in intents.values():
        for t in it.terms:
            term_cases[(t.kind, t.affects, t.handled)].add(it.case_id)
    out += ["## Special terms detected", "", "| term | affects | handler | cases |", "|---|---|---|---|"]
    for (k, a, h), cs in sorted(term_cases.items(), key=lambda x: (x[0][1], -len(x[1]))):
        out.append(f"| {k} | {a} | {'yes' if h else 'NO'} | {len(cs)} |")

    # ---- unhandled by family -----------------------------------------------
    fam = defaultdict(lambda: Counter())
    for it in intents.values():
        f = fam[it.family]
        f["cases"] += 1
        ua = [t for t in it.terms if not t.handled and t.affects == "allocation"]
        ut = [t for t in it.terms if not t.handled and t.affects == "text"]
        f["unhandled_alloc"] += bool(ua)
        f["unhandled_text"] += bool(ut)
        f["unparsed"] += bool(it.unparsed)
        f["fully_handled"] += not (ua or ut or it.unparsed)
    out += ["", "## Unhandled by template family", "",
            "Counts are cases. `unparsed` = has a constraint-like sentence no detector recognized (LLM fallback).", "",
            "| family | cases | unhandled allocation term | unhandled text term | unparsed sentence | fully handled |",
            "|---|---|---|---|---|---|"]
    tot = Counter()
    for name, f in sorted(fam.items(), key=lambda x: -x[1]["cases"]):
        out.append(f"| {name} | {f['cases']} | {f['unhandled_alloc']} | {f['unhandled_text']} | {f['unparsed']} | {f['fully_handled']} |")
        tot.update(f)
    out.append(f"| **total** | {tot['cases']} | {tot['unhandled_alloc']} | {tot['unhandled_text']} | {tot['unparsed']} | {tot['fully_handled']} |")

    # ---- unparsed sentence templates ----------------------------------------
    up = Counter()
    ex = {}
    for it in intents.values():
        for s in it.unparsed:
            k = norm(s)
            up[k] += 1
            ex.setdefault(k, it.case_id)
    out += ["", "## Unparsed constraint-like sentences (normalized)", "", "| n | example case | sentence |", "|---|---|---|"]
    for k, n in up.most_common():
        out.append(f"| {n} | {ex[k]} | {k[:220].replace('|', '/')} |")

    # ---- allocation diagnostics ---------------------------------------------
    cap_rows, uncapped_rows = [], []
    for r in reqs:
        p = plan_case(Tools(store, r["case_id"], trace=False), r, intent=intents[r["case_id"]])
        budget = float(r["budget_usd"])
        for b in p.binding:
            if b["binding"] == "ad_limit_capacity":
                lim = p.limits[(b["ad_id"], b["scope_id"])]
                c = p.cells[(b["ad_id"], b["scope_id"])]
                cap_rows.append((r["case_id"], b["ad_id"], b["scope_id"], lim["limit_id"], lim["remaining_capacity"],
                                 round(c.spend / c.outcomes, 2), b["caps"]["ad_limit_capacity"], b["amount"],
                                 lim["reason"][:120]))
            sc = store.scopes[b["scope_id"]]
            if sc["max_spend_usd"] is None and b["amount"] > 0.5 * budget:
                uncapped_rows.append((r["case_id"], b["scope_id"], b["ad_id"], b["amount"], budget, intents[r["case_id"]].family))
    out += ["", "## Binding cap = remaining_capacity x cost/outcome", "",
            f"{len(cap_rows)} allocations. Amount = floor(capacity x CPO).", "",
            "| case | ad | scope | limit | capacity | CPO | capacity $ | allocated | limit reason |", "|---|---|---|---|---|---|---|---|---|"]
    for row in cap_rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    out += ["", "## Uncapped scope taking > 50% of budget", "", f"{len(uncapped_rows)} allocations.", "",
            "| case | scope | ad | allocated | budget | family |", "|---|---|---|---|---|---|"]
    for row in uncapped_rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "coverage.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
