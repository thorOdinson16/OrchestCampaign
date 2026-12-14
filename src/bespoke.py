"""Deterministic handlers for request-specific rules stated in the question text.

option_bundle   fixed signed booking options, each bought at most once, overlapping options exclusive;
                pick the feasible combination with the most projected qualifying outcomes.
zero_check      an additional "zero <metric>" safety check from a separate review (e.g. live-mode misroutes).
worst_case      a pending audit with known adjudicated counts: worst case = (known + unresolved) / denominator.
"""
from __future__ import annotations

import itertools
import re

from metrics import latest_visible, passes

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
SPANISH = re.compile(r"\b(?:el|la|los|las|tu|tus|de|en|como|prueba|primer|pago|modo|comparte)\b", re.I)


def _n(tok: str) -> int:
    return int(tok) if tok.isdigit() else WORDS[tok.lower()]


# ------------------------------------------------------------------ option bundles
def parse_options(q: str, scopes: list[dict]) -> list[dict] | None:
    region_scope = {s["region"]: s["scope_id"] for s in scopes if s["eligible"] == 1}
    opts = []
    for name, amt, ad, reg, orders, inst, unin in re.findall(
            r"([A-Z][A-Za-z -]+?): spend \$(\d+(?:\.\d+)?) on (ad_\d+) in ([A-Z][A-Za-z .-]+?) for (\d+) qualifying orders "
            r"from (\d+) installs with (\d+) expected uninstalls?", q):
        if reg not in region_scope:
            return None
        opts.append({"name": name.strip(), "lines": [{"ad_id": ad, "scope_id": region_scope[reg], "usd": float(amt),
                                                      "orders": int(orders), "installs": int(inst), "uninstalls": int(unin)}]})
    m = re.search(r"([A-Z][A-Za-z -]+?bundle): spend \$(\d+(?:\.\d+)?) on ([A-Z][A-Za-z .-]+?) (ad_\d+) for (\d+) qualifying orders "
                  r"and \$(\d+(?:\.\d+)?) on ([A-Z][A-Za-z .-]+?) (ad_\d+) for (\d+)", q)
    p = re.search(r"bundle projects (\d+) uninstalls? from (\d+) ([A-Z][A-Za-z .-]+?) installs and (\d+) from (\d+) ([A-Z][A-Za-z .-]+?) installs", q)
    if m and p:
        proj = {p.group(3): (int(p.group(1)), int(p.group(2))), p.group(6): (int(p.group(4)), int(p.group(5)))}
        lines = []
        for usd, reg, ad, orders in [(m.group(2), m.group(3), m.group(4), m.group(5)), (m.group(6), m.group(7), m.group(8), m.group(9))]:
            if reg not in region_scope or reg not in proj:
                return None
            u, i = proj[reg]
            lines.append({"ad_id": ad, "scope_id": region_scope[reg], "usd": float(usd), "orders": int(orders),
                          "installs": i, "uninstalls": u})
        opts.append({"name": m.group(1).strip(), "lines": lines, "bundle": True})
    return opts or None


def plan_options(q: str, req: dict, scopes: list[dict], limits: dict, intent_terms: dict) -> dict | None:
    opts = parse_options(q, scopes)
    if not opts:
        return None
    budget = float(req["budget_usd"])
    lim_pct, op = float(req["secondary_limit_pct"]), req["secondary_operator"]
    market_cap = intent_terms.get("per_market_secondary_cap")
    overlap = "overlaps both standalone" in q
    caps = {s["scope_id"]: s["max_spend_usd"] for s in scopes}
    evaluated, best = [], None
    for r in range(1, len(opts) + 1):
        for combo in itertools.combinations(opts, r):
            reasons = []
            if overlap and any(o.get("bundle") for o in combo) and len(combo) > 1:
                reasons.append("the bundle overlaps the standalone buys")
            lines = [l for o in combo for l in o["lines"]]
            spend = sum(l["usd"] for l in lines)
            orders = sum(l["orders"] for l in lines)
            un, ins = sum(l["uninstalls"] for l in lines), sum(l["installs"] for l in lines)
            rate = round(un / ins * 100, 2) if ins else None
            if spend > budget + 1e-9:
                reasons.append(f"spend ${spend:g} exceeds the ${budget:g} budget")
            per_scope = {}
            for l in lines:
                per_scope.setdefault((l["ad_id"], l["scope_id"]), [0.0, 0, 0])
                ps = per_scope[(l["ad_id"], l["scope_id"])]
                ps[0] += l["usd"]; ps[1] += l["uninstalls"]; ps[2] += l["installs"]
            for (ad, sid), (usd, u, i) in per_scope.items():
                if caps.get(sid) is not None and usd > caps[sid] + 1e-9:
                    reasons.append(f"{sid} cap ${caps[sid]:g} exceeded")
                lim = limits.get((ad, sid))
                if lim and lim["max_spend_usd"] is not None and usd > lim["max_spend_usd"] + 1e-9:
                    reasons.append(f"{ad} limit ${lim['max_spend_usd']:g} exceeded")
                if market_cap is not None and i and not passes(round(u / i * 100, 2), op, market_cap):
                    reasons.append(f"{sid} market rate {round(u / i * 100, 2)}% breaks the {market_cap:g}% per-market cap")
            if rate is None or not passes(rate, op, lim_pct):
                reasons.append(f"combined rate {rate}% fails the {lim_pct:g}% limit")
            ok = not reasons
            rec = {"options": [o["name"] for o in combo], "spend_usd": spend, "projected_orders": orders,
                   "projected_uninstalls": un, "projected_installs": ins, "combined_rate_pct": rate,
                   "feasible": ok, "reasons": reasons, "lines": lines}
            evaluated.append(rec)
            if ok and (best is None or (orders, -spend) > (best["projected_orders"], -best["spend_usd"])):
                best = rec
    return {"evaluated": evaluated, "best": best}


# ------------------------------------------------------------------ zero-metric safety check
def zero_check(q: str, tools, cell, as_of: str) -> dict | None:
    m = re.search(r"Require zero ([a-z -]+?) in the separate ([a-z -]+?) review", q)
    if not m:
        return None
    key = "misrout" if "misroute" in m.group(1) else m.group(1).split()[-1][:6]
    best = None
    for d in cell.delivery_ids:
        reps = [r for r in tools.get_secondary(d) if key in r["metric"] and r["reported_on"] <= as_of]
        if reps:
            r = max(reps, key=lambda r: r["reported_on"])
            best = r if best is None or r["reported_on"] > best["reported_on"] else best
    if best is None:
        return {"check": "zero_metric", "ad_id": cell.ad_id, "scope_id": cell.scope_id, "requirement": m.group(0),
                "report_id": None, "passes": False, "note": "no review visible at the cutoff"}
    ok = best["numerator"] == 0 and best["settles_on"] is None
    return {"check": "zero_metric", "ad_id": cell.ad_id, "scope_id": cell.scope_id, "requirement": m.group(0),
            "report_id": best["report_id"], "metric": best["metric"], "numerator": best["numerator"],
            "denominator": best["denominator"], "passes": ok}


# ------------------------------------------------------------------ worst-case pending audit
def worst_case(q: str, req: dict, tools, cells: dict) -> dict | None:
    m1 = re.search(r"(\d+) have been adjudicated and (\w+) are unresolved", q)
    m2 = re.search(r"records (\d+) misroutes? among the (\d+) adjudicated", q)
    m3 = re.search(r"denominator stays (\d+)", q)
    if not (m1 and m2 and m3) or "at most one" not in q:
        return None
    unresolved, known, den = _n(m1.group(2)), int(m2.group(1)), int(m3.group(1))
    target = None
    want_spanish = "Spanish" in q
    for (ad, sid), c in cells.items():
        if tools.s.scopes[sid]["eligible"] != 1 or c.sec_status != "pending":
            continue
        copy = tools.s.ads.get(ad, {}).get("ad_copy") or ""
        if not want_spanish or len(SPANISH.findall(copy)) >= 3:
            target = (ad, sid)
    if not target:
        return None
    lim = float(req["secondary_limit_pct"])
    best_rate, worst_rate = round(known / den * 100, 2), round((known + unresolved) / den * 100, 2)
    tolerable_total = int(lim * den / 100 + 1e-9)
    ok = passes(worst_rate, req["secondary_operator"], lim)
    report = None
    for d in cells[target].delivery_ids:
        v = latest_visible(tools.get_secondary(d), "metric", req["secondary_metric"], req["as_of"])
        report = v["report_id"] if v else report
    return {"check": "worst_case_rate", "ad_id": target[0], "scope_id": target[1], "report_id": report,
            "adjudicated": int(m1.group(1)), "unresolved": unresolved, "known_events": known, "denominator": den,
            "best_case_pct": best_rate, "worst_case_pct": worst_rate, "limit_pct": lim,
            "additional_events_tolerable": max(tolerable_total - known, 0), "passes": ok,
            "would_change": "a settled audit with more misroutes than tolerable, or new adjudication after the cutoff"}
