"""Deterministic candidate selection and budget allocation."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from data import Tools
from metrics import Cell, build_cells, passes


def _f(x) -> float | None:
    try:
        return float(x) if x not in (None, "") else None
    except ValueError:
        return None


@dataclass
class Plan:
    req: dict
    scopes: list[dict]
    cells: dict
    limits: dict
    allocations: list[dict]
    unallocated: float
    notes: list[str]
    binding: list[dict]
    checks: list[dict] = field(default_factory=list)   # rule checks for the rationale/evaluator
    mode: str = "greedy"


INDIVISIBLE = re.compile(r"indivisible|no partial placement|full \$[\d,.]+ booking", re.I)
CONTRIB = re.compile(r"Contribution is \$(\d+(?:\.\d+)?) per qualifying", re.I)


def is_indivisible(lim: dict | None) -> bool:
    return bool(lim and INDIVISIBLE.search(lim.get("reason") or ""))


def visible_limits(tools: Tools, scope_ids: list[str], as_of: str) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for sid in scope_ids:
        for l in tools.get_ad_limits(sid):
            if l["effective_on"] > as_of or l["reported_on"] > as_of:
                continue
            k = (l["ad_id"], sid)
            if k not in out or (l["effective_on"], l["reported_on"]) >= (out[k]["effective_on"], out[k]["reported_on"]):
                out[k] = l
    return out


def fundable(c: Cell, req: dict) -> bool:
    if c.outcome_status != "confirmed" or not c.outcomes or c.spend <= 0:
        return False
    rate = c.sec_rate
    if rate is None or c.sec_status != "confirmed":
        return False
    return passes(rate, req["secondary_operator"], float(req["secondary_limit_pct"]))


def score(c: Cell, req: dict, values: dict[str, float]) -> float:
    """Higher is better."""
    obj = req["objective"]
    per_dollar = c.outcomes / c.spend
    if obj == "net_value":
        v = unit_value(c.ad_id, req, values) or 0.0
        inc = _f(req["incentive_cost_usd"]) or 0.0
        return per_dollar * (v - inc)
    if obj == "max_confirmed_outcomes":
        return per_dollar
    return -c.spend / c.outcomes  # cost_per_outcome: lower is better


def _term(intent, kind):
    if intent is None:
        return None
    return next((t for t in intent.terms if t.kind == kind), None)


def plan_case(tools: Tools, req: dict, values: dict[str, float] | None = None, intent=None) -> Plan:
    values = dict(values or {})
    min_n = _term(intent, "min_n_outcomes")
    checks: list[dict] = []
    floor = _term(intent, "audited_rate_floor")
    if floor:
        csv_lim, op = _f(req["secondary_limit_pct"]), req["secondary_operator"]
        consistent = op == ">=" and csv_lim is not None and abs(csv_lim - floor.params["floor_pct"]) < 1e-9
        checks.append({"check": "audited_rate_floor", "text_floor_pct": floor.params["floor_pct"],
                       "csv_operator": op, "csv_limit_pct": csv_lim, "consistent": consistent})
        if not consistent and op == ">=":  # apply the stricter of the two
            req = dict(req, secondary_limit_pct=str(max(csv_lim or 0, floor.params["floor_pct"])))
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    scopes = tools.get_scopes(req["case_id"])
    cells = build_cells(tools, req, scopes)
    limits = visible_limits(tools, [s["scope_id"] for s in scopes], as_of)
    notes: list[str] = []

    ref = _term(intent, "reference_delivery")
    if ref:
        did = ref.params["delivery_id"]
        tools._log("get_reference_delivery", {"delivery_id": did},
                   [tools.s.deliveries[did]] if did in tools.s.deliveries else [], "delivery_id")
        d = tools.s.deliveries.get(did)
        if d:
            sc = tools.s.scopes.get(d["scope_id"], {})
            ad = tools.s.ads.get(d["ad_id"], {})
            in_case = sc.get("case_id") == req["case_id"]
            checks.append({
                "check": "reference_delivery", "delivery_id": did, "ad_id": d["ad_id"], "scope_id": d["scope_id"],
                "ad_source": ad.get("ad_source"), "brand": ad.get("brand"), "in_case_scopes": in_case,
                "scope_eligible": sc.get("eligible") == 1 if in_case else None,
                "visible_at_cutoff": d["delivery_date"] <= as_of,
                "fundable": bool(in_case and sc.get("eligible") == 1 and ad.get("ad_source") == "campaign"),
                "use": "benchmark only" if not (in_case and sc.get("eligible") == 1) else "candidate"})
        else:
            checks.append({"check": "reference_delivery", "delivery_id": did, "found": False})

    # Per-ad unit values: request text terms (if effective by as_of) and signed limit terms.
    uv = _term(intent, "unit_values")
    if uv:
        eff = uv.params["effective_on"] <= as_of
        checks.append({"check": "unit_values", "effective_on": uv.params["effective_on"], "effective_at_cutoff": eff,
                       "values": uv.params["values"]})
        if eff:
            values = {**uv.params["values"], **values}
    for (ad, sid), lim in limits.items():
        m = CONTRIB.search(lim.get("reason") or "")
        if m and ad not in values:
            values[ad] = float(m.group(1))
            checks.append({"check": "signed_contribution", "ad_id": ad, "scope_id": sid,
                           "limit_id": lim["limit_id"], "contribution_per_outcome_usd": float(m.group(1))})

    import bespoke
    q = req["question"]
    # Option bundles: fixed signed booking options replace the greedy fill entirely.
    if _term(intent, "option_bundle"):
        terms = {t.kind: t.params.get("limit_pct") for t in intent.terms if t.kind == "per_market_secondary_cap"}
        res = bespoke.plan_options(q, req, scopes, limits, terms)
        if res:
            checks.append({"check": "option_bundle", "evaluated": [{k: v for k, v in e.items() if k != "lines"} for e in res["evaluated"]],
                           "chosen": res["best"]["options"] if res["best"] else None})
            agg: dict = {}
            for l in (res["best"]["lines"] if res["best"] else []):
                agg[(l["ad_id"], l["scope_id"])] = agg.get((l["ad_id"], l["scope_id"]), 0) + l["usd"]
            allocs = [{"ad_variant_id": a, "scope": {"scope_id": sid}, "allocation_usd": int(v) if float(v).is_integer() else v}
                      for (a, sid), v in agg.items()]
            binding = [{"ad_id": a["ad_variant_id"], "scope_id": a["scope"]["scope_id"], "amount": a["allocation_usd"],
                        "binding": "fixed_option", "caps": {}} for a in allocs]
            unalloc = round(budget - sum(a["allocation_usd"] for a in allocs), 2)
            return Plan(req, scopes, cells, limits, allocs, unalloc, notes, binding, checks, mode="options")
    # Worst-case rate for a pending audit with known adjudication counts.
    overrides = set()
    if _term(intent, "worst_case_rate"):
        wc = bespoke.worst_case(q, req, tools, cells)
        if wc:
            checks.append(wc)
            if wc["passes"]:
                overrides.add((wc["ad_id"], wc["scope_id"]))

    options = []  # (score, cell, ad-level cap)
    scope_room: dict[str, float] = {}
    for sc in scopes:
        if sc["eligible"] != 1:
            continue
        scope_cap = sc["max_spend_usd"]
        if scope_cap is not None and scope_cap <= 0:
            continue
        scope_room[sc["scope_id"]] = scope_cap if scope_cap is not None else math.inf
        for (ad, sid), c in cells.items():
            if sid != sc["scope_id"]:
                continue
            ad_row = tools.s.ads.get(ad)
            if not ad_row or ad_row["ad_source"] != "campaign":
                continue
            if not fundable(c, req) and (ad, sid) not in overrides:
                continue
            if (ad, sid) in overrides and (c.outcome_status != "confirmed" or not c.outcomes):
                continue
            if _term(intent, "both_checks"):
                zc = bespoke.zero_check(q, tools, c, as_of)
                if zc:
                    checks.append(zc)
                    if not zc["passes"]:
                        continue
            if req["objective"] == "net_value" and values.get(ad) is None and _f(req["outcome_value_usd"]) is None:
                checks.append({"check": "missing_unit_value", "ad_id": ad, "scope_id": sid})
                continue
            if min_n:
                n = min_n.params["n"]
                ok = c.outcomes >= n
                checks.append({"check": "min_n_outcomes", "ad_id": ad, "scope_id": sid,
                               "confirmed_outcomes": c.outcomes, "required": n, "passes": ok})
                if not ok:
                    continue
            caps = {}
            lim = limits.get((ad, sid))
            if lim:
                if lim["max_spend_usd"] is not None:
                    caps["ad_limit_spend"] = lim["max_spend_usd"]
                if lim["remaining_capacity"] is not None and c.outcomes:
                    caps["ad_limit_capacity"] = lim["remaining_capacity"] * c.spend / c.outcomes
            if caps and min(caps.values()) <= 0:
                continue
            options.append((score(c, req, values), c, caps))

    # Signed trafficking handoffs: keep only ads whose played creative verifiably meets the requirement.
    if any("Signed trafficking handoff" in (l.get("reason") or "") for l in limits.values()):
        import creative_gate
        judgments = creative_gate.handoff_gate(tools, req, cells, limits, [o[1] for o in options])
        if judgments:
            checks.append({"check": "creative_handoff", "judgments": judgments})
            ok = {(j["ad_id"], j["scope_id"]) for j in judgments if j.get("satisfies") is True}
            options = [o for o in options if (o[1].ad_id, o[1].scope_id) in ok]

    # Storefront artwork: crop / full-image rules against visible store addresses.
    if _term(intent, "image_crop") or any(re.search(r"top \d+% of its height", l.get("reason") or "") for l in limits.values()):
        import creative_gate
        sf = creative_gate.storefront_gate(tools, req, limits, [o[1] for o in options])
        if sf:
            checks.append(sf)
            ok = {(x["ad_id"], x["scope_id"]) for x in sf["ads"] if x.get("go_live") is True}
            options = [o for o in options if (o[1].ad_id, o[1].scope_id) in ok]

    reqc = _term(intent, "required_creative")
    if reqc:
        import creative_match
        cand_ads = {o[1].ad_id for o in options}
        for ad_id in cand_ads:
            tools.get_creative(ad_id)
        winners, scored, ambiguous = creative_match.pick(reqc.params["requirement"],
                                                         [tools.s.ads[a] for a in sorted(cand_ads)])
        checks.append({"check": "required_creative", "requirement": reqc.params["requirement"],
                       "matching_ads": winners, "ambiguous": ambiguous, "scores": scored})
        options = [o for o in options if o[1].ad_id in winners]

    # Shared caps stated in the request text: latest version published/effective by as_of.
    shared = []  # [{"covers": set, "room": float, ...}]
    sc_term = _term(intent, "shared_cap")
    if sc_term:
        vis = [v for v in sc_term.params["versions"] if v["effective_on"] <= as_of]
        future = [v for v in sc_term.params["versions"] if v["effective_on"] > as_of]
        if vis and sc_term.params["covers"]:
            cur = max(vis, key=lambda v: v["effective_on"])
            shared.append({"covers": set(sc_term.params["covers"]), "room": cur["cap_usd"]})
            checks.append({"check": "shared_cap", "covers": sc_term.params["covers"], "cap_usd": cur["cap_usd"],
                           "effective_on": cur["effective_on"],
                           "superseded": [v for v in vis if v is not cur], "not_yet_effective": future})

    def _shared_for(c):
        return [g for g in shared if c.ad_id in g["covers"] or c.scope_id in g["covers"]]

    block_opts = [o for o in options if is_indivisible(limits.get((o[1].ad_id, o[1].scope_id)))]
    if block_opts or _term(intent, "block_projection"):
        for g in shared:  # a block must also fit any shared cap that covers it
            block_opts = [o for o in block_opts if not _shared_for(o[1]) or
                          limits[(o[1].ad_id, o[1].scope_id)]["max_spend_usd"] <= min(x["room"] for x in _shared_for(o[1])) + 1e-9]
        return _plan_blocks(req, scopes, cells, limits, block_opts, scope_room, budget, values, checks)

    # Greedy fill: best (ad, scope) first; scope caps are shared by the ads in that scope.
    options.sort(key=lambda x: (-x[0], x[1].scope_id, x[1].ad_id))
    remaining = budget
    allocs, binding = [], []
    for s, c, caps in options:
        cands = dict(caps, scope_cap=scope_room[c.scope_id], budget=remaining)
        for g in _shared_for(c):
            cands["shared_cap"] = min(cands.get("shared_cap", math.inf), g["room"])
        which = min(cands, key=cands.get)
        amt = math.floor(cands[which] + 1e-9)
        if amt <= 0:
            continue
        allocs.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": amt})
        binding.append({"ad_id": c.ad_id, "scope_id": c.scope_id, "amount": amt, "binding": which,
                        "caps": {k: (round(v, 4) if v != math.inf else None) for k, v in cands.items()}})
        remaining -= amt
        scope_room[c.scope_id] -= amt
        for g in _shared_for(c):
            g["room"] -= amt
    unalloc = round(budget - sum(a["allocation_usd"] for a in allocs), 2)
    return Plan(req, scopes, cells, limits, allocs, unalloc, notes, binding, checks)


def unit_value(ad_id: str, req: dict, values: dict) -> float | None:
    v = values.get(ad_id)
    return v if v is not None else _f(req.get("outcome_value_usd"))


def _plan_blocks(req, scopes, cells, limits, block_opts, scope_room, budget, values, checks) -> Plan:
    """Signed indivisible blocks: book at most one complete block at its quoted amount.

    projected = floor(quote / historical spend x historical qualifying outcomes)
    Pick the block with the best projected objective that fits budget and scope cap.
    """
    obj = req["objective"]
    v = values or {}
    inc = _f(req.get("incentive_cost_usd")) or 0.0
    best = None
    for _, c, caps in block_opts:
        quote = limits[(c.ad_id, c.scope_id)]["max_spend_usd"]
        projected = math.floor(quote / c.spend * c.outcomes + 1e-9)
        fits = quote <= budget + 1e-9 and quote <= scope_room[c.scope_id] + 1e-9
        if obj == "net_value":
            unit = unit_value(c.ad_id, req, v) or 0.0
            key = projected * (unit - inc) - quote
        else:  # cost_per_outcome / max_confirmed_outcomes: most projected outcomes, cheaper quote breaks ties
            key = projected
        checks.append({"check": "block_projection", "ad_id": c.ad_id, "scope_id": c.scope_id,
                       "limit_id": limits[(c.ad_id, c.scope_id)]["limit_id"], "quote_usd": quote,
                       "historical_spend_usd": round(c.spend, 2), "historical_outcomes": c.outcomes,
                       "projected_outcomes": projected, "objective_value": round(key, 2), "fits": fits})
        if fits and (obj != "net_value" or key > 0):
            if best is None or (key, -quote) > (best[0], -best[2]):
                best = (key, c, quote)
    allocs, binding = [], []
    if best:
        _, c, quote = best
        amt = int(quote) if float(quote).is_integer() else math.floor(quote)
        allocs.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": amt})
        binding.append({"ad_id": c.ad_id, "scope_id": c.scope_id, "amount": amt, "binding": "indivisible_block",
                        "caps": {"block_quote": quote, "budget": budget}})
    unalloc = round(budget - sum(a["allocation_usd"] for a in allocs), 2)
    return Plan(req, scopes, cells, limits, allocs, unalloc, [], binding, checks, mode="block")
