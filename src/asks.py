"""Question asks: detect what the request explicitly asks for and compute each answer deterministically.

Each answer is {"kind", "target", "statement", "key_numbers", "answered", ...fields}. The statement
is a sentence the rationale must carry (the LLM is told to state it; the template appends it), and
key_numbers are what the evaluator looks for in the rationale.
"""
from __future__ import annotations

import math
import re

from metrics import passes

DETECT = [
    ("tolerable_count", r"largest number of [a-z ]+ (?:that )?[a-z ]*could tolerate|most additional [a-z ]+ [a-z ]*can tolerate"),
    ("per_100", r"per \$100"),
    ("stress_test", r"stress-test|counting one additional|one of the currently verified [a-z ]+ failed|"
                    r"second [a-z]+ inside the same|if one credited [a-z]+ were reversed"),
    ("cushion", r"percentage-point cushion|how close [^.]* (?:ceiling|limit|floor)"),
    ("remaining_room", r"could still expand|if a small amount of new money|absorb the unused money|where the unused dollars sit"),
    ("test_shortfall", r"shortfall against|what each arm could afford|how much room remains above the experiment"),
    ("funnel_share", r"\bstarts\b[^.]*\b(?:into|to)\b[^.]*\b(?:orders?|deliver)"),
    ("conditional_test_zero", r"test for (ad_\d+) only if the current cohort has a settled count of zero"),
    ("draft_test_question", r"draft creative question is"),
    ("cite_creative_detail", r"cite the specific timestamp, image detail, or line of copy"),
    ("peer_idea", r"Suggest one idea from the peer creative"),
    ("keep_visible", r"what (?:exactly )?should we keep visible|must survive a refresh|must be retained|need to retain|should carry over"),
    ("test_price", r"\$\d+(?:\.\d+)?(?: of media)?(?:-| )(?:for |per[- ])(?:each )?arm|price the test|price the [a-z ]+ experiment"),
    ("result_by_date", r"(?:report|settle|result)[^.]*? by (?:January|February|March|April|May|June|July|August|September|October|November|December) \d+|have a result by"),
]


def detect(question: str) -> list[tuple[str, re.Match]]:
    out = []
    for kind, pat in DETECT:
        m = re.search(pat, question, re.I)
        if m:
            out.append((kind, m))
    return out


def _n(x, nd=2):
    r = round(float(x), nd)
    return int(r) if r == int(r) else r


def _sec_name(req):
    return req["secondary_metric"].replace("_", " ")


def answer(req: dict, plan, cells: list, rows: dict, region) -> list[dict]:
    """rows: the already-built output columns (comparisons, creative recs) for this case."""
    q = req["question"]
    op, lim = req["secondary_operator"], float(req["secondary_limit_pct"])
    funded = [plan.cells[(a["ad_variant_id"], a["scope"]["scope_id"])] for a in plan.allocations]
    alloc_amt = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in plan.allocations}
    out = []
    for kind, m in detect(q):
        a = {"kind": kind, "answered": False}
        if kind == "tolerable_count":
            wc = next((c for c in plan.checks if c["check"] == "worst_case_rate"), None)
            if wc:
                a.update(target=wc["ad_id"], tolerable_additional=wc["additional_events_tolerable"],
                         statement=f"{wc['ad_id']} can tolerate {wc['additional_events_tolerable']} more before the "
                                   f"{_n(lim)}% limit (worst case {wc['worst_case_pct']}%, best case {wc['best_case_pct']}%).",
                         key_numbers=[wc["additional_events_tolerable"], wc["worst_case_pct"]], answered=True)
            else:
                pool = [c for c in cells if c.sec_den]
                lead = max(pool, key=lambda c: (c.outcomes or 0), default=None) if "most" in q else (funded[0] if funded else None)
                if lead and lead.sec_den:
                    k = math.floor(lim * lead.sec_den / 100 + 1e-9) if op in ("<=", "<") else lead.sec_den - math.ceil(lim * lead.sec_den / 100 - 1e-9)
                    a.update(target=lead.ad_id, cohort=lead.sec_den, tolerable_count=k, observed=lead.sec_num,
                             statement=f"{lead.ad_id}'s reviewed cohort of {lead.sec_den} can tolerate at most {k} under the "
                                       f"{_n(lim)}% limit; it had {lead.sec_num} ({_n(lead.sec_rate)}%).",
                             key_numbers=[k, lead.sec_den], answered=True)
        elif kind == "per_100":
            parts, keys = [], []
            for c in funded:
                if c.outcomes is not None and c.spend:
                    v = _n(c.outcomes / c.spend * 100)
                    parts.append(f"{c.ad_id} in {region(c.scope_id)} {v}")
                    keys.append(v)
            if parts:
                a.update(values=keys, statement="Qualifying outcomes per $100 of observed spend: " + "; ".join(parts) + ".",
                         key_numbers=keys, answered=True)
        elif kind == "stress_test":
            parts, keys, res = [], [], []
            reverse = "reversed" in m.group(0)
            for c in funded:
                if reverse:
                    v = _unit_value(req, plan, c.ad_id)
                    if v is not None:
                        parts.append(f"{c.ad_id} in {region(c.scope_id)} loses ${_n(v)} of net contribution if one credited order is reversed")
                        keys.append(_n(v)); res.append({"ad_id": c.ad_id, "dollar_impact": _n(v)})
                    continue
                if not c.sec_den:
                    continue
                extra = 2 if "second" in m.group(0) and c.sec_num == 0 else 1
                new_num = c.sec_num + extra if op in ("<=", "<") else c.sec_num - extra
                rate = _n(new_num / c.sec_den * 100)
                ok = passes(rate, op, lim)
                parts.append(f"{c.ad_id} in {region(c.scope_id)} would move from {c.sec_num} to {new_num} of {c.sec_den} "
                             f"({rate}%) and {'still meet' if ok else 'fail'} the {_n(lim)}% limit")
                keys.append(rate); res.append({"ad_id": c.ad_id, "stressed_rate_pct": rate, "meets_limit": ok})
            if parts:
                a.update(results=res, statement="Stress test: " + "; ".join(parts) + ".", key_numbers=keys, answered=True)
        elif kind == "cushion":
            parts, keys = [], []
            for c in funded:
                if c.sec_rate is None:
                    continue
                cush = _n(lim - c.sec_rate if op in ("<=", "<") else c.sec_rate - lim)
                parts.append(f"{c.ad_id} in {region(c.scope_id)} is at {_n(c.sec_rate)}%, {cush} points inside the {_n(lim)}% limit")
                keys.append(cush)
            if parts:
                a.update(statement="Cushion: " + "; ".join(parts) + ".", key_numbers=keys, answered=True)
        elif kind == "remaining_room":
            parts, keys = [], []
            for b in plan.binding:
                key = (b["ad_id"], b["scope_id"])
                hard = [v for k, v in b["caps"].items() if k != "budget" and v is not None]
                room = _n(max(min(hard) - alloc_amt.get(key, 0), 0)) if hard else None
                if room is None:
                    parts.append(f"{b['ad_id']} in {region(b['scope_id'])} has no cap; more money could go there")
                else:
                    parts.append(f"{b['ad_id']} in {region(b['scope_id'])} could take ${room} more")
                    keys.append(room)
            if parts:
                a.update(statement="Room for new money: " + "; ".join(parts) + ".", key_numbers=keys, answered=True)
        elif kind == "test_shortfall":
            pr = next((c for c in rows["comparisons"] if c["status"] == "proposed"), None)
            per_arm = re.search(r"\$(\d+(?:\.\d+)?)(?: of media)?(?:-| )(?:for |per[- ])(?:each )?arm", q)
            if pr and per_arm:
                need = 2 * float(per_arm.group(1))
                bal = float(pr.get("available_for_test_usd", plan.unallocated))
                short, each = _n(max(need - bal, 0)), _n(bal / 2)
                spare = _n(max(bal - need, 0))
                a.update(required_usd=_n(need), available_usd=_n(bal), shortfall_usd=short, affordable_per_arm_usd=each,
                         statement=(f"The two ${_n(float(per_arm.group(1)))} arms need ${_n(need)}; the ${_n(bal)} balance covers "
                                    f"${each} per arm, a shortfall of ${short}." if short else
                                    f"The two arms need ${_n(need)}; the ${_n(bal)} balance covers them with ${spare} to spare."),
                         key_numbers=[short if short else spare, _n(need)], answered=True)
        elif kind == "funnel_share":
            pass  # needs funnel-event selection per request; reported as unanswered
        elif kind == "conditional_test_zero":
            ad = m.group(1)
            cs = [c for c in cells if c.ad_id == ad]
            settled = [c for c in cs if c.outcome_status == "confirmed"]
            zero = bool(settled) and all(c.outcomes == 0 for c in settled)
            has_prop = any(c["status"] == "proposed" for c in rows["comparisons"])
            cnt = sum(c.outcomes or 0 for c in settled)
            a.update(target=ad, settled=bool(settled), settled_count=cnt if settled else None, recommend_test=zero,
                     statement=(f"{ad}'s current cohort has a settled count of 0, so a follow-up creative test is recommended."
                                if zero else
                                f"{ad}'s current cohort has a settled count of {cnt}, so no follow-up creative test is recommended."
                                if settled else f"{ad}'s current cohort has not settled, so no follow-up test is recommended yet."),
                     key_numbers=[cnt] if settled else [], answered=(zero == has_prop))
        elif kind in ("draft_test_question", "test_price", "result_by_date"):
            pr = next((c for c in rows["comparisons"] if c["status"] == "proposed"), None)
            need = {"draft_test_question": [], "test_price": ["estimated_cost_usd", "fits_budget"],
                    "result_by_date": ["fits_deadline"]}[kind]
            ok = pr is not None and all(k in pr for k in need)
            a.update(answered=ok)
            if ok and kind == "test_price":
                a.update(statement=f"The test costs ${pr['estimated_cost_usd']} against ${pr['available_for_test_usd']} left after the rollout, "
                                   f"so it {'fits' if pr['fits_budget'] else 'does not fit'} the budget.",
                         key_numbers=[pr["estimated_cost_usd"]])
            if ok and kind == "result_by_date":
                a.update(statement=f"Its result would be ready on {pr.get('result_date')}, "
                                   f"{'in time for' if pr['fits_deadline'] else 'after'} {pr.get('result_by')}.",
                         key_numbers=[])
        elif kind == "cite_creative_detail":
            a.update(answered=any(c.get("reference") for c in rows["creative"]))
        elif kind == "peer_idea":
            a.update(answered=any(str(c.get("source_id", "")).startswith("ad_") and c.get("peer") for c in rows["creative"]))
        elif kind == "keep_visible":
            a.update(answered=any(c.get("keep") or "keep" in (c.get("proposed_change") or "").lower() for c in rows["creative"]))
        out.append(a)
    return out


def _unit_value(req, plan, ad_id):
    for ck in plan.checks:
        if ck["check"] == "signed_contribution" and ck["ad_id"] == ad_id:
            return ck["contribution_per_outcome_usd"]
        if ck["check"] == "unit_values" and ck.get("effective_at_cutoff") and ad_id in ck["values"]:
            return ck["values"][ad_id]
    return float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
