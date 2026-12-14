"""Turn an engine Plan into the eight output.csv columns.

Everything except the rationale wording is deterministic. The rationale is written by the
LLM from a facts JSON and validated (every number must come from the facts); on failure it
retries once, then falls back to a deterministic template.
"""
from __future__ import annotations

import json
import re
from datetime import date

import llm
from allocate import Plan, fundable, unit_value
from data import Tools
from metrics import Cell, passes, pool_deliveries, primary_value

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

TEST_TRIGGER = re.compile(
    r"\b(?:propose|recommend|suggest|draft|sketch|specify|design|write)\b[^.?]*\b(?:test|comparison|experiment|"
    r"follow-up|edit|idea|cut|opening|sentence)\b|follow-up (?:A/B )?test|how (?:would|should) you test|"
    r"what should happen to the test|clean comparison|controlled (?:next )?test|recommend a comparison|"
    r"test (?:the|a) [a-z -]+ (?:later|next)", re.I)
UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


# ---------------------------------------------------------------- formatting
def num(x, nd=2):
    """Round to nd decimals; return int when whole (matches the samples' 10 / 6.0 style loosely)."""
    if x is None:
        return None
    r = round(float(x), nd)
    return int(r) if r == int(r) and abs(r) < 1e15 else r


def money(x) -> str:
    v = num(x)
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


def day(d: str | None) -> str:
    if not d:
        return "unknown date"
    dt = date.fromisoformat(d)
    return f"{dt.strftime('%b')} {dt.day}"


def human(metric: str) -> str:
    return metric.replace("_", " ")


def mmss(ms: int) -> str:
    s = ms / 1000
    m, sec = int(s // 60), s % 60
    return f"{m:02d}:{sec:04.1f}".replace(".0", "") if sec != int(sec) else f"{m:02d}:{int(sec):02d}"


def region(tools: Tools, scope_id: str) -> str:
    sc = tools.s.scopes.get(scope_id, {})
    return sc.get("region") or sc.get("country") or scope_id


# ---------------------------------------------------------------- metrics
def metric_entry(c: Cell, req: dict, values: dict, extra: dict | None = None) -> dict:
    obj = req["objective"]
    pv = primary_value(c, req, values)
    p_status = c.outcome_status if c.outcome_status != "confirmed" or pv is not None else "unavailable"
    rate = c.sec_rate
    lim = num(float(req["secondary_limit_pct"]))
    meets = passes(rate, req["secondary_operator"], float(req["secondary_limit_pct"])) \
        if rate is not None and c.sec_status == "confirmed" else None
    e = {"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id},
         "spend_usd": num(c.spend),
         "qualifying_outcomes": c.outcomes if c.outcome_status in ("confirmed", "partial_window") else None,
         "primary": {"name": obj, "value": num(pv), "unit": UNITS.get(obj, "USD"), "status": p_status},
         "secondary": {"name": req["secondary_metric"], "value": num(rate), "unit": "percent",
                       "status": c.sec_status, "operator": req["secondary_operator"], "limit": lim,
                       "meets_limit": meets, "numerator": c.sec_num, "denominator": c.sec_den}}
    if extra:
        e.update(extra)
    return e


def eligible_cells(tools: Tools, plan: Plan) -> list[Cell]:
    alloc_scopes = [a["scope"]["scope_id"] for a in plan.allocations]
    scopes = [s["scope_id"] for s in plan.scopes if s["eligible"] == 1]
    order = {sid: i for i, sid in enumerate(dict.fromkeys(alloc_scopes + scopes))}
    cells = [c for (ad, sid), c in plan.cells.items() if sid in order
             and tools.s.ads.get(ad, {}).get("ad_source") == "campaign"]
    return sorted(cells, key=lambda c: (order[c.scope_id], c.ad_id))


# ---------------------------------------------------------------- comparisons
def _held_fixed(text: str) -> list[str]:
    t = re.sub(r"(?:The|For the) [^.]* ran on [^.]*\.|The placement was [^.]*\.", "", text)
    t = re.sub(r"^(?:Both arms shared|Across the arms, the test kept|Design controls and observed settings:|"
               r"For the [^,]*, the matched conditions were)\s*", "", t.strip())
    t = re.sub(r"\s*fixed\.?$", "", t)
    parts = re.split(r",\s*(?:and\s+)?|\.\s+|\s+and\s+(?=[a-z ]+$)", t)
    out = []
    for p in parts:
        p = re.sub(r"^(?:same|Same)\s+", "", p.strip(" ."))
        p = p.replace("held", "").strip()
        if p and len(p) < 60 and p.lower() not in [o.lower() for o in out]:
            out.append(p)
    return out


def _ad_diff(ads: list[dict]) -> list[str]:
    diffs = []
    if len({(a.get("cta") or "").strip().lower() for a in ads}) > 1:
        diffs.append("CTA label: " + " vs ".join(f"“{a.get('cta') or 'none'}”" for a in ads))
    if len({a.get("media_path") or "" for a in ads}) > 1:
        kinds = ["video" if (a.get("media_path") or "").endswith(".mp4") else ("image" if a.get("media_path") else "text only") for a in ads]
        diffs.append("media: " + " vs ".join(kinds) if len(set(kinds)) > 1 else "media asset")
    if len({(a.get("ad_copy") or "").strip() for a in ads}) > 1:
        diffs.append("ad copy")
    return diffs


def _category(t: str) -> str:
    t = t.lower()
    if re.search(r"cta|button|label", t):
        return "cta"
    if re.search(r"media|attachment|image|video|still|photo|asset|cup|flavor|composition|framing|shot", t):
        return "media"
    if re.search(r"caption|copy|line|sentence|text|headline|wording", t):
        return "copy"
    return t


def _stated_changes(text: str) -> tuple[list[str], set[str]]:
    """Changes stated in the ab_tests text, shortened, with their categories."""
    varied, cats = [], set()
    for s in re.findall(r"[^.]*\bchanged\b[^.]*\.|[^.]*caption adds[^.]*\.|Added an opening line[^.]*\.", text):
        s = s.strip()
        if "planned comparison changed the presentation" in s or s.startswith("This is"):
            continue
        m = re.search(r"The (.+?) changed in both (.+?) and (.+?)\.", s)
        if m:
            varied += [f"{m.group(1)}: {m.group(2)}", f"{m.group(1)}: {m.group(3)}"]
            cats.add(_category(m.group(1)))
            continue
        m = re.search(r"The (.+?) changed from (.+?) to (.+?)\.", s)
        if m:
            varied.append(f"{m.group(1)}: {m.group(2)} → {m.group(3)}")
            cats.add(_category(m.group(1)))
            continue
        if "caption adds" in s or "Added an opening line" in s:
            if "opening line of copy" not in varied:
                varied.append("opening line of copy")
            cats.add("copy")
            continue
        varied.append(s)
        cats.add(_category(s))
    return varied, cats


def analyzed_comparisons(tools: Tools, req: dict, plan: Plan) -> tuple[list[dict], list[str]]:
    as_of = req["as_of"]
    dids = [d for c in plan.cells.values() for d in c.delivery_ids]
    comp_ids = []
    for d in dids:
        for row in tools.get_ab_test(d):
            if row["reported_on"] <= as_of and row["comparison_id"] not in comp_ids:
                comp_ids.append(row["comparison_id"])
    out, refs = [], []
    for cid in comp_ids:
        rows = [r for r in tools.get_ab_arms(cid) if r["reported_on"] <= as_of]
        arms: dict[str, list[str]] = {}
        for r in rows:
            arms.setdefault(r["arm_id"], []).append(r["delivery_id"])
        arm_cells = {a: pool_deliveries(tools, req, ds) for a, ds in sorted(arms.items())}
        ads = []
        for a, ds in sorted(arms.items()):
            ad = tools.get_creative(tools.s.deliveries[ds[0]]["ad_id"])
            if ad:
                ads.append(ad)
        text = rows[0]["changed_element"] if rows else ""
        varied, cats = _stated_changes(text)
        catalog = _ad_diff(ads) if len(ads) > 1 else []
        if "also reports a CTA difference" in text and "cta" not in cats:
            varied.append("CTA (reported by the traffic handoff)")
            cats.add("cta")
        for d in catalog:
            cat = _category(d)
            if cat not in cats:
                varied.append(d)
                cats.add(cat)
        if not varied:
            varied = ["presentation (not isolated in the records)"]
        isolated = len(varied) == 1
        held = _held_fixed(rows[0]["held_fixed"]) if rows else []
        arm_bits, arm_res = [], []
        for a, c in arm_cells.items():
            pv = primary_value(c, req)
            rate = c.sec_rate
            ok = passes(rate, req["secondary_operator"], float(req["secondary_limit_pct"])) if rate is not None and c.sec_status == "confirmed" else None
            arm_res.append({"arm_id": a, "delivery_ids": c.delivery_ids, "ad_id": c.ad_id, "spend_usd": num(c.spend),
                            "qualifying_outcomes": c.outcomes, "primary_value": num(pv), "primary_status": c.outcome_status,
                            "secondary_value": num(rate), "secondary_status": c.sec_status,
                            "secondary_numerator": c.sec_num, "secondary_denominator": c.sec_den, "meets_limit": ok})
            if c.outcome_status == "confirmed" and c.outcomes is not None:
                pfx = f"{a} ({c.ad_id}) spent {money(c.spend)} for {c.outcomes} qualifying outcomes"
                if req["objective"] == "cost_per_outcome" and pv is not None:
                    pfx += f" ({money(pv)} each)"
            else:
                pfx = f"{a} ({c.ad_id}) outcomes are {c.outcome_status}"
            if rate is not None and c.sec_status == "confirmed":
                pfx += f"; {human(req['secondary_metric'])} {num(rate)}% ({c.sec_num} of {c.sec_den}), " + ("meets" if ok else "misses") + f" the {num(float(req['secondary_limit_pct']))}% limit"
            else:
                pfx += f"; {human(req['secondary_metric'])} is {c.sec_status}" + (f" until {day(c.sec_settles_on)}" if c.sec_settles_on else "")
            arm_bits.append(pfx)
            refs += c.delivery_ids + c.outcome_refs + c.sec_refs
        credit = (f"Only {varied[0]} changed, so the result can be credited to that element."
                  if isolated else "More than one element changed, so the result compares the full ads, not a single element.")
        out.append({"status": "analyzed", "comparison_id": cid, "arms": list(arms.keys()), "varied": varied,
                    "held_fixed": held, "single_element_isolated": isolated, "arm_results": arm_res,
                    "finding": ". ".join(arm_bits) + ". " + credit})
        refs.insert(0, cid)
        refs += [a["ad_id"] for a in ads]  # arm creatives are part of a completed-comparison answer
    return out, refs


def test_cost(intent, req: dict, plan: Plan) -> dict:
    q = req["question"]
    t = next((t for t in intent.terms if t.kind == "test_price"), None) if intent else None
    per_arm, fee = None, 0.0
    if t:
        per_arm, fee = t.params["min_media_per_arm_usd"], t.params["setup_fee_usd"]
    else:
        m = re.search(r"\$(\d+(?:\.\d+)?)(?: of media)?(?:-| )(?:for |per[- ])(?:each )?arm", q)
        if m:
            per_arm = float(m.group(1))
            f = re.search(r"one-time \$(\d+(?:\.\d+)?) (?:setup )?fee", q)
            fee = float(f.group(1)) if f else 0.0
    if per_arm is None:
        return {}
    cost = 2 * per_arm + fee
    return {"estimated_cost_usd": num(cost), "available_for_test_usd": num(plan.unallocated),
            "fits_budget": cost <= plan.unallocated + 1e-9}


def best_segment(tools: Tools, req: dict, ad_ids: list[str], plan: Plan):
    """Video segment with the highest CTA clicks per playback, among visible segment reports."""
    best = None
    for c in plan.cells.values():
        if c.ad_id not in ad_ids:
            continue
        for d in c.delivery_ids:
            segs = [s for s in tools.get_video_segments(d) if s["reported_on"] <= req["as_of"]]
            for s in segs:
                if s["cta_clicks"] is None or not s["playbacks_at_start"]:
                    continue
                rate = s["cta_clicks"] / s["playbacks_at_start"] * 100
                if best is None or rate > best[0]:
                    best = (rate, s, segs, c.ad_id)
    return best


def creative_findings(tools: Tools, req: dict, plan: Plan) -> tuple[list[dict], list[str]]:
    """Creative recommendations that come from inspected creatives (handoffs, storefront crops,
    required creative) and from captioned peer ads when the request asks for a peer idea."""
    import captions as caps_mod
    recs, refs = [], []
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in plan.allocations}
    for ck in plan.checks:
        if ck["check"] == "creative_handoff":
            for j in ck["judgments"]:
                if (j["ad_id"], j["scope_id"]) in funded and j.get("satisfies"):
                    recs.append({"ad_variant_id": j["ad_id"], "element": "placement requirement: " + j["requirement"].split(".")[0],
                                 "reference": j.get("evidence_timestamp") or (j.get("evidence_detail") or "")[:160],
                                 "proposed_change": "Keep this footage/visual as served; it is what clears the signed handoff.",
                                 "reason": (j.get("evidence_detail") or "")[:200], "source_id": j["ad_id"], "keep": True})
                    refs += [j["ad_id"], j["limit_id"]]
            for j in ck["judgments"]:
                if j.get("satisfies") is False:
                    refs.append(j["ad_id"])
        if ck["check"] == "storefront_artwork":
            for x in ck["ads"]:
                if (x["ad_id"], x["scope_id"]) in funded:
                    addr = x.get("other_store_addresses") or []
                    recs.append({"ad_variant_id": x["ad_id"], "element": "storefront image framing",
                                 "reference": ("other store address at " + ", ".join(f"{a['top_pct']}% from the top: “{a['text']}”" for a in addr))
                                 if addr else "no other store address visible",
                                 "proposed_change": f"Run the {x['display']}, with the caption and CTA unchanged.",
                                 "reason": x["reason"], "source_id": x["ad_id"], "keep": True})
                    refs.append(x["ad_id"])
        if ck["check"] == "required_creative":
            for sc in ck["scores"]:
                if sc["ad_id"] in ck["matching_ads"] and any(a == sc["ad_id"] for a, _ in funded):
                    words = sc["slug_matches"] + sc["copy_matches"]
                    recs.append({"ad_variant_id": sc["ad_id"], "element": "required creative: " + ck["requirement"],
                                 "reference": tools.s.ads[sc["ad_id"]]["media_path"].split("/")[-1] if sc["slug_matches"]
                                 else (tools.s.ads[sc["ad_id"]]["ad_copy"] or "")[:160],
                                 "proposed_change": "Keep the matching creative and copy visible as shipped.",
                                 "reason": "Matches the placement requirement on: " + ", ".join(words), "source_id": sc["ad_id"],
                                 "keep": True})
                    refs.append(sc["ad_id"])
    keep_q = re.search(r"what (?:exactly )?should we keep visible|must survive a refresh|must be retained|need to retain|"
                       r"should carry over", req["question"], re.I)
    if keep_q and not any(r.get("keep") for r in recs) and funded:
        ad_id = sorted(funded)[0][0]
        ad = tools.get_creative(ad_id) or {}
        cap = caps_mod.load().get(ad_id, {}).get("caption", {})
        detail = (cap.get("key_details") or [cap.get("summary")])[0] if cap else None
        if isinstance(detail, dict):
            detail = " ".join(str(v) for v in detail.values())
        first = re.split(r"(?<=[.?!])\s", ad.get("ad_copy") or "")[0]
        recs.append({"ad_variant_id": ad_id, "element": "elements to keep in a refresh",
                     "reference": (detail or first or "")[:200],
                     "proposed_change": f"Keep {('this visual: ' + detail) if detail else 'the opening line'}, the caption "
                                        f"“{first}” and the CTA “{ad.get('cta') or 'none'}” unchanged in any refresh."[:300],
                     "reason": "The funded result was earned with this creative; change one element at a time.",
                     "source_id": ad_id, "keep": True})
        refs.append(ad_id)
    if re.search(r"idea from the peer creative", req["question"], re.I):
        caps = caps_mod.load()
        peers = [a for a in tools.s.t["ads"] if a["campaign_id"] == req["campaign_id"] and a["ad_source"] == "peer"]
        base = next(iter(a for a, _ in funded), None)
        for pa in peers:
            cap = caps.get(pa["ad_id"])
            tools.get_creative(pa["ad_id"])
            if not cap:
                continue
            c = cap["caption"]
            detail = (c.get("key_details") or [c.get("summary")])[0]
            if isinstance(detail, dict):
                detail = " ".join(str(v) for v in detail.values())
            recs.append({"ad_variant_id": base, "element": "idea borrowed from peer creative",
                         "reference": f"{pa['brand']} {pa['ad_id']}: {detail}"[:220],
                         "proposed_change": f"Test one version of {base} that adapts this peer detail, keeping audience, offer and CTA fixed.",
                         "reason": "The peer is a creative idea only; its results are not used as a benchmark unless the goal, "
                                   "audience and measurement window match.",
                         "source_id": pa["ad_id"], "peer": True})
            refs.append(pa["ad_id"])
            break
    return recs, refs


def proposed_and_creative(tools: Tools, req: dict, plan: Plan, intent) -> tuple[list[dict], list[dict], list[str]]:
    q = req["question"]
    import test_timing
    timing = test_timing.evaluate(q, req["as_of"], [(l["limit_id"], l["reason"]) for l in plan.limits.values()],
                                  plan.unallocated)
    if not TEST_TRIGGER.search(q) and not timing:
        return [], [], []
    funded = [a["ad_variant_id"] for a in plan.allocations]
    base = funded[0] if funded else (eligible_cells(tools, plan)[0].ad_id if eligible_cells(tools, plan) else None)
    regions = sorted({region(tools, a["scope"]["scope_id"]) for a in plan.allocations}) or \
        sorted({region(tools, s["scope_id"]) for s in plan.scopes if s["eligible"] == 1})
    lim = num(float(req["secondary_limit_pct"]))
    op_word = "at or below" if req["secondary_operator"] in ("<=", "<") else "at or above"
    goal = {"cost_per_outcome": "lowers cost per qualifying outcome",
            "net_value": "raises net contribution per dollar",
            "max_confirmed_outcomes": "adds confirmed qualifying outcomes per dollar"}[req["objective"]]
    refs: list[str] = []
    seg = best_segment(tools, req, [base] if base else [], plan)
    draft = re.search(r"draft creative question is [‘“'\"]([^’”'\"]+)", q)
    creative = []
    if seg and seg[1]["segment_start_ms"] > 0:
        rate, s, segs, ad = seg
        first = min(segs, key=lambda x: x["segment_start_ms"])
        first_rate = first["cta_clicks"] / first["playbacks_at_start"] * 100 if first["playbacks_at_start"] and first["cta_clicks"] is not None else None
        ref = f"{mmss(s['segment_start_ms'])}–{mmss(s['segment_end_ms'])}"
        element, change = "video opening", f"Open with the {ref} segment instead of the current first shot."
        reason = (f"That segment drew {s['cta_clicks']} CTA clicks from {s['playbacks_at_start']} playbacks "
                  f"({num(rate)} per 100)" + (f", versus {num(first_rate)} per 100 in the opening." if first_rate is not None else "."))
        creative.append({"ad_variant_id": ad, "element": element, "reference": ref, "proposed_change": change,
                         "reason": reason, "metric": "CTA clicks per 100 playbacks at segment start",
                         "source_id": s["segment_report_id"]})
        tools.get_creative(ad)
        refs += [x["segment_report_id"] for x in sorted(segs, key=lambda x: x["segment_start_ms"])
                 if x["segment_start_ms"] <= s["segment_start_ms"]] + [ad]
        arms, varied = ["current opening", f"{ref} segment first"], ["opening scene"]
    else:
        ad_row = tools.get_creative(base) if base else None
        line = re.split(r"(?<=[.?!])\s", (ad_row or {}).get("ad_copy") or "")[0] if ad_row else ""
        if draft:
            element, change = "creative element named in the draft question", draft.group(1).strip()
        else:
            element, change = "first line of copy", "Test a first line that states the qualifying action plainly."
        creative.append({"ad_variant_id": base, "element": element, "reference": line or None,
                         "proposed_change": change, "reason": "Change one element so the result can be credited to it.",
                         "source_id": base})
        if base:
            refs.append(base)
        arms, varied = [f"{base} as is", f"{base} with the edit"], [element]
    held = [f"{', '.join(regions)} audience", "placement", "offer", "CTA", "spend per arm", "delivery dates"]
    prop = {"status": "proposed", "comparison_id": None, "arms": arms, "varied": varied, "held_fixed": held,
            "decision_rule": f"Switch to the edit if it {goal} and {human(req['secondary_metric'])} stays {op_word} "
                             f"{lim}% after both arms settle; otherwise keep the current version."}
    prop.update(test_cost(intent, req, plan))
    if timing:
        ch = timing["chosen"]
        prop.update({"estimated_cost_usd": num(ch["estimated_cost_usd"]), "available_for_test_usd": num(plan.unallocated),
                     "fits_budget": ch["fits_budget"], "test_slot": ch["slot"], "start_date": ch["start_date"],
                     "delivery_days": ch["delivery_days"], "review_days": ch["review_days"],
                     "result_date": ch["result_date"], "source_id": ch["limit_id"]})
        if timing["result_by"]:
            prop["result_by"] = timing["result_by"]
            prop["fits_deadline"] = ch["fits_deadline"]
        if len(timing["slots"]) > 1:
            prop["slot_options"] = [{"slot": x["slot"], "estimated_cost_usd": num(x["estimated_cost_usd"]),
                                     "required_per_arm": x["required_per_arm"], "available_per_arm": x["available_per_arm"],
                                     "result_date": x["result_date"], "fits_deadline": x["fits_deadline"],
                                     "feasible": x["feasible"]} for x in timing["slots"]]
        refs.append(ch["limit_id"])
    return [prop], creative, refs


# ---------------------------------------------------------------- evidence
PENDING_Q = re.compile(r"pending|tomorrow|arriv|under review|not yet|later|still coming|awaiting|clears?\b", re.I)
LEADER_Q = re.compile(r"\b(?:most|highest|strongest|largest|cheaper|cheapest|lift|stronger|leads?|top|apparent winner)\b", re.I)
HISTORIC_Q = re.compile(r"historic|overseas|past campaign|looks stronger|other market|another market", re.I)
CONTENT_Q = re.compile(r"\b(?:actual|live|supplied|current|the)\s+(?:copy|wording|message|image|caption|footage|clips?|stills?|"
                       r"product image|creative)\b|wording on|message can travel|framing|peer creative|on-screen|"
                       r"reuse one [a-z -]+ message|cite the specific timestamp|line of copy|what (?:exactly )?should we keep visible|"
                       r"visual (?:cue|element)", re.I)
CREATIVE_Q = re.compile(r"\b(?:image|video|copy|caption|creative|still|opening|CTA|headline|visual|footage|clip|wording|line)\b", re.I)


def _rank_value(c: Cell, req: dict) -> float:
    """Higher is better, on the request objective (per-dollar where relevant)."""
    if not c.outcomes or c.spend <= 0:
        return float("-inf")
    if req["objective"] == "cost_per_outcome":
        return -c.spend / c.outcomes
    return c.outcomes / c.spend
def evidence_refs(tools: Tools, req: dict, plan: Plan, cells: list[Cell], extra_refs: list[str]) -> list[dict]:
    refs: list[dict] = []
    seen = set()

    def add(sid, detail):
        if sid and sid not in seen:
            seen.add(sid)
            refs.append({"source_id": sid, "detail": detail})

    sec_name = human(req["secondary_metric"])
    add(req["case_id"], f"{req['objective'].replace('_', ' ')} on {human(req['success_event'])}. Budget {money(float(req['budget_usd']))}, "
                        f"evidence cutoff {day(req['as_of'])}, {sec_name} {req['secondary_operator']} {num(float(req['secondary_limit_pct']))}%.")
    brief = tools.s._briefs.get(req["campaign_id"])
    if brief:
        crit = re.search(r"\*\*Primary metric\*\*\s*([^\n]+)", brief["text"])
        add(req["campaign_id"], f"Campaign brief ({brief['path'].split('/')[-1]}): " +
            (crit.group(1)[:160] if crit else "goal, audience, qualifying outcome and budget."))
    by_scope: dict[str, list[Cell]] = {}
    for c in cells:
        by_scope.setdefault(c.scope_id, []).append(c)
    for sid, cs in by_scope.items():
        sc = tools.s.scopes[sid]
        cap = sc["max_spend_usd"]
        add(sid, f"Eligible placement in {region(tools, sid)}. " + (f"Spend cap {money(cap)}." if cap is not None else "No scope spend cap recorded."))
        for (ad, s2), lim in sorted(plan.limits.items()):
            if s2 == sid:
                amt = f"{money(lim['max_spend_usd'])}" if lim["max_spend_usd"] is not None else "no spend figure"
                add(lim["limit_id"], f"{ad} limit {amt}, effective {day(lim['effective_on'])}. {lim['reason'][:140]}")
        for c in cs:
            for rid in c.outcome_refs:
                o = next((r for d in c.delivery_ids for r in tools.s.by_outcome_reports_delivery_id.get(d, []) if r["report_id"] == rid), None)
                if o:
                    cnt = f"{o['count']} qualifying outcomes" if o["count"] is not None else f"count pending, expected {day(o['settles_on'])}"
                    add(rid, f"{region(tools, sid)} qualifying outcome report for {c.ad_id}: {cnt}.")
            for rid in c.sec_refs:
                s = next((r for d in c.delivery_ids for r in tools.s.by_secondary_reports_delivery_id.get(d, []) if r["report_id"] == rid), None)
                if s:
                    if s["numerator"] is not None:
                        add(rid, f"{sec_name.capitalize()} for {c.ad_id} was {s['numerator']} of {s['denominator']} over {s['window_days']} days.")
                    else:
                        add(rid, f"{sec_name.capitalize()} for {c.ad_id} is pending. Expected {day(s['settles_on'])}.")
    def add_delivery(d):
        dr = tools.s.deliveries[d]
        add(d, f"{dr['ad_id']} ran in {region(tools, dr['scope_id'])} on {day(dr['delivery_date'])}. "
               f"{money(dr['spend_usd'])} spent, {dr['impressions']:,} impressions, {dr['clicks']:,} clicks.")

    funded_cells = [plan.cells[(a["ad_variant_id"], a["scope"]["scope_id"])] for a in plan.allocations]
    for c in funded_cells:
        for d in c.delivery_ids:
            add_delivery(d)
    # Non-funded deliveries are cited only when the question points at them (rule learned from
    # the worked samples): named delivery ids, pending results the question asks about, the
    # excluded volume/cost leader the question calls stronger/cheaper/most, an ineligible
    # "historic"/"overseas" line, and completed A/B arm deliveries.
    q = req["question"]
    nums = set(re.findall(r"\b\d+\b", q))
    elig_cells = [c for c in plan.cells.values() if tools.s.scopes[c.scope_id]["eligible"] == 1 and c.outcomes]
    max_out = max((c.outcomes for c in elig_cells), default=None)
    for (ad, sid), c in plan.cells.items():
        if c in funded_cells:
            continue
        el = tools.s.scopes[sid]["eligible"] == 1
        same = [x for x in plan.cells.values() if x.scope_id == sid and x.cpo]
        cpo_leader = c.cpo is not None and same and c.cpo == min(x.cpo for x in same)
        cite = any(d in q for d in c.delivery_ids)
        cite |= el and c.sec_status == "pending" and bool(PENDING_Q.search(q))
        cite |= c.outcomes is not None and str(c.outcomes) in nums
        cite |= el and bool(LEADER_Q.search(q)) and not fundable(c, req) and \
            ((c.outcomes and c.outcomes == max_out) or cpo_leader)
        cite |= (not el) and bool(HISTORIC_Q.search(q)) and c.outcomes is not None and \
            c.outcomes == max((x.outcomes or 0) for x in plan.cells.values() if x.scope_id == sid)
        if cite:
            for d in c.delivery_ids:
                add_delivery(d)
    for r in extra_refs:
        if r.startswith("delivery_") and r in tools.s.deliveries:
            add_delivery(r)
    # Ad records are cited only when the creative content is part of the answer.
    if CONTENT_Q.search(q) or TEST_TRIGGER.search(q) or any(ck["check"] == "required_creative" for ck in plan.checks):
        for c in funded_cells:
            if tools.get_creative(c.ad_id):
                extra_refs = extra_refs + [c.ad_id]
    else:
        extra_refs = [r for r in extra_refs if not r.startswith("ad_") or any(x.startswith("ab-test") for x in extra_refs)
                      or tools.s.ads.get(r, {}).get("ad_source") == "peer" or r in {c.get("source_id") for c in []}]
    for ck in plan.checks:
        if ck["check"] == "reference_delivery" and ck.get("delivery_id") in tools.s.deliveries:
            dr = tools.s.deliveries[ck["delivery_id"]]
            add(ck["delivery_id"], f"Reference extract: {ck.get('brand')} {dr['ad_id']} ({ck.get('ad_source')}) spent {money(dr['spend_usd'])}; "
                                   f"{ck.get('use')}, not a fundable placement for this request.")
    for r in extra_refs:
        if r.startswith("ab-test"):
            add(r, "Completed comparison used for the arm results.")
        elif r.startswith("video-segment"):
            seg = next((x for x in tools.s.t["video_segment_metrics"] if x["segment_report_id"] == r), None)
            if seg:
                rate = f"{num(seg['cta_clicks'] / seg['playbacks_at_start'] * 100)} per 100" if seg["playbacks_at_start"] and seg["cta_clicks"] is not None else "n/a"
                add(r, f"{mmss(seg['segment_start_ms'])}–{mmss(seg['segment_end_ms'])} in {seg['delivery_id']}: "
                       f"{seg['playbacks_at_start']} playbacks at segment start, {seg['playbacks_at_end']} at end, "
                       f"{seg['cta_clicks']} CTA clicks ({rate}).")
        elif r.startswith("ad_"):
            ad = tools.s.ads.get(r, {})
            add(r, f"Creative copy: “{(ad.get('ad_copy') or '')[:120]}”. CTA “{ad.get('cta') or 'none'}”.")
        elif r.startswith("ad-limit"):
            lim = next((l for l in plan.limits.values() if l["limit_id"] == r), None)
            if lim:
                add(r, f"Signed test terms: {lim['reason'][:200]}")
        elif r.startswith(("outcome-report", "secondary-report")):
            add(r, "Arm result report from the completed comparison.")
    return refs


# ---------------------------------------------------------------- rationale
def exclusion_reason(c: Cell, req: dict, plan: Plan) -> str | None:
    if c.outcome_status != "confirmed":
        return f"qualifying outcomes are {c.outcome_status}"
    if not c.outcomes:
        return f"it has {c.outcomes} confirmed qualifying outcomes"
    if c.sec_status != "confirmed":
        return f"{human(req['secondary_metric'])} is {c.sec_status}" + (f" until {day(c.sec_settles_on)}" if c.sec_settles_on else "")
    if not fundable(c, req):
        return f"{human(req['secondary_metric'])} is {num(c.sec_rate)}%, outside the {num(float(req['secondary_limit_pct']))}% limit"
    for ck in plan.checks:
        if ck.get("ad_id") == c.ad_id and ck.get("scope_id") == c.scope_id and ck["check"] == "min_n_outcomes" and not ck["passes"]:
            return f"only {ck['confirmed_outcomes']} confirmed outcomes, below the {ck['required']} required"
        if ck["check"] == "required_creative" and c.ad_id not in ck["matching_ads"]:
            return f"the creative does not match the required “{ck['requirement']}”"
    lim = plan.limits.get((c.ad_id, c.scope_id))
    if lim and lim["max_spend_usd"] == 0:
        return f"its current ad limit is $0 ({lim['reason'][:80]})"
    if float(req["budget_usd"]) <= 0:
        return "the request has no budget to allocate"
    same = [a["ad_variant_id"] for a in plan.allocations if a["scope"]["scope_id"] == c.scope_id]
    if same:
        return f"it ranks below {', '.join(same)} on {req['objective'].replace('_', ' ')} in this market"
    if plan.unallocated < 1:
        return "the budget was used by better-ranked placements"
    return None


def facts(tools: Tools, req: dict, plan: Plan, cells: list[Cell], values: dict) -> dict:
    funded = []
    for a, b in zip(plan.allocations, plan.binding):
        c = plan.cells[(a["ad_variant_id"], a["scope"]["scope_id"])]
        funded.append({"ad": c.ad_id, "market": region(tools, c.scope_id), "amount_usd": a["allocation_usd"],
                       "primary": {"name": req["objective"], "value": num(primary_value(c, req, values))},
                       "qualifying_outcomes": c.outcomes, "spend_usd": num(c.spend),
                       "secondary_pct": num(c.sec_rate), "secondary_counts": f"{c.sec_num} of {c.sec_den}",
                       "limited_by": LIMIT_WORDS.get(b["binding"], b["binding"])})
    excluded = []
    funded_cells = [plan.cells[(a["ad_variant_id"], a["scope"]["scope_id"])] for a in plan.allocations]
    for c in cells:
        if c in funded_cells:
            continue
        r = exclusion_reason(c, req, plan)
        best = [f for f in funded_cells if f.scope_id == c.scope_id]
        trap = bool(c.outcomes) and c.outcome_status == "confirmed" and \
            (not best or _rank_value(c, req) > min(_rank_value(f, req) for f in best))
        excluded.append({"ad": c.ad_id, "market": region(tools, c.scope_id),
                         "reason": r or "lower ranked on the objective or no budget left",
                         "looks_better_on_primary_than_funded": trap,
                         "primary_value": num(primary_value(c, req, values)), "qualifying_outcomes": c.outcomes,
                         "secondary_pct": num(c.sec_rate),
                         "secondary_counts": f"{c.sec_num} of {c.sec_den}" if c.sec_den else None})
    excluded.sort(key=lambda e: (not e["looks_better_on_primary_than_funded"], "pending" not in e["reason"] and "outside" not in e["reason"]))
    checks = []
    for ck in plan.checks:
        if ck["check"] == "min_n_outcomes":
            checks.append(f"{ck['ad_id']} has {ck['confirmed_outcomes']} confirmed outcomes, "
                          f"{'above' if ck['passes'] else 'below'} the {ck['required']} required")
        elif ck["check"] == "block_projection":
            checks.append(f"{ck['ad_id']} block {money(ck['quote_usd'])} projects {ck['projected_outcomes']} outcomes"
                          + (f", net {money(ck['objective_value'])}" if req["objective"] == "net_value" else ""))
        elif ck["check"] == "shared_cap":
            checks.append(f"shared cap {money(ck['cap_usd'])} for {' and '.join(ck['covers'])}, effective {day(ck['effective_on'])}")
        elif ck["check"] == "required_creative":
            checks.append(f"placement requires “{ck['requirement']}”; matching ad {', '.join(ck['matching_ads']) or 'none'}")
        elif ck["check"] == "option_bundle":
            ch = next((e for e in ck["evaluated"] if e["options"] == ck["chosen"]), None)
            if ch:
                checks.append(f"book {' + '.join(ch['options'])}: ${num(ch['spend_usd'])} for {ch['projected_orders']} projected orders, "
                              f"combined {human(req['secondary_metric'])} {ch['combined_rate_pct']}% "
                              f"({ch['projected_uninstalls']} of {ch['projected_installs']})")
            for e in ck["evaluated"]:
                if not e["feasible"] and e["projected_orders"] >= (ch["projected_orders"] if ch else 0):
                    checks.append(f"{' + '.join(e['options'])} rejected: {e['reasons'][0]}")
                    break
        elif ck["check"] == "worst_case_rate":
            checks.append(f"{ck['ad_id']} audit: best case {ck['best_case_pct']}%, worst case {ck['worst_case_pct']}% of {ck['denominator']} "
                          f"vs the {num(ck['limit_pct'])}% limit ({'passes' if ck['passes'] else 'fails'}); "
                          f"it can tolerate {ck['additional_events_tolerable']} more")
        elif ck["check"] == "zero_metric":
            checks.append(f"{ck['ad_id']} separate review: {ck.get('numerator')} of {ck.get('denominator')} "
                          f"({'passes' if ck['passes'] else 'fails'} the zero requirement)")
        elif ck["check"] == "creative_handoff":
            for j in ck["judgments"]:
                verdict = "meets" if j.get("satisfies") else ("does not meet" if j.get("satisfies") is False else "cannot be shown to meet")
                checks.append(f"{j['ad_id']} {verdict} the signed placement requirement"
                              + (f" (frame {j['evidence_timestamp']})" if j.get("evidence_timestamp") else "")
                              + (f": {j['evidence_detail'][:120]}" if j.get("evidence_detail") else ""))
        elif ck["check"] == "storefront_artwork":
            for x in ck["ads"]:
                checks.append(f"{x['ad_id']} storefront image ({x.get('display')}): {x['reason']}")
        elif ck["check"] == "reference_delivery":
            checks.append(f"{ck['delivery_id']} is a {ck.get('ad_source')} reference ({ck.get('use')})")
    inelig = sorted({region(tools, s["scope_id"]) for s in plan.scopes if s["eligible"] != 1})
    if plan.unallocated <= 0:
        why = None
    elif float(req["budget_usd"]) <= 0:
        why = "the request has no budget"
    elif not plan.allocations:
        why = "no eligible candidate passed every check"
    elif plan.mode == "options":
        why = "the best feasible signed option combination costs less than the budget and options cannot be prorated"
    elif plan.mode == "block":
        why = "the chosen signed block costs less than the budget and blocks cannot be split"
    else:
        why = "every funded placement reached its " + " or ".join(sorted({LIMIT_WORDS.get(b["binding"], b["binding"]) for b in plan.binding})) + \
              " and no other eligible candidate passed every check"
    return {"budget_usd": num(float(req["budget_usd"])), "unallocated_usd": num(plan.unallocated),
            "unallocated_reason": why,
            "ineligible_markets_not_bookable": inelig,
            "objective": req["objective"], "secondary_metric": human(req["secondary_metric"]),
            "secondary_rule": f"{req['secondary_operator']} {num(float(req['secondary_limit_pct']))}%",
            "funded": funded, "excluded": excluded[:4], "checks": checks}


LIMIT_WORDS = {"scope_cap": "scope spend cap", "ad_limit_spend": "ad spend limit", "ad_limit_capacity": "ad capacity limit",
               "budget": "remaining budget", "shared_cap": "shared cap", "indivisible_block": "signed block price",
               "fixed_option": "fixed signed option amount"}


def template_rationale(f: dict) -> str:
    s = []
    ask_lines = [a["statement"] for a in f.get("asks", []) if a.get("statement")]
    if f["funded"]:
        parts = [f"{x['ad']} in {x['market']} with ${x['amount_usd']}" for x in f["funded"]]
        s.append("Fund " + "; ".join(parts) + ".")
        x = f["funded"][0]
        s.append(f"{x['ad']} meets the {f['secondary_metric']} rule ({f['secondary_rule']}) at {x['secondary_pct']}%.")
    elif f["budget_usd"] == 0:
        s.append("There is no budget to allocate in this request.")
    else:
        s.append("Fund nothing today.")
    if f["excluded"]:
        e = f["excluded"][0]
        s.append(f"{e['ad']} in {e['market']} is not funded: {e['reason']}.")
    if f["checks"]:
        c0 = f["checks"][0]
        s.append((c0 if _ID.match(c0) else c0[0].upper() + c0[1:]) + ".")
    if f["unallocated_usd"]:
        s.append(f"${f['unallocated_usd']} stays unallocated because {f['unallocated_reason']}." if f.get("unallocated_reason")
                 else f"${f['unallocated_usd']} stays unallocated.")
    return " ".join(s[:3] + ask_lines + s[3:4])


SYSTEM = ("You write the rationale line of a marketing budget plan. Write 2 or 3 short plain sentences "
          "(at most 70 words; up to 110 when `asks` has statements). Lead with the decision. Every statement in `asks` "
          "answers something the client explicitly asked: include each one, keeping its numbers exactly. "
          "If `checks` is not empty, state the first check, since it "
          "answers the request's specific rule. Then name the strongest excluded alternative "
          "(the first entry in `excluded`) and the exact reason, with its counts. If money is unallocated, "
          "say how much and give `unallocated_reason`. Write money with a $ sign and rates with %. Use ad IDs as given. "
          "Use ONLY numbers that appear in the facts JSON, copied exactly; do not compute new numbers. "
          "Never mention JSON field names or the words 'check', 'facts' or 'first entry'. No markdown, no lists, no hedging.")
EXAMPLES = ("Examples of the style:\n"
            "- Use Boston text. The video is cheaper per order but misses the uninstall limit. Keep the Seattle video.\n"
            "- Keep ad_41 in both markets. Each passes on its own returns data. California reaches its cap.")
_ID = re.compile(r"\b(?:ad|scope|delivery|case|arm|ab-test|outcome-report|secondary-report|video-segment|ad-limit)_\d+\b", re.I)


def _numbers(s: str) -> set[str]:
    s = _ID.sub(" ", s).replace(",", "")
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", s)}


def validate_numbers(text: str, f: dict) -> list[str]:
    allowed = _numbers(json.dumps(f, ensure_ascii=False))
    extra = set()
    for n in list(allowed):
        try:
            v = float(n)
            extra |= {str(int(round(v))), f"{v:.1f}".rstrip("0").rstrip("."), f"{v:.2f}".rstrip("0").rstrip(".")}
        except ValueError:
            pass
    allowed |= extra
    return sorted(n for n in _numbers(text) if n not in allowed)


def missing_ask_numbers(text: str, f: dict) -> list:
    have = _numbers(text)
    miss = []
    for a in f.get("asks", []):
        for k in a.get("key_numbers") or []:
            ks = str(k)
            ks = ks.rstrip("0").rstrip(".") if "." in ks else ks
            if ks not in have:
                miss.append(k)
    return miss


def rationale(f: dict, use_llm: bool) -> tuple[str, dict]:
    meta = {"mode": "template"}
    if use_llm and llm.available():
        user = EXAMPLES + "\n\nFacts JSON:\n" + json.dumps(f, ensure_ascii=False)
        for attempt in range(2):
            try:
                txt = llm.complete("rationale", SYSTEM, user, max_output_tokens=200, cache_salt=f"try{attempt}")
            except Exception as e:  # network/API failure -> template
                meta = {"mode": "template", "llm_error": str(e)[:200]}
                break
            txt = " ".join(txt.split())
            if not txt:
                meta = {"mode": "template", "empty_output": True, "attempts": attempt + 1}
                continue
            bad = validate_numbers(txt, f)
            missing = missing_ask_numbers(txt, f)
            if txt and not bad and not missing:
                return txt, {"mode": "llm", "attempt": attempt + 1}
            meta = {"mode": "template", "rejected_numbers": bad, "missing_ask_numbers": missing, "attempts": attempt + 1}
            if bad:
                user += f"\n\nYour previous answer used numbers not in the facts: {bad}. Use only numbers from the facts."
            if missing:
                user += f"\n\nYour previous answer left out these asked-for numbers: {missing}. State every `asks` statement."
        if meta.get("mode") == "template" and not meta.get("llm_error"):
            # Third try: low reasoning effort with a larger output budget.
            try:
                txt = " ".join(llm.complete("rationale_retry", SYSTEM, user, max_output_tokens=1200, cache_salt="try3").split())
                bad, missing = validate_numbers(txt, f), missing_ask_numbers(txt, f)
                if txt and not bad and not missing:
                    return txt, {"mode": "llm", "attempt": 3}
                meta.update(attempts=3, rejected_numbers=bad or meta.get("rejected_numbers"),
                            missing_ask_numbers=missing or meta.get("missing_ask_numbers"))
            except Exception as e:
                meta["llm_error"] = llm.redact(str(e))[:200]
    return template_rationale(f), meta


# ---------------------------------------------------------------- row
def build_row(tools: Tools, req: dict, plan: Plan, intent, use_llm: bool) -> tuple[dict, dict]:
    tools._log("get_request", {"case_id": req["case_id"]}, [req], "case_id")
    values = {}
    for ck in plan.checks:
        if ck["check"] == "unit_values" and ck["effective_at_cutoff"]:
            values.update(ck["values"])
        if ck["check"] == "signed_contribution":
            values[ck["ad_id"]] = ck["contribution_per_outcome_usd"]
    cells = eligible_cells(tools, plan)
    dm = [metric_entry(c, req, values) for c in cells]
    for ck in plan.checks:  # benchmark-only reference delivery
        if ck["check"] == "reference_delivery" and ck.get("delivery_id") in tools.s.deliveries and not ck.get("fundable"):
            rc = pool_deliveries(tools, req, [ck["delivery_id"]])
            dm.append(metric_entry(rc, req, values, {"eligible": False, "use": "benchmark only"}))
    analyzed, ab_refs = analyzed_comparisons(tools, req, plan)
    proposed, creative, cr_refs = proposed_and_creative(tools, req, plan, intent)
    # "Recommend a follow-up test for ad_X only if the current cohort has a settled count of zero"
    cz = re.search(r"test for (ad_\d+) only if the current cohort has a settled count of zero", req["question"])
    if cz:
        settled = [c for c in plan.cells.values() if c.ad_id == cz.group(1) and c.outcome_status == "confirmed"
                   and tools.s.scopes[c.scope_id]["eligible"] == 1]
        if not (settled and all(c.outcomes == 0 for c in settled)):
            proposed = []
            creative = [c for c in creative if c.get("keep") or c.get("peer")]
            cr_refs = [r for r in cr_refs if not r.startswith("video-segment")]
    found, found_refs = creative_findings(tools, req, plan)
    creative = found + creative
    cr_refs = cr_refs + found_refs
    ev = evidence_refs(tools, req, plan, cells, ab_refs + cr_refs)
    f = facts(tools, req, plan, cells, values)
    if proposed:
        pr = proposed[0]
        f["proposed_test"] = {k: pr[k] for k in ("varied", "estimated_cost_usd", "available_for_test_usd", "fits_budget",
                                                 "result_date", "result_by", "fits_deadline", "test_slot") if k in pr}
    import asks as asks_mod
    answers = asks_mod.answer(req, plan, cells, {"comparisons": analyzed + proposed, "creative": creative},
                              lambda sid: region(tools, sid))
    f["asks"] = [{k: v for k, v in a.items() if k in ("kind", "statement", "key_numbers", "answered")} for a in answers]
    for a in answers:  # per-ad ask results also go on the matching decision-metric entries
        for res in a.get("results", []):
            for e in dm:
                if e["ad_variant_id"] == res["ad_id"] and any(x["ad_variant_id"] == res["ad_id"] and x["scope"]["scope_id"] == e["scope"]["scope_id"] for x in plan.allocations):
                    e.setdefault("asks", {})[a["kind"]] = {k: v for k, v in res.items() if k != "ad_id"}
    if analyzed:
        f["completed_comparison"] = [{"comparison_id": a["comparison_id"], "varied": a["varied"],
                                      "single_element_isolated": a["single_element_isolated"]} for a in analyzed]
    llm.CALL_LOG.clear()
    text, rmeta = rationale(f, use_llm)
    rmeta["llm_calls"] = list(llm.CALL_LOG)
    llm.CALL_LOG.clear()
    traced = {i for c in tools.calls for i in c["source_ids"] if i}
    missing = [e["source_id"] for e in ev if e["source_id"] not in traced]
    if missing:
        raise AssertionError(f"{req['case_id']}: evidence ids not in trace: {missing}")
    row = {"case_id": req["case_id"], "allocations_json": plan.allocations,
           "unallocated_budget_usd": num(plan.unallocated), "decision_metrics_json": dm,
           "creative_recommendations_json": creative, "comparisons_json": analyzed + proposed,
           "evidence_refs_json": ev, "rationale": text}
    return row, {"facts": f, "rationale_meta": rmeta, "checks": plan.checks, "mode": plan.mode, "binding": plan.binding}
