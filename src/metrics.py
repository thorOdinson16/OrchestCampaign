"""Deterministic metric computation at the as_of cutoff."""
from __future__ import annotations

from dataclasses import dataclass, field

from data import Tools


import re
from datetime import date, timedelta

# Measurement definitions that say the row is not a qualifying count even though it
# carries the success-event name (e.g. operational dashboard exports with repeats).
NON_QUALIFYING = re.compile(
    r"operational dashboard export|includes repeated|pending model checks", re.I)
# Definitions that say the row covers only part of its measurement window.
PARTIAL = re.compile(r"partial export|final day is incomplete|only the first \w+ hours|partial window", re.I)


def is_partial_outcome(rep: dict) -> bool:
    return bool(rep.get("measurement_definition") and PARTIAL.search(rep["measurement_definition"]))


def is_partial_secondary(rep: dict, delivery_date: str) -> bool:
    """A secondary report published before its review window has elapsed."""
    end = date.fromisoformat(delivery_date) + timedelta(days=rep["window_days"])
    return date.fromisoformat(rep["reported_on"]) < end


def latest_visible(reports: list[dict], key: str, value: str, as_of: str) -> dict | None:
    """Latest qualifying report for `key == value` published on or before as_of."""
    vis = [r for r in reports if r[key] == value and r["reported_on"] <= as_of
           and not NON_QUALIFYING.search(r.get("measurement_definition") or "")]
    if not vis:
        return None
    return max(vis, key=lambda r: (r["reported_on"], r.get("report_id", "")))


def outcome_status(rep: dict | None, count_key: str, as_of: str) -> str:
    if rep is None:
        return "unavailable"
    if rep[count_key] is None:
        if rep.get("settles_on") and rep["settles_on"] > as_of:
            return "pending"
        return "unavailable"
    return "confirmed"


def passes(value: float, op: str, limit: float) -> bool:
    if op == "<=":
        return value <= limit + 1e-9
    if op == ">=":
        return value >= limit - 1e-9
    if op == "<":
        return value < limit
    if op == ">":
        return value > limit
    raise ValueError(op)


@dataclass
class Cell:
    """Pooled evidence for one (ad, scope) at the cutoff."""
    ad_id: str
    scope_id: str
    delivery_ids: list[str] = field(default_factory=list)
    spend: float = 0.0
    impressions: int = 0
    clicks: int = 0
    outcomes: int | None = 0
    outcome_status: str = "confirmed"
    outcome_refs: list[str] = field(default_factory=list)
    sec_num: int | None = 0
    sec_den: int | None = 0
    sec_status: str = "confirmed"
    sec_refs: list[str] = field(default_factory=list)
    sec_settles_on: str | None = None

    @property
    def cpo(self) -> float | None:
        if self.outcome_status != "confirmed" or not self.outcomes:
            return None
        return self.spend / self.outcomes

    @property
    def sec_rate(self) -> float | None:
        if self.sec_status not in ("confirmed", "partial_window") or not self.sec_den:
            return None
        return round(self.sec_num / self.sec_den * 100, 2)


def _merge_status(a: str, b: str) -> str:
    order = {"confirmed": 0, "partial_window": 1, "pending": 2, "unavailable": 3}
    return a if order[a] >= order[b] else b


def add_delivery(tools: Tools, req: dict, c: Cell, d: dict) -> None:
    """Pool one delivery's spend, qualifying outcomes and secondary counts into a cell."""
    as_of = req["as_of"]
    c.delivery_ids.append(d["delivery_id"])
    c.spend += d["spend_usd"]
    c.impressions += d["impressions"]
    c.clicks += d["clicks"]

    o = latest_visible(tools.get_outcomes(d["delivery_id"]), "event", req["success_event"], as_of)
    st = outcome_status(o, "count", as_of)
    if st == "confirmed" and is_partial_outcome(o):
        st = "partial_window"
    c.outcome_status = _merge_status(c.outcome_status, st)
    if o:
        c.outcome_refs.append(o["report_id"])
    if st in ("confirmed", "partial_window") and c.outcomes is not None:
        c.outcomes += o["count"]
    else:
        c.outcomes = None

    s = latest_visible(tools.get_secondary(d["delivery_id"]), "metric", req["secondary_metric"], as_of)
    st = outcome_status(s, "numerator", as_of)
    if st == "confirmed" and not s["denominator"]:
        st = "unavailable"
    elif st == "confirmed" and is_partial_secondary(s, d["delivery_date"]):
        st = "partial_window"
    c.sec_status = _merge_status(c.sec_status, st)
    if s:
        c.sec_refs.append(s["report_id"])
        if s.get("settles_on"):
            c.sec_settles_on = s["settles_on"]
    if st in ("confirmed", "partial_window") and c.sec_num is not None:
        c.sec_num += s["numerator"]
        c.sec_den += s["denominator"]
    else:
        c.sec_num = c.sec_den = None


def build_cells(tools: Tools, req: dict, scopes: list[dict]) -> dict[tuple[str, str], Cell]:
    cells: dict[tuple[str, str], Cell] = {}
    for sc in scopes:
        for d in tools.get_deliveries(sc["scope_id"]):
            if d["delivery_date"] > req["as_of"]:
                continue
            key = (d["ad_id"], sc["scope_id"])
            c = cells.setdefault(key, Cell(d["ad_id"], sc["scope_id"]))
            add_delivery(tools, req, c, d)
    return cells


def pool_deliveries(tools: Tools, req: dict, delivery_ids: list[str]) -> Cell:
    """One pooled cell over arbitrary deliveries (e.g. an A/B arm)."""
    ds = [tools.s.deliveries[x] for x in delivery_ids if x in tools.s.deliveries]
    c = Cell(ds[0]["ad_id"] if ds else "", ds[0]["scope_id"] if ds else "")
    for d in ds:
        add_delivery(tools, req, c, d)
    return c


def primary_value(c: Cell, req: dict, values: dict[str, float] | None = None) -> float | None:
    """Primary metric in the units the worked plans use.

    cost_per_outcome -> spend / qualifying outcomes (USD, 2dp)
    net_value -> outcomes * (unit value - incentive) - spend (USD)
    max_confirmed_outcomes -> confirmed qualifying outcomes (count)
    """
    if c.outcome_status != "confirmed" or c.outcomes is None:
        return None
    obj = req["objective"]
    if obj == "max_confirmed_outcomes":
        return c.outcomes
    if obj == "net_value":
        v = (values or {}).get(c.ad_id)
        if v is None:
            v = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        if v is None:
            return None
        inc = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
        return round(c.outcomes * (v - inc) - c.spend, 2)
    return round(c.spend / c.outcomes, 2) if c.outcomes else None
