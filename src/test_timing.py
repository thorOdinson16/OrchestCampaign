"""Test cost and timing from signed placement terms (ad_limits.reason) visible at the cutoff.

result date = start date + full delivery days + full review days (start date is day zero)
delivery days = ceil(required per arm / deliverable per arm per day); feasible only if
available per arm >= required per arm. fits_deadline = result date <= the request's result-by date.
"""
from __future__ import annotations

import math
import re
from datetime import date, timedelta

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_MD = r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2})"


def _date(text: str, year: int) -> date | None:
    m = re.search(r"(20\d\d-\d\d-\d\d)", text)
    if m:
        return date.fromisoformat(m.group(1))
    m = re.search(_MD, text)
    return date(year, MONTHS[m.group(1).lower()], int(m.group(2))) if m else None


def _n(tok: str) -> int:
    return int(tok) if tok.isdigit() else WORDS[tok.lower()]


def result_by(question: str, year: int) -> date | None:
    m = re.search(r"(?:by|review is on|review on)\s+" + _MD, question)
    return date(year, MONTHS[m.group(1).lower()], int(m.group(2))) if m else None


def parse_terms(reason: str, year: int) -> list[dict] | None:
    """Return one dict per test slot described in a signed clearance, or None."""
    if "result date" not in reason.lower():
        return None
    start = None
    m = re.search(r"(?:test slot is|begins|Start)\s+(" + _MD + r"|20\d\d-\d\d-\d\d)", reason)
    if m:
        start = _date(m.group(1), year)
    rv = re.search(r"Allow (\w+) (?:more )?days? after delivery", reason, re.I)
    review = _n(rv.group(1)) if rv else None
    slots = []
    named = re.findall(r"(Standard|Accelerated|[A-Z][a-z]+) costs \$(\d+(?:\.\d+)?) total, needs (\d+)[^,]* per arm, "
                       r"(?:has (\d+) available per arm in total, and delivers (\d+) per arm per day|"
                       r"can deliver (\d+) per arm per day, and has (\d+) [^.]*?per arm in total)", reason)
    for name, cost, need, avail1, day1, day2, avail2 in named:
        slots.append({"slot": name, "media_total_usd": float(cost), "setup_usd": 0.0, "media_per_arm_usd": None,
                      "required_per_arm": int(need), "available_per_arm": int(avail1 or avail2),
                      "per_arm_per_day": int(day1 or day2)})
    if not slots:
        arm = re.search(r"\$(\d+(?:\.\d+)?) (?:for each arm|per arm)", reason)
        setup = re.search(r"setup is \$(\d+(?:\.\d+)?) once|\$(\d+(?:\.\d+)?) (?:one-time|setup)", reason)
        need = re.search(r"(?:book|takes|needs) (\d+) (?:distinct |unique )?(?:eligible )?(?:recipients|people|users)?[^.,]*?(?:per arm)?", reason)
        avail = re.search(r"(?:with )?(\d+) available per arm", reason)
        perday = re.search(r"(\d+) (?:assigned )?per arm (?:per|each) day", reason)
        if not (arm and need and avail and perday):
            return None
        slots.append({"slot": "signed slot", "media_per_arm_usd": float(arm.group(1)),
                      "setup_usd": float(next(g for g in setup.groups() if g)) if setup else 0.0,
                      "media_total_usd": None, "required_per_arm": int(need.group(1)),
                      "available_per_arm": int(avail.group(1)), "per_arm_per_day": int(perday.group(1))})
    for s in slots:
        s["start_date"] = start.isoformat() if start else None
        s["review_days"] = review
        s["feasible_inventory"] = s["available_per_arm"] >= s["required_per_arm"]
        s["delivery_days"] = math.ceil(s["required_per_arm"] / s["per_arm_per_day"]) if s["per_arm_per_day"] else None
        if start and review is not None and s["delivery_days"] is not None:
            s["result_date"] = (start + timedelta(days=s["delivery_days"] + review)).isoformat()
        else:
            s["result_date"] = None
        s["estimated_cost_usd"] = (2 * s["media_per_arm_usd"] + s["setup_usd"]) if s["media_per_arm_usd"] is not None \
            else s["media_total_usd"] + s["setup_usd"]
    return slots


def evaluate(question: str, as_of: str, reasons: list[tuple[str, str]], available_usd: float) -> dict | None:
    """reasons: [(limit_id, reason)] visible at the cutoff. Picks the largest feasible slot."""
    year = int(as_of[:4])
    due = result_by(question, year)
    best, all_slots = None, []
    for lid, reason in reasons:
        slots = parse_terms(reason, year)
        if not slots:
            continue
        for s in slots:
            s["limit_id"] = lid
            s["fits_budget"] = s["estimated_cost_usd"] <= available_usd + 1e-9
            s["fits_deadline"] = (date.fromisoformat(s["result_date"]) <= due) if (due and s["result_date"]) else None
            ok = s["feasible_inventory"] and s["fits_budget"] and s["fits_deadline"] is not False
            s["feasible"] = ok
            all_slots.append(s)
            key = (ok, s["required_per_arm"])
            if best is None or key > best[0]:
                best = (key, s)
    if not all_slots:
        return None
    return {"result_by": due.isoformat() if due else None, "chosen": best[1], "slots": all_slots}
