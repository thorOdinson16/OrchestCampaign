"""Regex intent parser: template family + special terms found in a request's free text.

Each term records whether it affects the allocation or only the written plan, and whether
a handler is implemented. Sentences that look like constraints but match no known term are
returned as `unparsed` so the LLM fallback can structure them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DATE = r"(20\d\d-\d\d-\d\d)"
MONEY = r"\$(\d[\d,]*(?:\.\d+)?)"
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"

FAMILIES: list[tuple[str, str]] = [
    ("next_spend_breakdown", r"^Where would the next spend be backed"),
    ("commit_last_min_n", r"^Can we commit the last \$"),
    ("past_benchmark_reference", r"^A past campaign report looks stronger"),
    ("creative_earns_next", r"^Which creative earns the next \$"),
    ("perf_deck_credit", r"^The latest performance deck credits"),
    ("additional_spend_cutoff", r"^Which additional spend can we actually use"),
    ("single_edit_credit", r"^The account team credits a single creative edit"),
    ("revise_after_launch", r"^The client asks whether to revise"),
    ("placement_review_required_creative", r"^Which existing ad can we fund under the placement review"),
    ("shared_cap_versions", r"^The client has \$\d+ left\. How"),
    ("split_two_markets", r"^How should we split \$"),
    ("one_more_block_unit_values", r"^We can run one more \$"),
    ("ab_report_review", r"^Review the A/B report for"),
    ("peer_engagement_target", r"^Can we use .{2,40}? to set an engagement target"),
    ("client_asks_why_disagree", r"^The client asks why .* disagree"),
]
# Families recognized from a body sentence rather than the opening.
BODY_FAMILIES: list[tuple[str, str]] = [
    ("rollout_plus_test_slot", r"Assess a separate test slot"),
    ("block_projection", r"Book at most one complete block"),
    ("full_budget_alternatives", r"full-budget alternatives"),
]


@dataclass
class Term:
    kind: str
    affects: str          # "allocation" | "text"
    handled: bool
    text: str
    params: dict = field(default_factory=dict)


@dataclass
class Intent:
    case_id: str
    family: str
    terms: list[Term]
    unparsed: list[str]

    def kinds(self) -> set[str]:
        return {t.kind for t in self.terms}


def _money(s: str) -> float:
    return float(s.replace(",", ""))


def _unit_values(m: re.Match, q: str) -> dict:
    vals = {}
    for amt, ad in re.findall(r"\$(\d+(?:\.\d+)?)(?: per [a-z ]+?)? for (ad_\d+)", m.group(0)):
        vals[ad] = float(amt)
    return {"effective_on": m.group(1), "values": vals}


def _shared_cap(m: re.Match, q: str) -> dict:
    versions = [{"effective_on": d, "cap_usd": _money(a)} for d, a in
                re.findall(r"shared cap published and effective on " + DATE + r" (?:was|is) " + MONEY, q)]
    cover = re.search(r"shared cap covers ((?:scope|ad)_\d+) and ((?:scope|ad)_\d+) together", q)
    return {"versions": versions, "covers": list(cover.groups()) if cover else []}


def _test_price(m: re.Match, q: str) -> dict:
    return {"min_media_per_arm_usd": _money(m.group(1)),
            "setup_fee_usd": _money(m.group(2)) if m.group(2) else 0.0}


# (kind, regex, affects, handled, param-parser)
TERM_SPECS: list[tuple[str, str, str, bool, object]] = [
    # --- terms that change the allocation ---------------------------------------
    ("unit_values", r"terms published and effective on " + DATE + r" are \$\d+(?:\.\d+)? per [^.]*?ad_\d+(?: and \$\d+(?:\.\d+)? for ad_\d+)*",
     "allocation", True, _unit_values),
    ("min_n_outcomes", r"Require at least (\d+) confirmed outcomes before funding an unproven option",
     "allocation", True, lambda m, q: {"n": int(m.group(1))}),
    ("incentive", r"per-order incentive|incentive before recommending|(?<!reflect returns and )offer credit",
     "allocation", True, None),  # incentive_cost_usd column; subtracted per outcome in net value
    ("shared_cap", r"shared cap (?:covers|published)[^.]*", "allocation", True, _shared_cap),
    ("full_budget_alternatives", r"full-budget alternatives|fixed reservations|signed reservations|whole bookings|full placement|"
     r"Use at most one and leave the budget unallocated|project whole qualifying outcomes[^.]*|signed contribution terms for each ad[^.]*|"
     r"signed booking[^.]*|signed whole-order contribution[^.]*",
     "allocation", True, None),
    ("block_projection", r"Book at most one complete block[^.]*|signed block quotes|Pick the block[^.]*|Round the projected count down[^.]*|"
     r"divide its quoted budget[^.]*|No partial blocks",
     "allocation", True, None),
    ("option_bundle", r"Buy each option at most once|^[^.]*?: spend \$\d+ on [^.]*|(?<=\. )[A-Z][^.:]{2,40}: spend \$\d+ on [^.]*|"
     r"combined projected uninstall and install counts[^.]*|account-wide \d+% rate[^.]*|Use the SQLite scope and current ad caps",
     "allocation", True, None),
    ("required_creative", r"Placement approval requires the shipped creative to use ([^.]+)",
     "allocation", True, lambda m, q: {"requirement": m.group(1).strip()}),
    ("reference_delivery", r"Use (delivery_\d+) as the reference extract",
     "allocation", True, lambda m, q: {"delivery_id": m.group(1)}),
    ("audited_rate_floor", r"The audited rate must be at least (\d+(?:\.\d+)?)%",
     "allocation", True, lambda m, q: {"floor_pct": float(m.group(1))}),
    ("worst_case_rate", r"[^.]*worst-case rate[^.]*|[^.]*can add at most one misroute[^.]*|assume no new reports after the request cutoff",
     "allocation", True, None),
    ("both_checks", r"Spend only if both safety checks pass|[^.]*apply separately|Require zero live-mode misroutes[^.]*|"
     r"Require a clean live-mode audit[^.]*|[^.]*first-attempt routing requirement[^.]*",
     "allocation", True, None),
    ("creative_constraint", r"[^.]*(?:artwork clearance|active inventory requirement|keeps the required screen|must reserve one [a-z ]*creative|"
     r"latest inventory note|signed timeline|live brief)[^.]*",
     "allocation", True, None),
    ("secondary_definition", r"Divide audited [^.]*|It excludes failed deliveries from the denominator|The audit combines [^.]*",
     "text", True, None),  # the secondary_reports rows already encode the audited numerator/denominator
    ("image_crop", r"display only the top (\d+)% of the image|must run in full",
     "allocation", True, None),
    ("per_market_secondary_cap", r"There is also a (\d+(?:\.\d+)?)% [a-z -]+ cap in every funded market",
     "allocation", True, lambda m, q: {"limit_pct": float(m.group(1))}),
    ("defer_pending_audit", r"If the latest audit is pending, defer that ad",
     "allocation", True, None),  # default engine never funds pending evidence
    ("settled_secondary", r"Use the settled historical secondary rate", "allocation", True, None),
    ("use_available_room", r"Use the available room in each approved market|up to their applicable caps",
     "allocation", True, None),
    ("latest_signed_reconciliation", r"latest signed seven-day reconciliation|newer result than the eligibility team",
     "allocation", True, None),  # metrics.NON_QUALIFYING drops dashboard exports
    # --- terms that change only the written plan ---------------------------------
    ("test_price", r"at least " + MONEY + r" of media per arm(?: plus a one-time " + MONEY + r" setup fee)?",
     "text", False, _test_price),
    ("result_by_date", r"(?:report|settle|result)[^.]*? by (" + MONTHS + r" \d+)|review date|have a result by",
     "text", False, None),
    ("stress_test", r"if one credited order were reversed|largest number of [a-z ]+ could tolerate|dollar impact if",
     "text", False, None),
    ("cushion", r"cushion|headroom|buffer", "text", False, None),
    ("per_100", r"per \$100", "text", False, None),
    ("conditional_test_zero", r"only if the current cohort has a settled count of zero", "text", False, None),
    ("draft_test_question", r"The draft creative question is", "text", False, None),
    ("peer_idea", r"Suggest one idea from the peer creative", "text", False, None),
    ("cite_creative_detail", r"cite the specific timestamp, image detail, or line of copy", "text", False, None),
    ("keep_visible", r"[^.?]*(?:must survive a refresh|must be retained|need to retain|should carry over)[^.?]*", "text", False, None),
]

CONSTRAINT_HINT = re.compile(
    r"\$\d|\d%|20\d\d-\d\d-\d\d|\b(?:ad|scope|delivery)_\d+|at least|at most|no more than|ceiling|"
    r"\bcap\b|only if|must|require|defer|exclude|unless|round(?:ing)? down|whole outcome|fee\b", re.I)


DEFINITION = re.compile(r"^(?:Count|Credit|Use paid|Use the first|Only [a-z ]+ count|An? [A-Za-z0-9 ’'-]+ counts once)", re.I)


def _benign(s: str, req: dict) -> bool:
    """Restatements of CSV fields (budget, secondary limit) and outcome definitions."""
    if DEFINITION.search(s):
        return True
    rest = s
    budget = float(req["budget_usd"])
    for amt in re.findall(MONEY, s):
        if abs(_money(amt) - budget) < 0.01:
            rest = rest.replace("$" + amt, "")
    lim = req.get("secondary_limit_pct")
    if lim:
        rest = re.sub(r"\b%s(?:\.0+)?%%" % re.escape(str(float(lim)).rstrip("0").rstrip(".")), "", rest)
    return not re.search(r"\$\d|\d%|20\d\d-\d\d-\d\d|\b(?:ad|scope|delivery)_\d+", rest) and \
        not re.search(r"at least|at most|no more than|only if|require|defer|exclude|unless|round(?:ing)? down|must", rest, re.I)


def split_sentences(q: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z‘“])", q.strip()) if s]


def parse(req: dict) -> Intent:
    q = req["question"]
    family = next((n for n, p in FAMILIES if re.search(p, q)), None)
    if family is None:
        family = next((n for n, p in BODY_FAMILIES if re.search(p, q)), "bespoke")
    terms: list[Term] = []
    spans: list[tuple[int, int]] = []
    for kind, pat, affects, handled, fn in TERM_SPECS:
        ms = list(re.finditer(pat, q, re.I | re.M))
        if not ms:
            continue
        params = fn(ms[0], q) if fn else {}
        terms.append(Term(kind, affects, handled, ms[0].group(0)[:200], params))
        spans.extend(m.span() for m in ms)
    if any(t.kind == "block_projection" for t in terms):
        # A signed indivisible block is a single complete booking; the block handler covers it.
        terms = [t for t in terms if t.kind != "full_budget_alternatives"]
    if req.get("incentive_cost_usd") and not any(t.kind == "incentive" for t in terms):
        terms.append(Term("incentive", "allocation", True, "incentive_cost_usd column",
                          {"incentive_cost_usd": float(req["incentive_cost_usd"])}))
    # Sentences that look like constraints but overlap no recognized term.
    unparsed = []
    pos = 0
    for s in split_sentences(q):
        start = q.find(s, pos)
        end = start + len(s)
        pos = end
        covered = any(a < end and b > start for a, b in spans)
        if not covered and CONSTRAINT_HINT.search(s) and not _benign(s, req):
            unparsed.append(s)
    return Intent(req["case_id"], family, terms, unparsed)
