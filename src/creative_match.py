"""Deterministic match between a stated creative requirement and an ad's creative text.

Scores token overlap between the requirement and the ad's media filename slug (weighted x2)
and copy, with light stemming. "no X" / "without X" in the requirement penalizes ads that
contain X. Returns the matched words so the plan can cite the line of copy or media name.
"""
from __future__ import annotations

import re

STOP = set("a an the and or with of to for use creative copy wording visual video still message image "
           "on in at your you is are be".split())
NEG = re.compile(r"\b(?:no|without|not)\s+([a-z0-9-]+)", re.I)


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
        w = w[:-1]  # getting -> gett -> get
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]  # browse -> brows (matches browsing -> brows)
    return w


def tokens(s: str | None) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in STOP and len(w) > 1}


def slug(media_path: str) -> str:
    name = (media_path or "").split("/")[-1].rsplit(".", 1)[0]
    return re.sub(r"[-_]?\d{6,}.*$", "", name)  # drop the numeric asset id


def score(requirement: str, ad: dict) -> dict:
    negated = {stem(w) for n in NEG.findall(requirement) for w in re.split(r"-", n.lower())}
    req = tokens(NEG.sub(" ", requirement)) - negated
    s_tok, c_tok = tokens(slug(ad.get("media_path", "")).replace("-", " ")), tokens(ad.get("ad_copy"))
    hit_slug, hit_copy = req & s_tok, req & c_tok
    neg_hits = negated & (s_tok | c_tok)
    total = 2 * len(hit_slug) + len(hit_copy) - 3 * len(neg_hits)
    return {"ad_id": ad["ad_id"], "score": total, "slug_matches": sorted(hit_slug),
            "copy_matches": sorted(hit_copy), "negated_present": sorted(neg_hits)}


def pick(requirement: str, ads: list[dict]) -> tuple[list[str], list[dict], bool]:
    """Return (ad_ids that satisfy the requirement, per-ad scores, ambiguous flag)."""
    scored = sorted((score(requirement, a) for a in ads), key=lambda x: -x["score"])
    if not scored or scored[0]["score"] <= 0:
        return [], scored, False
    top = scored[0]["score"]
    winners = [x["ad_id"] for x in scored if x["score"] == top]
    return winners, scored, len(winners) > 1
