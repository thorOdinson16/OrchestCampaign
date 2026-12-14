"""Data-access tools. Every lookup is a named tool that records its inputs,
returned source IDs and row count to a per-case trace (src/traces/<case_id>.jsonl)."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
TRACE_DIR = Path(__file__).resolve().parent / "traces"

_DBS = ["ab_tests", "ad_limits", "ads", "case_scopes", "delivery_report",
        "outcome_reports", "secondary_reports", "video_segment_metrics"]


class Store:
    """Loads all SQLite tables into memory once (the dataset is small)."""

    def __init__(self, dataset: Path = DATASET):
        self.dataset = dataset
        self.t: dict[str, list[dict]] = {}
        for name in _DBS:
            con = sqlite3.connect(f"file:{dataset / (name + '.sqlite')}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            self.t[name] = [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
            con.close()
        self.ads = {r["ad_id"]: r for r in self.t["ads"]}
        self.scopes = {r["scope_id"]: r for r in self.t["case_scopes"]}
        self._idx("delivery_report", "scope_id")
        self._idx("outcome_reports", "delivery_id")
        self._idx("secondary_reports", "delivery_id")
        self._idx("ab_tests", "delivery_id")
        self._idx("ab_tests", "comparison_id")
        self._idx("video_segment_metrics", "delivery_id")
        self._idx("ad_limits", "scope_id")
        self._idx("case_scopes", "case_id")
        self.deliveries = {r["delivery_id"]: r for r in self.t["delivery_report"]}
        self._briefs = self._load_briefs()

    def _idx(self, table: str, key: str):
        idx: dict = {}
        for r in self.t[table]:
            idx.setdefault(r[key], []).append(r)
        setattr(self, f"by_{table}_{key}", idx)

    def _load_briefs(self) -> dict[str, dict]:
        out = {}
        for p in sorted((self.dataset / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if m:
                out[m.group(0)] = {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "text": text}
        return out


def load_requests(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Tools:
    """Per-case tool facade. All evidence retrieval goes through here so the trace is complete."""

    def __init__(self, store: Store, case_id: str, trace: bool = True):
        self.s = store
        self.case_id = case_id
        self.calls: list[dict] = []
        self.trace = trace

    def _log(self, tool: str, args: dict, rows: list[dict], id_key: str | None):
        ids = [r.get(id_key) for r in rows] if id_key else []
        self.calls.append({"ts": time.time(), "tool": tool, "args": args,
                           "n_rows": len(rows), "source_ids": ids})
        return rows

    def flush(self, extra: list[dict] | None = None):
        if not self.trace:
            return
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        with open(TRACE_DIR / f"{self.case_id}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.calls + (extra or []):
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # ---- tools -------------------------------------------------------------
    def get_brief(self, campaign_id: str) -> dict | None:
        b = self.s._briefs.get(campaign_id)
        self._log("get_brief", {"campaign_id": campaign_id}, [dict(b, campaign_id=campaign_id)] if b else [], "campaign_id")
        if b:
            self.calls[-1]["brief_path"] = b["path"]
        return b

    def get_scopes(self, case_id: str) -> list[dict]:
        rows = self.s.by_case_scopes_case_id.get(case_id, [])
        return self._log("get_scopes", {"case_id": case_id}, rows, "scope_id")

    def get_deliveries(self, scope_id: str) -> list[dict]:
        rows = self.s.by_delivery_report_scope_id.get(scope_id, [])
        return self._log("get_deliveries", {"scope_id": scope_id}, rows, "delivery_id")

    def get_outcomes(self, delivery_id: str) -> list[dict]:
        rows = self.s.by_outcome_reports_delivery_id.get(delivery_id, [])
        return self._log("get_outcomes", {"delivery_id": delivery_id}, rows, "report_id")

    def get_secondary(self, delivery_id: str) -> list[dict]:
        rows = self.s.by_secondary_reports_delivery_id.get(delivery_id, [])
        return self._log("get_secondary", {"delivery_id": delivery_id}, rows, "report_id")

    def get_ad_limits(self, scope_id: str) -> list[dict]:
        rows = self.s.by_ad_limits_scope_id.get(scope_id, [])
        return self._log("get_ad_limits", {"scope_id": scope_id}, rows, "limit_id")

    def get_ab_test(self, delivery_id: str) -> list[dict]:
        rows = self.s.by_ab_tests_delivery_id.get(delivery_id, [])
        return self._log("get_ab_test", {"delivery_id": delivery_id}, rows, "comparison_id")

    def get_ab_arms(self, comparison_id: str) -> list[dict]:
        rows = self.s.by_ab_tests_comparison_id.get(comparison_id, [])
        return self._log("get_ab_arms", {"comparison_id": comparison_id}, rows, "delivery_id")

    def get_video_segments(self, delivery_id: str) -> list[dict]:
        rows = self.s.by_video_segment_metrics_delivery_id.get(delivery_id, [])
        return self._log("get_video_segments", {"delivery_id": delivery_id}, rows, "segment_report_id")

    def get_creative(self, ad_id: str) -> dict | None:
        a = self.s.ads.get(ad_id)
        self._log("get_creative", {"ad_id": ad_id}, [a] if a else [], "ad_id")
        return a
