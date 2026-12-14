"""Minimal OpenAI Responses API client: disk cache keyed by prompt hash, usage accounting.

No SDK dependency (urllib only). If no API key is set, `available()` is False and callers
use their deterministic templates.
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import config

API_URL = "https://api.openai.com/v1/responses"


RUN_ID = time.strftime("run-%Y%m%dT%H%M%S")
_SECRET = re.compile(r"sk-[A-Za-z0-9_\-]{4,}|Bearer\s+\S+")


def redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text or "")


class Usage:
    def __init__(self):
        self.by_model = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                             "cache_hits": 0, "cached_input_tokens": 0, "cached_output_tokens": 0,
                                             "by_task": defaultdict(int)})
        self.cache_sources: dict[str, int] = defaultdict(int)  # run id that created each cached entry
        self.rejected_params: dict[str, set] = defaultdict(set)
        self.rejection_messages: list[str] = []
        self.errors: list[str] = []
        self.empty_outputs = 0

    def add(self, model: str, task: str, inp: int, out: int, cached: bool, source_run: str = ""):
        m = self.by_model[model]
        m["by_task"][task] += 1
        if cached:
            m["cache_hits"] += 1
            m["cached_input_tokens"] += inp
            m["cached_output_tokens"] += out
            self.cache_sources[source_run or "unknown"] += 1
        else:
            m["calls"] += 1
            m["input_tokens"] += inp
            m["output_tokens"] += out


USAGE = Usage()
CALL_LOG: list[dict] = []  # effective parameters per call; the writer moves these into the case trace
_temperature_ok: dict[str, bool] = {}
_effort_override: dict[str, str] = {}   # model -> effort to use after "none" was rejected
MIN_TOKENS_WITH_REASONING = 1200


def _err_text(msg: str) -> str:
    try:
        return redact(json.loads(msg).get("error", {}).get("message", msg))[:200]
    except (ValueError, AttributeError):
        return redact(" ".join(msg.split()))[:200]


def available() -> bool:
    return bool(config.OPENAI_API_KEY)


def _cache_path(key: str) -> Path:
    return config.CACHE_DIR / key[:2] / f"{key}.json"


def _post(body: dict) -> dict:
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def _output_text(resp: dict) -> str:
    if isinstance(resp.get("output_text"), str):
        return resp["output_text"]
    parts = []
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
    return "".join(parts)


def image_part(path: Path) -> dict:
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def complete(task: str, system: str, user: str | list, model: str | None = None,
             max_output_tokens: int = 400, cache_salt: str = "") -> str:
    """Return the model's text. `user` may be a string or a list of input content parts."""
    model = model or config.OPENAI_MODEL
    effort = config.REASONING_EFFORT.get(task, "low")
    key_src = json.dumps({"m": model, "e": effort, "s": system, "u": user, "salt": cache_salt}, sort_keys=True)
    key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
    cp = _cache_path(key)
    if cp.exists():
        rec = json.loads(cp.read_text(encoding="utf-8"))
        USAGE.add(model, task, rec["input_tokens"], rec["output_tokens"], cached=True,
                  source_run=rec.get("run_id", "unknown"))
        CALL_LOG.append({"task": task, "cached": True, "cache_key": key[:16], "source_run": rec.get("run_id"),
                         "requested_model": model, "served_model": rec.get("served_model"),
                         "params": rec.get("params"), "input_tokens": rec["input_tokens"],
                         "output_tokens": rec["output_tokens"]})
        return rec["text"]
    if not available():
        raise RuntimeError("OPENAI_API_KEY not set")

    content = user if isinstance(user, list) else [{"type": "input_text", "text": user}]
    body = {"model": model, "instructions": system,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens}
    effort = _effort_override.get(model, effort) if effort == "none" else effort
    if effort:
        body["reasoning"] = {"effort": effort}
        if effort != "none":
            body["max_output_tokens"] = max(max_output_tokens, MIN_TOKENS_WITH_REASONING)
    if _temperature_ok.get(model, True):
        body["temperature"] = config.TEMPERATURE

    for attempt in range(4):
        try:
            resp = _post(body)
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if e.code == 400 and "temperature" in msg and "temperature" in body:
                _temperature_ok[model] = False
                USAGE.rejected_params[model].add("temperature")
                USAGE.rejection_messages.append(_err_text(msg))
                body.pop("temperature")
                continue
            if e.code == 400 and "reasoning" in msg and body.get("reasoning", {}).get("effort") == "none":
                # Do not drop reasoning (the default effort can consume the whole output budget):
                # step up to "low" with a larger output budget, for this and later calls.
                _effort_override[model] = "low"
                USAGE.rejected_params[model].add("reasoning.effort=none")
                USAGE.rejection_messages.append(_err_text(msg))
                body["reasoning"] = {"effort": "low"}
                body["max_output_tokens"] = max(body["max_output_tokens"], MIN_TOKENS_WITH_REASONING)
                continue
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            err = redact(f"OpenAI error {e.code}: {msg[:300]}")
            USAGE.errors.append(err)
            raise RuntimeError(err) from None
        except urllib.error.URLError as e:
            if attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            err = redact(f"network error: {e}")
            USAGE.errors.append(err)
            raise RuntimeError(err) from None
    else:
        raise RuntimeError("OpenAI request failed after retries")
    usage = resp.get("usage", {})
    inp, out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    text = _output_text(resp).strip()
    USAGE.add(model, task, inp, out, cached=False)
    if not text and resp.get("status") == "incomplete" and body["max_output_tokens"] < 4 * MIN_TOKENS_WITH_REASONING:
        # Output budget spent on reasoning: retry once with a larger budget (tokens of both calls are counted).
        body["max_output_tokens"] = 4 * MIN_TOKENS_WITH_REASONING
        resp = _post(body)
        usage = resp.get("usage", {})
        i2, o2 = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        USAGE.add(model, task, i2, o2, cached=False)
        inp, out, text = inp + i2, out + o2, _output_text(resp).strip()
    params = {k: body[k] for k in ("reasoning", "temperature", "max_output_tokens") if k in body}
    CALL_LOG.append({"task": task, "cached": False, "cache_key": key[:16], "run_id": RUN_ID,
                     "requested_model": model, "served_model": resp.get("model"), "status": resp.get("status"),
                     "params": params, "input_tokens": inp, "output_tokens": out, "empty": not text})
    if not text:
        USAGE.empty_outputs += 1
        return ""  # never cache an empty response
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({"model": model, "task": task, "text": text, "input_tokens": inp, "output_tokens": out,
                              "run_id": RUN_ID, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "served_model": resp.get("model"), "params": params},
                             ensure_ascii=False), encoding="utf-8")
    return text


def _cost(model: str, inp: int, out: int) -> float:
    pin, pout = config.PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return inp / 1e6 * pin + out / 1e6 * pout


def usage_report_md(n_requests: int, mode: str, extra: dict | None = None) -> str:
    n = max(n_requests, 1)
    out = ["# Token usage and cost", "",
           f"This report describes the run that produced the submitted `output.csv`.", "",
           f"- Run id: `{RUN_ID}`",
           f"- Run mode: `{mode}`",
           f"- Requests in run: {n_requests}",
           "- Provider: OpenAI (Responses API). Prices: USD per 1M tokens, from `src/config.py`.", ""]
    if extra:
        out += [f"- {k}: {v}" for k, v in extra.items()] + [""]
    out += ["## Tokens spent in this run (live API calls)", "",
            "| model | API calls | input tokens | output tokens | total tokens | $/1M in | $/1M out | est. cost (USD) |",
            "|---|---|---|---|---|---|---|---|"]
    t_live = {"calls": 0, "in": 0, "out": 0, "cost": 0.0}
    t_cache = {"hits": 0, "in": 0, "out": 0, "cost": 0.0}
    for model, m in sorted(USAGE.by_model.items()):
        pin, pout = config.PRICES_PER_MTOK.get(model, (0.0, 0.0))
        c = _cost(model, m["input_tokens"], m["output_tokens"])
        out.append(f"| {model} | {m['calls']} | {m['input_tokens']} | {m['output_tokens']} | "
                   f"{m['input_tokens'] + m['output_tokens']} | {pin:.2f} | {pout:.2f} | {c:.4f} |")
        t_live["calls"] += m["calls"]; t_live["in"] += m["input_tokens"]; t_live["out"] += m["output_tokens"]; t_live["cost"] += c
        cc = _cost(model, m["cached_input_tokens"], m["cached_output_tokens"])
        t_cache["hits"] += m["cache_hits"]; t_cache["in"] += m["cached_input_tokens"]; t_cache["out"] += m["cached_output_tokens"]; t_cache["cost"] += cc
    out.append(f"| **total** | {t_live['calls']} | {t_live['in']} | {t_live['out']} | {t_live['in'] + t_live['out']} | | | {t_live['cost']:.4f} |")
    out += ["", "## Responses served from the disk cache", "",
            "Cached responses add no tokens to this run, but they were paid for by the run that created them. "
            "Their original token counts are listed so the cost of the submitted output is not understated.", "",
            "| model | cache hits | original input tokens | original output tokens | original est. cost (USD) |",
            "|---|---|---|---|---|"]
    for model, m in sorted(USAGE.by_model.items()):
        if m["cache_hits"]:
            out.append(f"| {model} | {m['cache_hits']} | {m['cached_input_tokens']} | {m['cached_output_tokens']} | "
                       f"{_cost(model, m['cached_input_tokens'], m['cached_output_tokens']):.4f} |")
    out.append(f"| **total** | {t_cache['hits']} | {t_cache['in']} | {t_cache['out']} | {t_cache['cost']:.4f} |")
    if USAGE.cache_sources:
        out += ["", "Cached entries by originating run: " + ", ".join(f"`{k}` x{v}" for k, v in sorted(USAGE.cache_sources.items()))]
    import captions as _caps
    pre = defaultdict(lambda: [0, 0, 0, 0.0])
    for c in _caps.load().values():
        for call in c.get("llm_calls") or []:
            run = call.get("run_id") or call.get("source_run") or "unknown"
            if call.get("cached"):
                continue
            r = pre[(call.get("requested_model"), run)]
            r[0] += 1; r[1] += call["input_tokens"]; r[2] += call["output_tokens"]
            r[3] += _cost(call.get("requested_model"), call["input_tokens"], call["output_tokens"])
    if pre:
        out += ["", "## Precomputed captions (src/captions.json)", "",
                "Captions are made once by `python src/captions.py` and read from `src/captions.json`. "
                "Their tokens were spent in the run that created them:", "",
                "| model | originating run | caption calls | input tokens | output tokens | est. cost (USD) |", "|---|---|---|---|---|---|"]
        for (m_, run), (n_, i_, o_, c_) in sorted(pre.items()):
            out.append(f"| {m_} | `{run}` | {n_} | {i_} | {o_} | {c_:.4f} |")
            t_cache["in"] += i_; t_cache["out"] += o_; t_cache["cost"] += c_
    calls_by_task = defaultdict(int)
    for m in USAGE.by_model.values():
        for k, v in m["by_task"].items():
            calls_by_task[k] += v
    all_tokens = t_live["in"] + t_live["out"] + t_cache["in"] + t_cache["out"]
    all_cost = t_live["cost"] + t_cache["cost"]
    out += ["", "## Totals", "",
            f"- Model calls (live + cached) by task: " + (", ".join(f"{k}: {v}" for k, v in sorted(calls_by_task.items())) or "none"),
            f"- Tokens spent in this run: {t_live['in'] + t_live['out']} (avg {(t_live['in'] + t_live['out']) / n:.1f} per request)",
            f"- Tokens behind the output including cached entries and precomputed captions: {all_tokens} (avg {all_tokens / n:.1f} per request)",
            f"- Estimated cost of this run: ${t_live['cost']:.4f} (${t_live['cost'] / n:.6f} per request)",
            f"- Estimated cost including cached entries and precomputed captions: ${all_cost:.4f} (${all_cost / n:.6f} per request)"]
    if USAGE.rejected_params:
        out += ["", "Request parameters rejected by the API and dropped: " +
                "; ".join(f"{m}: {', '.join(sorted(v))}" for m, v in USAGE.rejected_params.items())]
    if USAGE.rejection_messages:
        out += ["", f"First rejection message (redacted): {USAGE.rejection_messages[0]}"]
    if USAGE.empty_outputs:
        out += ["", f"Empty model outputs (not cached; rationale fell back to the template): {USAGE.empty_outputs}"]
    if USAGE.errors:
        out += ["", f"API errors (redacted): {len(USAGE.errors)}; first: {USAGE.errors[0]}"]
    if not USAGE.by_model:
        out += ["", "No model calls were made in this run (template-only mode)."]
    return "\n".join(out) + "\n"
