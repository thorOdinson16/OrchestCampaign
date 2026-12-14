"""Runtime configuration. Secrets come from the environment or src/.env (never committed)."""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ without overriding variables already set.
    Values are never printed or logged."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Key location: repo-root .env first, then src/.env as a fallback.
_load_dotenv(REPO_ROOT / ".env")
_load_dotenv(CODE_DIR / ".env")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
# Default model: intent fallback, image/video captions (accepts image input), plan text.
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna")
# Optional stronger model, used only when an intent parse from OPENAI_MODEL fails validation.
OPENAI_MODEL_STRONG = os.environ.get("OPENAI_MODEL_STRONG", "")

# Responses API reasoning effort per task.
REASONING_EFFORT = {
    "intent": "low",
    "caption": "low",
    "creative": "low",
    "rationale": "none",
    "rationale_retry": "low",
}
TEMPERATURE = 0  # dropped automatically if the model rejects it; the disk cache keeps reruns stable

# USD per 1M tokens: (input, output). Verify against the account's pricing page before reporting.
PRICES_PER_MTOK = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6-sol": (2.00, 10.00),
}

CACHE_DIR = CODE_DIR / "cache" / "llm"
TRACE_DIR = CODE_DIR / "traces"
