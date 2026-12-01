"""Part D task 1: reliable client for the chat-completion API.

call_llm(messages, temperature=0.0, max_tokens=300) -> text
  - mock by default (mock_llm.post); LLM_MODE=live switches to requests.post
  - retries on 429 only (max 3, BASE_DELAY * 2**n); raises on 400/401/404
  - notes when finish_reason == "length"
Never put an API key in this file; read it from the environment.

Live mode (optional, never used in grading): set LLM_MODE=live and export the key as
OPENROUTER_API_KEY; the payload then names config.LIVE_MODEL_NAME (a free OpenRouter model).
Keep the key in a .env file that is listed in .gitignore and load it into your shell yourself
(for example `set -a; source .env; set +a`).
"""
import logging
import os
import time

import mock_llm

from config import LIVE_MODEL_NAME, MODEL_NAME

BASE_DELAY = 0.05
MAX_RETRIES = 3
API_KEY_ENV = "OPENROUTER_API_KEY"
MOCK_KEY = "mock-key"  # the mock only needs a non-empty bearer token; it is not a secret

log = logging.getLogger(__name__)

# Bookkeeping so callers and demos can see what happened without changing the return type.
LAST_CALL = {"status_code": None, "finish_reason": None, "retries": 0}
STATS = {"rate_limited_recovered": 0, "length_truncations": 0}


class LLMError(Exception):
    """The API refused the request (400, 401, 404), kept rate-limiting, or answered unexpectedly."""

    def __init__(self, status_code, message):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the cumulative counters in STATS (call before an independent run)."""
    STATS.update(rate_limited_recovered=0, length_truncations=0)


def _live():
    """True when LLM_MODE=live selects the real endpoint instead of the offline mock."""
    return os.environ.get("LLM_MODE", "").lower() == "live"


def _post(url, headers, payload):
    """Send one request through mock_llm.post, or requests.post in live mode."""
    if _live():
        import requests  # only needed for the optional real endpoint
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def _headers():
    """Authorization and Content-Type headers; the key comes from the environment in live mode."""
    key = os.environ.get(API_KEY_ENV, "") if _live() else MOCK_KEY
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def call_llm(messages, temperature=0.0, max_tokens=300, *, url=None, headers=None):
    """Send chat messages and return the reply text.

    Retries only on HTTP 429, at most MAX_RETRIES times, waiting BASE_DELAY * 2**n seconds
    before retry number n (n = 0, 1, 2). Raises LLMError at once on 400, 401, 404 or any other
    non-200 status. Logs a warning when finish_reason is "length" (the reply was cut off).
    `url` and `headers` override the defaults; they exist so the demonstrations can send a
    deliberately wrong request through the same code path.
    """
    payload = {"model": LIVE_MODEL_NAME if _live() else MODEL_NAME, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    url = url or mock_llm.URL
    headers = _headers() if headers is None else headers

    retries = 0
    while True:
        resp = _post(url, headers, payload)
        if resp.status_code == 429 and retries < MAX_RETRIES:
            time.sleep(BASE_DELAY * 2 ** retries)
            retries += 1
            continue
        break

    LAST_CALL.update(status_code=resp.status_code, finish_reason=None, retries=retries)
    if resp.status_code != 200:
        try:
            detail = resp.json()["error"]["message"]
        except (KeyError, TypeError, ValueError):
            detail = "unexpected response"
        raise LLMError(resp.status_code, detail)

    STATS["rate_limited_recovered"] += retries
    choice = resp.json()["choices"][0]
    LAST_CALL["finish_reason"] = choice["finish_reason"]
    if choice["finish_reason"] == "length":
        STATS["length_truncations"] += 1
        log.warning("reply was cut off at max_tokens=%s (finish_reason='length')", max_tokens)
    return choice["message"]["content"]
