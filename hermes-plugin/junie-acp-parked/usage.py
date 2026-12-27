"""Usage validation and OpenAI-compatible usage synthesis for Junie ACP.

Measured on Junie CLI 26.12.2:
  * ``usage_update`` frames carry single-request context occupancy:
    ``{"used": int, "size": int, "cost": {"amount": float, "currency": "USD"}}``
  * ``session/prompt`` result carries cumulative per-prompt consumption:
    ``{"inputTokens", "outputTokens", "totalTokens", "cachedReadTokens", "cachedWriteTokens"}``

Because ``result.usage`` sums across internal tool hops while ``usage_update.used``
measures current context occupancy, we prefer the validated ``usage_update.used``
as ``prompt_tokens`` (with explicit ``prompt_tokens_source`` provenance), falling
back to a CJK-aware text estimate when absent. The session layer supplies a
merged turn snapshot (per-turn peak (``used``, ``size``) from the frame that
set the peak + latest ``cost``) so ``prompt_tokens`` does not regress across
internal hops or tool batches; when no fresh frame arrives, the last valid
frame is carried forward. ``size`` is also exposed as ``context_length`` on
the usage object for observability (Hermes Core resolves the footer
denominator from the context compressor, not from per-completion usage). Raw server-reported consumption and cost are
attached on ``junie_usage`` for honest observability.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any


def _valid_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0.0 and value.is_integer():
        return int(value)
    return None


def _valid_nonneg_num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) >= 0.0:
        return float(value)
    return None


def estimate_tokens(text: str | None) -> int:
    """Simple CJK-aware token estimate used only when server occupancy is absent."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    other = len(text) - cjk
    return max(1, math.ceil(cjk * 1.1 + other / 4.0))


def parse_usage_update(update: Any) -> dict[str, Any] | None:
    """Validate one Junie ``usage_update`` frame; fail closed to ``None``."""
    if not isinstance(update, dict):
        return None
    used = _valid_nonneg_int(update.get("used"))
    size = _valid_nonneg_int(update.get("size"))
    if used is None or size is None or size <= 0 or used > size * 2:
        return None
    out: dict[str, Any] = {"used": used, "size": size}
    cost = update.get("cost")
    if isinstance(cost, dict):
        amount = _valid_nonneg_num(cost.get("amount"))
        currency = str(cost.get("currency") or "").strip()
        if amount is not None and currency:
            out["cost"] = {"amount": amount, "currency": currency}
    return out


def parse_result_usage(result: Any) -> dict[str, int] | None:
    """Validate ``session/prompt`` result ``usage`` dict."""
    if not isinstance(result, dict):
        return None
    raw = result.get("usage")
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, int] = {}
    for key in ("inputTokens", "outputTokens", "totalTokens", "cachedReadTokens", "cachedWriteTokens"):
        if key in raw:
            val = _valid_nonneg_int(raw.get(key))
            if val is None:
                return None
            parsed[key] = val
    return parsed or None


def build_completion_usage(
    *,
    prompt_text: str,
    completion_text: str,
    last_usage_update: dict[str, Any] | None,
    result_usage: dict[str, int] | None,
) -> tuple[SimpleNamespace, dict[str, Any] | None]:
    """Return ``(openai_usage_ns, junie_usage_obs)``."""
    if last_usage_update is not None:
        prompt_tokens = int(last_usage_update["used"])
        prompt_source = "usage_update_used"
    else:
        prompt_tokens = estimate_tokens(prompt_text)
        prompt_source = "local_estimate"

    if result_usage is not None and "outputTokens" in result_usage:
        completion_tokens = int(result_usage["outputTokens"])
        completion_source = "result_output_tokens"
    else:
        completion_tokens = estimate_tokens(completion_text)
        completion_source = "local_estimate"

    usage_kwargs: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_source": prompt_source,
        "completion_tokens_source": completion_source,
        "estimated": prompt_source == "local_estimate" or completion_source == "local_estimate",
    }

    if result_usage is not None:
        cached = result_usage.get("cachedReadTokens")
        if cached is not None and cached > 0:
            usage_kwargs["prompt_tokens_details"] = SimpleNamespace(
                cached_tokens=min(prompt_tokens, cached),
            )

    # Expose the server-reported window as context_length for observability.
    # Hermes Core does not read per-completion usage for the footer
    # denominator (it uses the context compressor's resolved window), so
    # this is informational only and never substitutes for a Core-side pin.
    if last_usage_update is not None:
        size = last_usage_update.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            usage_kwargs["context_length"] = size

    obs: dict[str, Any] | None = None
    if last_usage_update is not None or result_usage is not None:
        obs = {
            "is_billing_usage": False,
            "context": dict(last_usage_update) if last_usage_update else None,
            "prompt_result": dict(result_usage) if result_usage else None,
        }
    return SimpleNamespace(**usage_kwargs), obs
