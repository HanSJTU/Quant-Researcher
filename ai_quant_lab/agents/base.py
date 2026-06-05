"""LLM SDK wrapper — supports multiple providers.

Routes to the correct backend based on `settings.llm_provider`:

- ``anthropic`` (default) — Claude via the Anthropic SDK
- ``openai`` — OpenAI-compatible APIs (DeepSeek, OpenAI, etc.)

Centralizes:
    - retries with exponential backoff on transient errors
    - extracting the first JSON object from a response
    - prompt caching on Anthropic (not available on OpenAI route)

Every other agent module talks to the LLM exclusively through `call_claude`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

from ai_quant_lab.config import settings


@dataclass(frozen=True)
class AgentMessage:
    role: str  # "user" or "assistant"
    content: str


@dataclass(frozen=True)
class AgentResponse:
    text: str
    usage: dict[str, int]
    model: str
    stop_reason: str | None = None


_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def extract_first_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a response.

    Tries direct json.loads first, then strips markdown fences, then matches
    the first {...} block. Raises ValueError if nothing parses.
    """
    cleaned = text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Found JSON-like block but could not parse: {exc}") from exc

    raise ValueError(f"No JSON object found in response:\n{cleaned[:500]}")


# ── Provider implementations ─────────────────────────────────────────────


def _call_anthropic(
    system: str,
    messages: Sequence[AgentMessage],
    *,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.4,
    cache_system: bool = True,
    max_retries: int = 3,
) -> AgentResponse:
    """Call Claude via the Anthropic SDK."""
    api_key = settings.require_api_key()
    try:
        from anthropic import Anthropic  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Install the SDK: pip install anthropic") from exc

    client = Anthropic(api_key=api_key)
    use_model = model or settings.model

    system_blocks: list[dict[str, Any]]
    if cache_system:
        system_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    else:
        system_blocks = [{"type": "text", "text": system}]

    api_messages = [{"role": m.role, "content": m.content} for m in messages]

    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=use_model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_blocks,
                messages=api_messages,
            )
            text = "".join(
                block.text for block in response.content if getattr(block, "type", "") == "text"
            )
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_tokens": getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                "cache_creation_tokens": getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
            }
            return AgentResponse(
                text=text,
                usage=usage,
                model=response.model,
                stop_reason=response.stop_reason,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == max_retries - 1:
                break
            time.sleep(delay)
            delay *= 2.0

    raise RuntimeError(f"Anthropic call failed after {max_retries} attempts: {last_error}")


def _call_openai(
    system: str,
    messages: Sequence[AgentMessage],
    *,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.4,
    max_retries: int = 3,
) -> AgentResponse:
    """Call an OpenAI-compatible API (DeepSeek, OpenAI, etc.)."""
    api_key = settings.require_api_key()
    base_url = settings.llm_base_url
    try:
        from openai import OpenAI  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Install the SDK: pip install openai") from exc

    client = OpenAI(api_key=api_key, base_url=base_url)
    use_model = model or settings.model

    api_messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    api_messages.extend({"role": m.role, "content": m.content} for m in messages)

    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=use_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=api_messages,
            )
            choice = response.choices[0]
            text = choice.message.content or ""

            usage_data = getattr(response, "usage", None)
            usage = {
                "input_tokens": getattr(usage_data, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(usage_data, "completion_tokens", 0) or 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            }
            return AgentResponse(
                text=text,
                usage=usage,
                model=response.model,
                stop_reason=getattr(choice, "finish_reason", None),
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == max_retries - 1:
                break
            time.sleep(delay)
            delay *= 2.0

    raise RuntimeError(f"OpenAI call failed after {max_retries} attempts: {last_error}")


# ── Public API ───────────────────────────────────────────────────────────


def call_claude(
    system: str,
    messages: Sequence[AgentMessage],
    *,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.4,
    cache_system: bool = True,
    max_retries: int = 3,
) -> AgentResponse:
    """Call the configured LLM provider with retries.

    The function signature is provider-agnostic.  When ``settings.llm_provider``
    is ``"openai"`` (e.g. DeepSeek) the ``cache_system`` parameter is silently
    ignored since OpenAI-compatible APIs don't support Anthropic's prompt
    caching.

    Args:
        system: System prompt.
        messages: User/assistant turns.
        model: Override the configured model.
        max_tokens: Output budget.
        temperature: Sampling temperature.
        cache_system: Whether to apply ephemeral caching (Anthropic only).
        max_retries: Number of retries on transient API errors.

    Returns:
        AgentResponse with the text, usage dict, and model id.

    Raises:
        RuntimeError: if no API key is configured or all retries fail.
        ImportError: if the required SDK package is not installed.
    """
    provider = settings.llm_provider.lower()

    if provider == "openai":
        return _call_openai(
            system=system,
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
        )

    # Default: Anthropic
    return _call_anthropic(
        system=system,
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        cache_system=cache_system,
        max_retries=max_retries,
    )
