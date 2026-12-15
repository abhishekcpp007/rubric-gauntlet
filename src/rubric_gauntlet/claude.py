"""Thin wrapper over the Anthropic SDK: structured JSON calls and plain text calls."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MODEL = "claude-opus-5-5"
# Server-side fallback: if a request is declined by a safety classifier, the API
# re-runs it on a fallback model chosen by refusal category, inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeError(RuntimeError):
    pass


class ClaudeRefusal(ClaudeError):
    pass


def make_client() -> Any:
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover
        raise ClaudeError("Install the SDK first: pip install anthropic") from e
    # Credentials resolve from ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.Anthropic()


def _request(client: Any, *, model: str, effort: str, system: str, user: str,
             max_tokens: int, output_format: dict | None) -> Any:
    output_config: dict[str, Any] = {"effort": effort}
    if output_format is not None:
        output_config["format"] = output_format
    response = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config=output_config,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise ClaudeRefusal(f"request declined (category={category})")
    if response.stop_reason == "max_tokens":
        raise ClaudeError("response hit max_tokens before finishing")
    return response


def _text(response: Any) -> str:
    return "".join(b.text for b in response.content if b.type == "text")


def call_json(client: Any, *, model: str, effort: str, system: str, user: str,
              schema: dict, max_tokens: int = 16000) -> dict:
    """Call Claude with structured outputs; the reply is guaranteed to match `schema`."""
    response = _request(client, model=model, effort=effort, system=system, user=user,
                        max_tokens=max_tokens,
                        output_format={"type": "json_schema", "schema": schema})
    return json.loads(_text(response))


def call_text(client: Any, *, model: str, effort: str, system: str, user: str,
              max_tokens: int = 16000) -> str:
    response = _request(client, model=model, effort=effort, system=system, user=user,
                        max_tokens=max_tokens, output_format=None)
    return _text(response)
