"""User-facing text scrubbing for AI provider and model identities.

The product does not name which LLM vendor or model produced a summary: the
reader is told only that it was made from the video transcript. Provider and
model names are still written to the server log and stored in the database
(``TranscriptSummary.model_name``), where they are needed for debugging and for
cache invalidation -- this module is applied at the boundary where text becomes
an API response or page copy, not at the boundary where it becomes a log line.
"""
from __future__ import annotations

import re

#: One neutral phrase replaces any vendor/model identity in user-facing copy.
NEUTRAL_SOURCE_LABEL = "Made from the full video transcript."

#: Vendor names and model identifiers that must never reach the UI.
_PROVIDER_PATTERNS = (
    # Model identifiers first: "openai/gpt-oss-120b" must not be split by the
    # bare-vendor rule below into "[the AI model]/gpt-oss-120b".
    re.compile(r"\b[\w.-]*(?:gpt|llama|mixtral|mistral|whisper|claude|gemini)[\w./:-]*\b", re.IGNORECASE),
    re.compile(r"\b(?:groq|openai|anthropic|cohere)\b", re.IGNORECASE),
)

_PROVIDER_REPLACEMENT = "the AI model"


def scrub_provider_names(text: str | None) -> str | None:
    """Replace vendor and model names in `text` with a neutral phrase.

    Returns the input unchanged when it is empty or ``None`` so callers can pass
    optional error messages straight through.
    """
    if not text:
        return text
    scrubbed = str(text)
    for pattern in _PROVIDER_PATTERNS:
        scrubbed = pattern.sub(_PROVIDER_REPLACEMENT, scrubbed)
    # Collapse the runs a replaced "Groq / LLM" style phrase leaves behind.
    scrubbed = re.sub(
        rf"(?:{re.escape(_PROVIDER_REPLACEMENT)})(?:\s*[/,]\s*(?:{re.escape(_PROVIDER_REPLACEMENT)}|LLM))+",
        _PROVIDER_REPLACEMENT,
        scrubbed,
    )
    return scrubbed
