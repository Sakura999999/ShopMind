"""Exact evidence shared by current and conditional email intents."""

from typing import Any, Sequence

MAX_QUOTE_CHARS = 300


def quote_span(
    text: str,
    value: Any,
    used_spans: Sequence[tuple[int, int]] = (),
    *,
    require_unique: bool = False,
    trim: bool = True,
) -> tuple[tuple[int, int] | None, str | None]:
    """Return half-open character offsets or a fixed, non-sensitive reason."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "missing"
    if not isinstance(text, str) or not isinstance(value, str):
        return None, "malformed"
    quote = value.strip() if trim else value
    if len(quote) > MAX_QUOTE_CHARS:
        return None, "too_long"
    start = text.find(quote)
    if start < 0:
        return None, "not_found"
    if require_unique and text.find(quote, start + 1) >= 0:
        return None, "ambiguous"
    end = start + len(quote)
    if any(start < right and left < end for left, right in used_spans):
        return None, "overlap"
    return (start, end), None
