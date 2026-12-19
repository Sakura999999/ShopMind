"""Compact V7 prompt for email classification, reusing the V6 builder."""

from typing import Optional

from core.email_intent_guidance import local_guidance
from core.email_intent_prompt_v6 import build_v6_prompt


_V7_RULES = """V7 rules:
- Classify a clear request even if very short or missing an order ID. A specific shipping problem without a matching code is logistics/other.
- Pure greetings, pitches, reports and automated order confirmations without a support request are out_of_scope. A signature alone or unresolved reference is needs_review. Preserve genuine risks.
- Check each clause. Put the explicit requested action first within its category, then independently supported causes and cross-category requests. Require distinct verbatim evidence. Omit conditional fallback remedies and never mix other with specific codes.
- The following distinctions apply only when supported by the current body."""


def build_v7_prompt(
    mapping: str,
    text: str,
    subject: Optional[str],
    language: Optional[str],
    policy_prompt: Optional[str],
    reply_context: Optional[str],
    candidate_hints: str,
) -> str:
    trusted_mapping = f"{mapping}\n{_V7_RULES}"
    if not candidate_hints:
        guidance = local_guidance(text)
        if guidance:
            trusted_mapping = f"{trusted_mapping}\n{guidance}"
    return build_v6_prompt(
        trusted_mapping, text, subject, language, policy_prompt, reply_context, candidate_hints,
    )
