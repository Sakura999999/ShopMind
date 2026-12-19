"""Compact V8 prompt for email classification, reusing V7 rules and the V6 builder."""

from typing import Optional

from core.email_intent_guidance import local_guidance
from core.email_intent_prompt_v6 import build_v6_prompt
from core.email_intent_prompt_v7 import _V7_RULES


_V8_RULES = """V8 rules:
- Inspect each clause and each distinct product or order item separately; extract independently supported actions and causes.
- Within the same category, place explicit actions before causes. Exclude hypotheticals, denials, alternatives, and quoted or previous history.
- Genuine risk always ranks highest. An already-filed bank dispute takes precedence over generic fraud.
- Ordinary waiting does not mean delay. In a complaint, a product not performing as expected is quality_defect.
- An exchange request does not automatically add a return or return_instructions request.
- Include "intent_roles": {"<intent code>": "request|cause|risk"} for each concrete intent. Use request for what the customer wants, cause for a supporting problem and risk only for genuine high-risk intents.
"""


def build_v8_prompt(
    mapping: str,
    text: str,
    subject: Optional[str],
    language: Optional[str],
    policy_prompt: Optional[str],
    reply_context: Optional[str],
    candidate_hints: str,
) -> str:
    trusted_mapping = f"{mapping}\n{_V7_RULES}\n{_V8_RULES}"
    if not candidate_hints:
        guidance = local_guidance(text)
        if guidance:
            trusted_mapping = f"{trusted_mapping}\n{guidance}"
    return build_v6_prompt(
        trusted_mapping, text, subject, language, policy_prompt, reply_context, candidate_hints,
    )
