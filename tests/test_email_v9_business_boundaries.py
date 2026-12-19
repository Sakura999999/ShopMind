"""Check the effective classification instructions, including both retrieval paths."""
import json

import pytest

from core.email_intent_prompt_v6 import _DATA_RULES
from core.email_intent_prompt_v8 import build_v8_prompt
from core.intent_classify import build_prompt


@pytest.mark.parametrize("hints", ["", "UNTRUSTED_CANDIDATE"])
@pytest.mark.parametrize(("body", "rule", "obsolete"), [
    ("My parcel has not arrived.", "not yet arrived", "Bare non-arrival"),
    ("My tracking link is broken.", "broken tracking link", "broken links = logistics/other"),
    ("I want to return this item.", "wish to return", "Bare desire to return"),
    ("Remove our copyrighted images or we will sue.", "takedown", "third-party IP reports"),
])
def test_v9_boundaries_survive_retrieval_without_leaking_email_data(body, rule, obsolete, hints):
    prompt = build_prompt(body, None, None, use_v9=True, candidate_hints=hints)
    trusted, payload = prompt.split(_DATA_RULES)
    assert rule in trusted
    assert obsolete not in trusted
    assert "Non-arrival alone or broken tracking is logistics/other" not in trusted
    assert body not in trusted
    assert "UNTRUSTED_CANDIDATE" not in trusted
    assert json.loads(payload) == ({"body": body, "candidate_hints": hints} if hints else {"body": body})


def test_v9_does_not_change_shared_logistics_guidance_for_v8():
    body = "My tracking link is broken. I already asked for a refund."
    legacy = "Non-arrival alone or broken tracking is logistics/other"
    v8 = build_v8_prompt("", body, None, None, None, None, "")
    v9 = build_prompt(body, None, None, use_v9=True)
    assert legacy in v8
    assert legacy not in v9
    assert "Chasing a refund" in v8 and "Chasing a refund" in v9
