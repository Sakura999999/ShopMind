"""Regression tests for the zero-LLM /intent/reply_plan endpoint and skill."""
import json
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

import api.main as api
from core.email_reply_plan import (
    SEGMENT_INTENTS,
    ReplyPlanRequestError,
    ReplyPlanSkillUnavailable,
    load_reply_mapping,
    select_reply_plan,
)
from core.skill_loader import SkillManager

SKILLS_DIR = pathlib.Path(__file__).resolve().parents[1] / "skills"


def _repo_manager():
    manager = SkillManager(str(SKILLS_DIR))
    manager.load()
    return manager


def _payload(**overrides):
    base = {
        "language": "en",
        "intents": ["delay"],
        "policy_intents": [],
        "case_intents": [],
        "order_status": "not_available",
    }
    base.update(overrides)
    return base


def _write_skill(directory, content, *, name="email_reply_v1", agents="email_reply", enabled="true"):
    folder = directory / "reply"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        "description: test skill\n"
        f"agents: {agents}\n"
        f"enabled: {enabled}\n"
        "---\n\n"
        f"{content}\n",
        encoding="utf-8",
    )


def _text_response(payload):
    return SimpleNamespace(
        content=[{"type": "text", "text": json.dumps(payload)}], stop_reason="end_turn"
    )


class _ForbiddenClient:
    def __init__(self):
        self.messages = SimpleNamespace(create=AsyncMock(side_effect=AssertionError("model call forbidden")))


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.delenv("SHOPMIND_API_TOKENS", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")


@pytest_asyncio.fixture
async def http_client(monkeypatch):
    manager = _repo_manager()
    forbidden = _ForbiddenClient()
    monkeypatch.setattr(api, "_skill_manager", manager)
    monkeypatch.setattr(api, "_classify_client", forbidden)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        yield http, forbidden


def test_real_skill_loads_strict_mapping_and_stays_out_of_other_prompts():
    manager = _repo_manager()
    assert load_reply_mapping(manager) == SEGMENT_INTENTS

    skills = [skill for skill in manager.skills if skill.name == "email_reply_v1"]
    assert len(skills) == 1
    assert skills[0].enabled is True
    assert skills[0].agents == ["email_reply"]
    assert json.loads(skills[0].content)["version"] == "email_reply_v1"

    for agent in ("classify", "general", "billing", "technical", "escalation"):
        prompt = manager.prompt_for("refund damaged item delay", agent)
        assert "email_reply_v1" not in prompt
        assert '"segments"' not in prompt
    assert "email_reply_v1" in manager.prompt_for("anything", "email_reply")


@pytest.mark.asyncio
async def test_http_success_returns_only_skill_and_segment_ids(http_client):
    http, forbidden = http_client
    response = await http.post(
        "/intent/reply_plan",
        json=_payload(intents=["damaged_item"], order_status="matched"),
    )

    assert response.status_code == 200
    assert response.json() == {"skill": "email_reply_v1", "segments": ["damage"]}
    assert set(response.json()) == {"skill", "segments"}
    assert forbidden.messages.create.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh", "es", "sv"])
@pytest.mark.parametrize(
    "order_status", ["matched", "no_match", "ambiguous", "unavailable", "not_available"]
)
async def test_http_accepts_supported_languages_and_order_statuses(http_client, language, order_status):
    http, forbidden = http_client
    response = await http.post(
        "/intent/reply_plan",
        json=_payload(language=language, order_status=order_status),
    )

    assert response.status_code == 200
    assert response.json() == {"skill": "email_reply_v1", "segments": ["tracking"]}
    assert forbidden.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_policy_then_case_then_original_order_dedupe_and_max_two(http_client):
    http, _ = http_client
    cases = [
        (dict(intents=["shipping_coverage"]), ["coverage"]),
        (dict(intents=["delay", "refund_status"], policy_intents=["refund_status"]), ["refund", "tracking"]),
        (dict(intents=["delay", "size_fit"], case_intents=["size_fit"]), ["exchange", "tracking"]),
        (
            dict(
                intents=["delay", "refund_status", "size_fit"],
                policy_intents=["refund_status"],
                case_intents=["size_fit"],
            ),
            ["refund", "exchange"],
        ),
        (
            dict(intents=["quality_defect", "damaged_item", "delay", "refund_status"]),
            ["damage", "tracking"],
        ),
        (
            dict(
                intents=["quality_defect", "damaged_item", "delay"],
                policy_intents=["quality_defect", "damaged_item"],
            ),
            ["damage", "tracking"],
        ),
    ]
    for overrides, expected in cases:
        response = await http.post("/intent/reply_plan", json=_payload(**overrides))
        assert response.status_code == 200, overrides
        assert response.json() == {"skill": "email_reply_v1", "segments": expected}


def test_core_rejects_cross_intent_priority_codes(tmp_path):
    manager = _repo_manager()
    with pytest.raises(ReplyPlanRequestError):
        select_reply_plan(
            manager,
            language="en",
            intents=["delay"],
            policy_intents=["refund_status"],
            case_intents=[],
            order_status="matched",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"language": "fr"},
        {"language": "EN"},
        {"language": 1},
        {"intents": []},
        {"intents": ["delay", "delay"]},
        {"intents": ["chargeback"]},
        {"intents": ["other"]},
        {"intents": ["delivered_not_received"]},
        {"intents": "delay"},
        {"intents": [1]},
        {"intents": ["delay"] * 11},
        {
            "intents": [
                "quality_defect", "damaged_item", "wrong_item", "missing_item",
                "size_fit", "exchange", "no_longer_needed", "return_instructions",
                "return_shipping_fee", "refund_request", "refund_status",
            ]
        },
        {"policy_intents": ["refund_status"]},
        {"case_intents": ["refund_status"]},
        {"policy_intents": ["delay", "delay"]},
        {"policy_intents": ["delay", "size_fit", "quality_defect"], "intents": ["delay", "size_fit", "quality_defect"]},
        {"case_intents": ["delay", "size_fit", "quality_defect"], "intents": ["delay", "size_fit", "quality_defect"]},
        {"order_status": "pending"},
        {"order_status": 1},
        {"policy_intents": None},
        {"case_intents": None},
        {"text": "private body"},
        {"email_text": "private body"},
        {"api_key": "secret"},
        {"provider": {"protocol": "openai"}},
        {"secret": "secret"},
    ],
)
async def test_http_rejects_malformed_unknown_and_cross_intent_requests(http_client, overrides):
    http, forbidden = http_client
    response = await http.post("/intent/reply_plan", json=_payload(**overrides))

    assert response.status_code == 422
    assert forbidden.messages.create.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing",
    ["language", "intents", "policy_intents", "case_intents", "order_status"],
)
async def test_http_rejects_missing_required_fields(http_client, missing):
    http, _ = http_client
    body = _payload()
    body.pop(missing)

    response = await http.post("/intent/reply_plan", json=body)

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_http_requires_admin_bearer_token(monkeypatch):
    manager = _repo_manager()
    forbidden = _ForbiddenClient()
    monkeypatch.setattr(api, "_skill_manager", manager)
    monkeypatch.setattr(api, "_classify_client", forbidden)
    admin_token = "a" * 32
    user_token = "u" * 32
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps(
            {
                admin_token: {"user_id": "ops", "role": "admin"},
                user_token: {"user_id": "reader", "role": "user"},
            }
        ),
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        no_auth = await http.post("/intent/reply_plan", json=_payload())
        bad_auth = await http.post(
            "/intent/reply_plan",
            json=_payload(),
            headers={"Authorization": "Bearer " + "x" * 32},
        )
        user_auth = await http.post(
            "/intent/reply_plan",
            json=_payload(),
            headers={"Authorization": "Bearer " + user_token},
        )
        admin_auth = await http.post(
            "/intent/reply_plan",
            json=_payload(),
            headers={"Authorization": "Bearer " + admin_token},
        )

    assert no_auth.status_code == 401
    assert bad_auth.status_code == 401
    assert user_auth.status_code == 403
    assert admin_auth.status_code == 200
    assert admin_auth.json() == {"skill": "email_reply_v1", "segments": ["tracking"]}
    assert forbidden.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_http_returns_503_when_skill_manager_missing(monkeypatch, http_client):
    http, _ = http_client
    monkeypatch.setattr(api, "_skill_manager", None)

    response = await http.post("/intent/reply_plan", json=_payload())

    assert response.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup",
    ["empty_dir", "disabled", "wrong_agent", "malformed_json", "wrong_mapping", "extra_key"],
)
async def test_http_returns_503_when_skill_unavailable(monkeypatch, http_client, tmp_path, setup):
    http, forbidden = http_client
    manager = SkillManager(str(tmp_path))
    if setup == "empty_dir":
        manager.load()
    elif setup == "disabled":
        _write_skill(tmp_path, json.dumps({"version": "email_reply_v1", "segments": SEGMENT_INTENTS}), enabled="false")
        manager.load()
    elif setup == "wrong_agent":
        _write_skill(tmp_path, json.dumps({"version": "email_reply_v1", "segments": SEGMENT_INTENTS}), agents="general")
        manager.load()
    elif setup == "malformed_json":
        _write_skill(tmp_path, "{not-json")
        manager.load()
    elif setup == "wrong_mapping":
        mapping = {name: list(codes) for name, codes in SEGMENT_INTENTS.items()}
        mapping["damage"] = ["quality_defect"]
        _write_skill(tmp_path, json.dumps({"version": "email_reply_v1", "segments": mapping}))
        manager.load()
    elif setup == "extra_key":
        _write_skill(
            tmp_path,
            json.dumps({"version": "email_reply_v1", "segments": SEGMENT_INTENTS, "extra": True}),
        )
        manager.load()
    monkeypatch.setattr(api, "_skill_manager", manager)

    response = await http.post("/intent/reply_plan", json=_payload())

    assert response.status_code == 503
    assert forbidden.messages.create.await_count == 0
    assert manager.errors == [] or setup == "malformed_json"


def test_load_reply_mapping_rejects_invalid_skill_objects():
    class Manager:
        def __init__(self, skill):
            self.skills = [skill]

    no_agents = SimpleNamespace(name="email_reply_v1", enabled=True, agents=[], content="{}")
    with pytest.raises(ReplyPlanSkillUnavailable):
        load_reply_mapping(Manager(no_agents))


@pytest.mark.asyncio
async def test_reply_plan_skill_does_not_pollute_classification(monkeypatch):
    class SkillCheckingClient:
        def __init__(self):
            self.messages = SimpleNamespace(create=AsyncMock(return_value=_text_response(
                {
                    "primary_category": "returns_refund",
                    "intents": ["refund_status"],
                    "secondary_intent": "refund_status",
                    "sub_tags": [],
                    "language": "en",
                    "confidence": 0.9,
                    "rationale": "refund question",
                }
            )))

    client = SkillCheckingClient()
    monkeypatch.setattr(api, "_skill_manager", _repo_manager())
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "test-classify-model")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 200
    assert response.json()["primary_category"] == "returns_refund"
    prompt = client.messages.create.await_args.kwargs["messages"][0]["content"]
    assert "email_reply_v1" not in prompt
    assert '"segments"' not in prompt
    assert "邮件分类判定细则" in prompt
