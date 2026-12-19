"""Live enhancement tests with synthetic requests and in-process provider mocks."""
import json
from math import sqrt
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from core import email_shadow, intent_embedding
from core.email_reply_enhance import enhance_reply
from core.performance import collect_performance

QUERY = "SYNTHETIC-QUERY"
EXAMPLES = [{"id": 90, "text": "Synthetic preferred example"}, {"id": 10, "text": "Synthetic closer example"}]


@pytest.fixture
def enhance(monkeypatch):
    monkeypatch.delenv("SHOPMIND_REPLY_SHADOW_ENABLED", raising=False)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "synthetic-key")
    monkeypatch.setenv("INTENT_EMBEDDING_PROVIDER", "siliconflow")

    async def run(examples=EXAMPLES, scores=(0.82, 0.85)):
        request = SimpleNamespace(query=QUERY, language="en", intents=["refund_status"], examples=examples)
        query_vector = [1.0, 0.0]
        example_vectors = [[score, sqrt(1 - score**2)] for score in scores]

        def fake_embedding_response(http_request):
            inputs = json.loads(http_request.content)["input"]
            vectors = [query_vector] if inputs == [QUERY] else example_vectors
            usage = {"total_tokens": 5 if inputs == [QUERY] else 11}
            data = [{"index": index, "embedding": vector} for index, vector in enumerate(vectors)]
            return httpx.Response(200, json={"data": data, "usage": usage})

        embedding_requests = Mock(side_effect=fake_embedding_response)
        transport = httpx.MockTransport(embedding_requests)
        monkeypatch.setattr(intent_embedding, "httpx", SimpleNamespace(
            AsyncClient=lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
            HTTPStatusError=httpx.HTTPStatusError,
        ))
        create = AsyncMock(return_value=SimpleNamespace(
            content=[{"type": "text", "text": '{"opening":"empathy","focus":"refund_status"}'}],
            usage={"input_tokens": 123, "output_tokens": 17, "cache_read_input_tokens": 10},
        ))
        client = SimpleNamespace(base_url="https://api.deepseek.com", messages=SimpleNamespace(create=create))
        with collect_performance():
            result = await enhance_reply(request, client, "deepseek-v4-flash")

        return result, embedding_requests, create

    return run


@pytest.mark.asyncio
async def test_shadow_diverges_without_changing_prompt_or_billing(enhance, monkeypatch):
    duplicate = {"id": 7, "text": "ＳＹＮＴＨＥＴＩＣ  PREFERRED\u00a0EXAMPLE"}
    examples = [EXAMPLES[0], duplicate, EXAMPLES[1]]
    enabled, enabled_embeddings, enabled_model = await enhance(examples)
    monkeypatch.setenv("SHOPMIND_REPLY_SHADOW_ENABLED", "false")
    disabled, disabled_embeddings, disabled_model = await enhance(examples)

    assert set(enabled["trace"]) == {"llm_calls", "embedding_calls", "shadow"}
    assert set(disabled["trace"]) == {"llm_calls", "embedding_calls"}
    shadow = enabled["trace"]["shadow"]
    assert set(shadow) == {"version", "ids", "scores", "pairwise", "selected_ids"}
    assert shadow["version"] == "similarity_v1"
    assert shadow["ids"] == [90, 10]
    assert shadow["scores"] == pytest.approx([0.82, 0.85])
    similarity = 0.82 * 0.85 + sqrt(1 - 0.82**2) * sqrt(1 - 0.85**2)
    assert shadow["pairwise"][0] == pytest.approx([1, similarity])
    assert shadow["pairwise"][1] == pytest.approx([similarity, 1])
    assert shadow["selected_ids"] == [10]
    expected_baseline = {"opening": "empathy", "focus": "refund_status", "retrieval": "bge_m3", "selected_ids": [90]}
    for result in (enabled, disabled):
        assert {key: value for key, value in result.items() if key != "trace"} == expected_baseline
        assert [(call["purpose"], call["tokens"]) for call in result["trace"]["embedding_calls"]] == [
            ("examples", 11), ("query", 5),
        ]
        call, = result["trace"]["llm_calls"]
        assert call["model"] == "deepseek-v4-flash"
        assert (call["input_tokens"], call["output_tokens"], call["cache_read_input_tokens"]) == (123, 17, 10)
        assert call["estimated_cost_usd_nanos"] == 57360

    for embedding_requests in (enabled_embeddings, disabled_embeddings):
        assert [json.loads(call.args[0].content)["input"] for call in embedding_requests.call_args_list] == [
            [example["text"] for example in EXAMPLES], [QUERY],
        ]
    enabled_model.assert_awaited_once()
    disabled_model.assert_awaited_once()
    assert enabled_model.await_args == disabled_model.await_args
    prompt = enabled_model.await_args.kwargs["messages"][0]["content"]
    assert EXAMPLES[0]["text"] in prompt
    assert EXAMPLES[1]["text"] not in prompt
    assert QUERY not in json.dumps(enabled)
    assert "Synthetic" not in json.dumps(enabled)


@pytest.mark.parametrize("disabled", ["0", "no", " OFF "])
@pytest.mark.asyncio
async def test_disabled_shadow_skips_replay(enhance, monkeypatch, disabled):
    monkeypatch.setenv("SHOPMIND_REPLY_SHADOW_ENABLED", disabled)
    replay = Mock()
    monkeypatch.setattr(email_shadow, "build_replay_inputs", replay)

    result, _embeddings, _model = await enhance()

    assert set(result["trace"]) == {"llm_calls", "embedding_calls"}
    replay.assert_not_called()


@pytest.mark.parametrize("failure", ["exception", "baseline_mismatch"])
@pytest.mark.asyncio
async def test_shadow_failures_do_not_affect_live_enhancement(enhance, monkeypatch, caplog, failure):
    if failure == "exception":
        replay = Mock(side_effect=ValueError("SYNTHETIC-SHADOW-FAILURE"))
        monkeypatch.setattr(email_shadow, "build_replay_inputs", replay)
    else:
        replay = Mock(return_value=([1], ["selected"]))
        monkeypatch.setattr(email_shadow, "select_examples", replay)

    result, embedding_requests, model = await enhance()

    replay.assert_called_once()
    assert "shadow" not in result["trace"]
    assert result["retrieval"] == "bge_m3"
    assert result["selected_ids"] == [90]
    assert result["opening"] == "empathy"
    assert result["focus"] == "refund_status"
    assert embedding_requests.call_count == 2
    model.assert_awaited_once()
    assert "SYNTHETIC-SHADOW-FAILURE" not in caplog.text


@pytest.mark.parametrize(("mode", "expected_retrieval"), [("empty", "none"), ("local_fallback", "unavailable")])
@pytest.mark.asyncio
async def test_shadow_requires_successful_bge_with_candidates(enhance, monkeypatch, mode, expected_retrieval):
    replay = Mock()
    monkeypatch.setattr(email_shadow, "build_replay_inputs", replay)
    if mode == "local_fallback":
        monkeypatch.setenv("INTENT_EMBEDDING_PROVIDER", "local")

    result, embedding_requests, model = await enhance([] if mode == "empty" else EXAMPLES)

    assert "shadow" not in result["trace"]
    assert result["retrieval"] == expected_retrieval
    assert result["selected_ids"] == []
    replay.assert_not_called()
    embedding_requests.assert_not_called()
    model.assert_awaited_once()


@pytest.mark.parametrize("size", [1, 8, 9])
@pytest.mark.asyncio
async def test_shadow_bounds_candidate_count_even_when_baseline_selects_none(enhance, size):
    examples = [{"id": index, "text": f"Synthetic example {index}"} for index in range(1, size + 1)]
    result, _embeddings, _model = await enhance(examples, [0.5] * size)

    assert result["retrieval"] == "none"
    assert result["selected_ids"] == []
    if size <= 8:
        assert result["trace"]["shadow"]["ids"] == list(range(1, size + 1))
        assert result["trace"]["shadow"]["selected_ids"] == []
    else:
        assert "shadow" not in result["trace"]
