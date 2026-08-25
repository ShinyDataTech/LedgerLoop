"""Unit tests for the LLM Harness adapter layer (core.harness).

Covers token accounting, message normalization, DeepSeek HTTP transport
(success, retryable errors, network failures, simulation fallback), structured
output parsing/salvaging, the Ollama adapter, and the programmable mock harness.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from core.harness import (
    DeepSeekHarness,
    LLMMessage,
    LLMResponse,
    MockLLMHarness,
    OllamaHarness,
    Role,
    TokenUsage,
)


class SampleSchema(BaseModel):
    """Minimal schema used to exercise structured generation."""

    summary: str
    content: str = ""


class FakeAsyncClient:
    """Stand-in for httpx.AsyncClient returning pre-programmed responses."""

    def __init__(self, responses: list[httpx.Response | Exception]) -> None:
        self.responses = responses
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def factory(self, **kwargs: Any) -> FakeAsyncClient:
        """Mimic the httpx.AsyncClient(...) constructor call."""
        self.client_kwargs = kwargs
        return self

    async def __aenter__(self) -> FakeAsyncClient:
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    def _next(self, method: str, url: str, json_body: dict[str, Any] | None) -> httpx.Response:
        self.requests.append((method, url, json_body))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        item.request = httpx.Request(method, url)
        return item

    async def post(
        self, url: str, json: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        self.headers = headers
        return self._next("POST", url, json)

    async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        self.headers = headers
        return self._next("GET", url, None)


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove retry backoff delays so retry paths run instantly."""

    async def _instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant)


def install_client(
    monkeypatch: pytest.MonkeyPatch, responses: list[httpx.Response | Exception]
) -> FakeAsyncClient:
    """Patch httpx.AsyncClient with a fake client serving `responses`."""
    fake = FakeAsyncClient(responses)
    monkeypatch.setattr(httpx, "AsyncClient", fake.factory)
    return fake


def deepseek_payload(content: str) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion body."""
    return {
        "model": "deepseek-chat",
        "choices": [{"message": {"content": content}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
    }


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


def test_token_usage_calculate_cost_uses_default_deepseek_rates() -> None:
    usage = TokenUsage.calculate_cost(prompt_tokens=1_000_000, completion_tokens=2_000_000)
    assert usage.total_tokens == 3_000_000
    assert usage.estimated_cost_usd == pytest.approx(0.14 + 0.56)


def test_token_usage_calculate_cost_supports_custom_rates_and_rounds() -> None:
    usage = TokenUsage.calculate_cost(
        prompt_tokens=1,
        completion_tokens=1,
        prompt_cost_per_million=1.0,
        completion_cost_per_million=2.0,
    )
    assert usage.estimated_cost_usd == 3e-06


def test_token_usage_defaults_to_zero() -> None:
    usage = TokenUsage()
    assert (usage.prompt_tokens, usage.total_tokens, usage.estimated_cost_usd) == (0, 0, 0.0)


def test_llm_message_to_dict_omits_missing_name() -> None:
    assert LLMMessage(role=Role.USER, content="hi").to_dict() == {
        "role": "user",
        "content": "hi",
    }


def test_llm_message_to_dict_includes_name_when_present() -> None:
    msg = LLMMessage(role=Role.TOOL, content="result", name="backtest")
    assert msg.to_dict() == {"role": "tool", "content": "result", "name": "backtest"}


# ---------------------------------------------------------------------------
# DeepSeekHarness construction
# ---------------------------------------------------------------------------


def test_deepseek_falls_back_to_mock_mode_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    harness = DeepSeekHarness()
    assert harness.mock_mode is True
    assert harness.api_key is None


def test_deepseek_reads_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    harness = DeepSeekHarness(base_url="https://example.com/v1/")
    assert harness.api_key == "env-key"
    assert harness.mock_mode is False
    assert harness.base_url == "https://example.com/v1"


def test_deepseek_explicit_mock_mode_overrides_api_key() -> None:
    harness = DeepSeekHarness(api_key="explicit", mock_mode=True)
    assert harness.mock_mode is True


# ---------------------------------------------------------------------------
# DeepSeekHarness HTTP transport
# ---------------------------------------------------------------------------


async def test_deepseek_generate_parses_successful_http_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(
        monkeypatch, [httpx.Response(200, json=deepseek_payload("live answer"))]
    )
    harness = DeepSeekHarness(api_key="secret", model="deepseek-chat")

    resp = await harness.generate(
        [LLMMessage(role=Role.USER, content="hello")], temperature=0.1, max_tokens=64
    )

    assert resp.content == "live answer"
    assert resp.finish_reason == "length"
    assert resp.usage.prompt_tokens == 1_000_000
    assert resp.usage.estimated_cost_usd > 0.0
    assert resp.latency_ms >= 0.0
    assert resp.raw_response is not None

    method, url, body = fake.requests[0]
    assert (method, url) == ("POST", "https://api.deepseek.com/v1/chat/completions")
    assert body == {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.1,
        "max_tokens": 64,
    }
    assert fake.headers is not None and fake.headers["Authorization"] == "Bearer secret"


async def test_deepseek_generate_omits_max_tokens_and_uses_default_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(monkeypatch, [httpx.Response(200, json=deepseek_payload("ok"))])
    harness = DeepSeekHarness(api_key="secret", temperature=0.55)

    await harness.generate([LLMMessage(role=Role.USER, content="hello")])

    _, _, body = fake.requests[0]
    assert body is not None
    assert body["temperature"] == 0.55
    assert "max_tokens" not in body


async def test_deepseek_generate_retries_on_rate_limit_then_succeeds(
    monkeypatch: pytest.MonkeyPatch, no_sleep: None
) -> None:
    fake = install_client(
        monkeypatch,
        [
            httpx.Response(429, json={"error": "slow down"}),
            httpx.Response(503, json={"error": "unavailable"}),
            httpx.Response(200, json=deepseek_payload("recovered")),
        ],
    )
    harness = DeepSeekHarness(api_key="secret", max_retries=3)

    resp = await harness.generate([LLMMessage(role=Role.USER, content="hello")])

    assert resp.content == "recovered"
    assert len(fake.requests) == 3


async def test_deepseek_generate_simulates_after_exhausting_retries(
    monkeypatch: pytest.MonkeyPatch, no_sleep: None
) -> None:
    fake = install_client(
        monkeypatch, [httpx.Response(429, json={}), httpx.Response(429, json={})]
    )
    harness = DeepSeekHarness(api_key="secret", max_retries=2)

    resp = await harness.generate([LLMMessage(role=Role.USER, content="plan it")])

    assert len(fake.requests) == 2
    assert resp.model.endswith("-simulated")
    assert resp.raw_response == {"simulated": True, "provider": "DeepSeek"}


async def test_deepseek_generate_falls_back_to_simulation_on_network_errors(
    monkeypatch: pytest.MonkeyPatch, no_sleep: None
) -> None:
    install_client(
        monkeypatch,
        [httpx.ConnectError("dns failure"), httpx.ReadTimeout("timed out")],
    )
    harness = DeepSeekHarness(api_key="secret", max_retries=2)

    resp = await harness.generate([LLMMessage(role=Role.USER, content="plan it")])

    assert resp.model == "deepseek-chat-simulated"


async def test_deepseek_generate_raises_on_non_retryable_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_client(monkeypatch, [httpx.Response(401, json={"error": "unauthorized"})])
    harness = DeepSeekHarness(api_key="bad-key", max_retries=1)

    with pytest.raises(httpx.HTTPStatusError):
        await harness.generate([LLMMessage(role=Role.USER, content="hello")])


async def test_deepseek_health_check_true_in_mock_mode() -> None:
    assert await DeepSeekHarness(mock_mode=True).health_check() is True


async def test_deepseek_health_check_queries_models_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(monkeypatch, [httpx.Response(200, json={"data": []})])
    harness = DeepSeekHarness(api_key="secret")

    assert await harness.health_check() is True
    assert fake.requests[0][1] == "https://api.deepseek.com/v1/models"


async def test_deepseek_health_check_false_on_bad_status_or_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = DeepSeekHarness(api_key="secret")

    install_client(monkeypatch, [httpx.Response(500, json={})])
    assert await harness.health_check() is False

    install_client(monkeypatch, [httpx.ConnectError("unreachable")])
    assert await harness.health_check() is False


# ---------------------------------------------------------------------------
# Structured generation & JSON extraction
# ---------------------------------------------------------------------------


async def test_generate_structured_appends_schema_to_existing_system_message() -> None:
    harness = DeepSeekHarness(mock_mode=True)
    captured: list[list[LLMMessage]] = []

    async def fake_generate(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        captured.append(messages)
        return LLMResponse(content='{"summary": "done"}', model="stub")

    harness.generate = fake_generate  # type: ignore[method-assign]

    obj, resp = await harness.generate_structured(
        [
            LLMMessage(role=Role.SYSTEM, content="Original system."),
            LLMMessage(role=Role.USER, content="Go"),
        ],
        SampleSchema,
    )

    assert obj.summary == "done"
    assert resp.model == "stub"
    sent = captured[0]
    assert len(sent) == 2
    assert sent[0].content.startswith("Original system.")
    assert "JSON Schema" in sent[0].content


async def test_generate_structured_inserts_system_message_when_absent() -> None:
    harness = DeepSeekHarness(mock_mode=True)
    captured: list[list[LLMMessage]] = []

    async def fake_generate(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        captured.append(messages)
        return LLMResponse(content='```json\n{"summary": "fenced"}\n```', model="stub")

    harness.generate = fake_generate  # type: ignore[method-assign]

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="Go")], SampleSchema
    )

    assert obj.summary == "fenced"
    assert captured[0][0].role == Role.SYSTEM
    assert captured[0][1].role == Role.USER


async def test_generate_structured_salvages_embedded_json_object() -> None:
    harness = DeepSeekHarness(mock_mode=True)

    async def fake_generate(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='Sure thing! {"summary": "salvaged"} Hope that helps.', model="stub"
        )

    harness.generate = fake_generate  # type: ignore[method-assign]

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="Go")], SampleSchema
    )

    assert obj.summary == "salvaged"


async def test_generate_structured_constructs_placeholder_on_unparsable_output() -> None:
    harness = DeepSeekHarness(mock_mode=True)

    async def fake_generate(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="totally not json", model="stub")

    harness.generate = fake_generate  # type: ignore[method-assign]

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="Go")], SampleSchema
    )

    assert obj.summary == "Extracted from raw text"
    assert obj.content == "totally not json"


async def test_generate_structured_placeholder_when_braces_hold_invalid_json() -> None:
    harness = DeepSeekHarness(mock_mode=True)

    async def fake_generate(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="prefix {summary: not-json,} suffix", model="stub")

    harness.generate = fake_generate  # type: ignore[method-assign]

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="Go")], SampleSchema
    )

    assert obj.summary == "Extracted from raw text"
    assert obj.content == "prefix {summary: not-json,} suffix"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```json\n{"a": 1}', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}', '{"a": 1}'),
        ('  \n{"a": 1}\n  ', '{"a": 1}'),
    ],
)
def test_extract_json_substring_strips_markdown_fences(raw: str, expected: str) -> None:
    assert DeepSeekHarness(mock_mode=True)._extract_json_substring(raw) == expected


# ---------------------------------------------------------------------------
# Simulation branches
# ---------------------------------------------------------------------------


async def simulate(system: str, user: str) -> dict[str, Any]:
    """Run the mock DeepSeek engine and return the decoded JSON content."""
    harness = DeepSeekHarness(mock_mode=True)
    resp = await harness.generate(
        [
            LLMMessage(role=Role.SYSTEM, content=system),
            LLMMessage(role=Role.USER, content=user),
        ]
    )
    assert resp.usage.total_tokens > 0
    return json.loads(resp.content)


async def test_simulation_returns_baseline_strategy_code() -> None:
    data = await simulate("CodeSchema producer", "Generate production python code")
    assert data["entrypoint_class"] == "RSITradingStrategy"
    assert data["language"] == "python"
    assert "class RSITradingStrategy" in data["code"]


async def test_simulation_returns_enhanced_strategy_code_for_upgraded_prompt() -> None:
    data = await simulate(
        "CodeSchema producer", "Generate production python code for enhanced 1.1.0 plan"
    )
    assert data["entrypoint_class"] == "EnhancedRSITradingStrategy"
    assert "EnhancedRSITradingStrategy" in data["code"]
    assert "atr" in data["code"]


async def test_simulation_returns_upgraded_plan_for_self_improvement() -> None:
    data = await simulate(
        "Recursive Self-Improvement agent", "Prior strategy needs work; human critique attached"
    )
    assert data["version"] == "1.1.0"
    assert data["strategy_name"].startswith("Enhanced-")


async def test_simulation_returns_baseline_plan_for_planning_prompt() -> None:
    data = await simulate("Staff quantitative strategist", "Draft a plan")
    assert data["strategy_name"] == "Adaptive-RSI-Mean-Reversion"
    assert data["version"] == "1.0.0"
    assert data["risk_management"]["max_concurrent_trades"] == 3


async def test_simulation_returns_verification_report() -> None:
    data = await simulate("static analyzer", "Run validation of the artifact")
    assert data["passed"] is True
    assert data["syntax_valid"] is True


async def test_simulation_returns_generic_success_for_unknown_intent() -> None:
    data = await simulate("unrelated persona", "unrelated request")
    assert data["status"] == "success"


async def test_simulation_handles_empty_message_list() -> None:
    harness = DeepSeekHarness(mock_mode=True)
    resp = await harness.generate([])
    assert json.loads(resp.content)["status"] == "success"
    assert resp.usage.prompt_tokens == 30


# ---------------------------------------------------------------------------
# OllamaHarness
# ---------------------------------------------------------------------------


async def test_ollama_generate_maps_response_and_token_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={
                    "message": {"content": "local answer"},
                    "prompt_eval_count": 12,
                    "eval_count": 7,
                },
            )
        ],
    )
    harness = OllamaHarness(base_url="http://localhost:11434/", model="llama3")

    resp = await harness.generate(
        [LLMMessage(role=Role.USER, content="hi")], temperature=0.9
    )

    assert resp.content == "local answer"
    assert resp.model == "llama3"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (12, 7)
    assert resp.usage.total_tokens == 19
    assert resp.usage.estimated_cost_usd == 0.0

    method, url, body = fake.requests[0]
    assert (method, url) == ("POST", "http://localhost:11434/api/chat")
    assert body is not None
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.9}


async def test_ollama_generate_omits_options_without_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(
        monkeypatch, [httpx.Response(200, json={"message": {"content": "x"}})]
    )
    harness = OllamaHarness()

    resp = await harness.generate([LLMMessage(role=Role.USER, content="hi")])

    assert resp.usage.total_tokens == 0
    assert "options" not in fake.requests[0][2]  # type: ignore[operator]


async def test_ollama_generate_raises_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    install_client(monkeypatch, [httpx.Response(404, json={"error": "no model"})])

    with pytest.raises(httpx.HTTPStatusError):
        await OllamaHarness().generate([LLMMessage(role=Role.USER, content="hi")])


async def test_ollama_generate_structured_prepends_schema_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(
        monkeypatch,
        [httpx.Response(200, json={"message": {"content": '{"summary": "local"}'}})],
    )
    harness = OllamaHarness()

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="hi")], SampleSchema
    )

    assert obj.summary == "local"
    sent_messages = fake.requests[0][2]["messages"]  # type: ignore[index]
    assert sent_messages[0]["role"] == "system"
    assert "schema" in sent_messages[0]["content"]


async def test_ollama_health_check_reflects_tags_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_client(monkeypatch, [httpx.Response(200, json={"models": []})])
    assert await OllamaHarness().health_check() is True
    assert fake.requests[0][1] == "http://localhost:11434/api/tags"

    install_client(monkeypatch, [httpx.Response(500, json={})])
    assert await OllamaHarness().health_check() is False

    install_client(monkeypatch, [httpx.ConnectError("no daemon")])
    assert await OllamaHarness().health_check() is False


# ---------------------------------------------------------------------------
# MockLLMHarness
# ---------------------------------------------------------------------------


async def test_mock_harness_pops_programmed_responses_in_order() -> None:
    harness = MockLLMHarness(programmed_responses=['{"n": 1}', '{"n": 2}'])

    first = await harness.generate([LLMMessage(role=Role.USER, content="a")])
    second = await harness.generate([LLMMessage(role=Role.USER, content="b")])
    third = await harness.generate([LLMMessage(role=Role.USER, content="c")])

    assert [first.content, second.content, third.content] == [
        '{"n": 1}',
        '{"n": 2}',
        '{"status": "ok"}',
    ]
    assert len(harness.call_history) == 3
    assert harness.call_history[2][0].content == "c"
    assert first.model == "mock-v1"
    assert first.usage.total_tokens == 20


async def test_mock_harness_generate_structured_validates_against_schema() -> None:
    harness = MockLLMHarness(programmed_responses=['{"summary": "mocked"}'])

    obj, resp = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="a")], SampleSchema
    )

    assert obj == SampleSchema(summary="mocked")
    assert resp.latency_ms == 1.5


async def test_mock_harness_generate_structured_rejects_invalid_payload() -> None:
    harness = MockLLMHarness(programmed_responses=['{"unexpected": true}'])

    with pytest.raises(Exception):
        await harness.generate_structured(
            [LLMMessage(role=Role.USER, content="a")], SampleSchema
        )


async def test_mock_harness_health_check_is_always_true() -> None:
    assert await MockLLMHarness().health_check() is True
