"""Error Propagation Test Suite.

Validates that failures surface instead of being silently swallowed:
1. Live LLM failures raise instead of silently returning synthetic output.
2. Unparseable structured output raises instead of fabricating a placeholder object.
3. Malformed provider payloads raise LLMResponseError.
4. Node failures are persisted as FAILED states and re-raised as NodeExecutionError.
5. Runs that exceed the step budget raise GraphExecutionError.
6. Rejected SQLite writes raise StateStoreError.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from core.errors import (
    GraphExecutionError,
    LLMRequestError,
    LLMResponseError,
    NodeExecutionError,
    StateStoreError,
    StructuredOutputError,
)
from core.graph import (
    DeployPromoteNode,
    HumanApprovalNode,
    LoopGraph,
    Node,
    PlanNode,
    StrategyPlanSchema,
    Supervisor,
)
from core.harness import (
    DeepSeekHarness,
    LLMHarness,
    LLMMessage,
    LLMResponse,
    MockLLMHarness,
    Role,
    TokenUsage,
)
from core.state import (
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
    StateRecord,
    TelemetryRecord,
)


class _Echo(BaseModel):
    summary: str


async def _noop_sleep(_seconds: float) -> None:
    """Skip retry backoff sleeps in tests."""


@pytest.fixture
def temp_db(tmp_path: Path) -> SQLiteStateStore:
    return SQLiteStateStore(db_path=tmp_path / "errors.db")


class _StaticResponseHarness(DeepSeekHarness):
    """DeepSeekHarness whose generate() returns a fixed raw completion."""

    def __init__(self, content: str) -> None:
        super().__init__(api_key="test-key", mock_mode=False)
        self._content = content

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(content=self._content, model="test", usage=TokenUsage())


class _AlwaysFailsNode(Node):
    def __init__(self) -> None:
        super().__init__("Boom")

    async def execute(
        self, state: StateRecord, harness: LLMHarness
    ) -> tuple[StatePayload, NodeStatus, TelemetryRecord, str | None]:
        raise RuntimeError("upstream inference exploded")


@pytest.mark.asyncio
async def test_live_request_failure_raises_instead_of_silent_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead endpoint must raise, not silently return synthetic completions."""
    harness = DeepSeekHarness(api_key="test-key", mock_mode=False, max_retries=2)

    async def _boom(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", _boom)
    monkeypatch.setattr("core.harness.asyncio.sleep", _noop_sleep)

    with pytest.raises(LLMRequestError):
        await harness.generate([LLMMessage(role=Role.USER, content="plan")])


@pytest.mark.asyncio
async def test_simulation_fallback_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """fallback_to_simulation=True preserves the previous best-effort behaviour."""
    harness = DeepSeekHarness(
        api_key="test-key",
        mock_mode=False,
        max_retries=1,
        fallback_to_simulation=True,
    )

    async def _boom(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", _boom)
    monkeypatch.setattr("core.harness.asyncio.sleep", _noop_sleep)

    resp = await harness.generate([LLMMessage(role=Role.USER, content="plan")])
    assert resp.raw_response == {"simulated": True, "provider": "DeepSeek"}


@pytest.mark.asyncio
async def test_malformed_completion_payload_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 200 response without the expected choices structure must raise."""
    harness = DeepSeekHarness(api_key="test-key", mock_mode=False, max_retries=1)

    async def _bad_payload(*args: Any, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    monkeypatch.setattr(httpx.AsyncClient, "post", _bad_payload)

    with pytest.raises(LLMResponseError):
        await harness.generate([LLMMessage(role=Role.USER, content="plan")])


@pytest.mark.asyncio
async def test_non_retryable_status_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 must surface immediately rather than being retried or masked."""
    harness = DeepSeekHarness(api_key="bad-key", mock_mode=False, max_retries=3)

    async def _unauthorized(*args: Any, **kwargs: Any) -> httpx.Response:
        return httpx.Response(401, text="invalid api key")

    monkeypatch.setattr(httpx.AsyncClient, "post", _unauthorized)

    with pytest.raises(LLMRequestError, match="401"):
        await harness.generate([LLMMessage(role=Role.USER, content="plan")])


@pytest.mark.asyncio
async def test_unparseable_structured_output_raises() -> None:
    """Garbage output must raise instead of fabricating an unvalidated instance."""
    harness = _StaticResponseHarness("I cannot answer that request.")

    with pytest.raises(StructuredOutputError):
        await harness.generate_structured(
            [LLMMessage(role=Role.USER, content="plan")], _Echo
        )


@pytest.mark.asyncio
async def test_schema_violating_structured_output_raises() -> None:
    """Valid JSON that violates the schema must raise, not produce a partial object."""
    harness = _StaticResponseHarness('{"not_the_field": 1}')

    with pytest.raises(StructuredOutputError):
        await harness.generate_structured(
            [LLMMessage(role=Role.USER, content="plan")], _Echo
        )


@pytest.mark.asyncio
async def test_embedded_json_object_is_still_salvaged() -> None:
    """Valid JSON wrapped in prose is recovered rather than rejected."""
    harness = _StaticResponseHarness('Sure! {"summary": "ok"} Hope that helps.')

    obj, _ = await harness.generate_structured(
        [LLMMessage(role=Role.USER, content="plan")], _Echo
    )
    assert obj.summary == "ok"


@pytest.mark.asyncio
async def test_mock_harness_structured_output_validation() -> None:
    """MockLLMHarness surfaces programmed responses that violate the schema."""
    harness = MockLLMHarness(programmed_responses=["not json at all"])

    with pytest.raises(StructuredOutputError):
        await harness.generate_structured(
            [LLMMessage(role=Role.USER, content="plan")], _Echo
        )


@pytest.mark.asyncio
async def test_node_failure_persists_failed_state_and_propagates(
    temp_db: SQLiteStateStore,
) -> None:
    """A raising node writes a FAILED state to the ledger and surfaces the error."""
    graph = LoopGraph()
    graph.add_node("Boom", _AlwaysFailsNode())
    graph.add_node("HumanApproval", HumanApprovalNode())
    graph.add_edge("Boom", "HumanApproval")
    graph.set_entry_point("Boom")
    graph.set_finish_point("HumanApproval")

    supervisor = Supervisor(
        graph=graph, store=temp_db, harness=MockLLMHarness()
    )

    with pytest.raises(NodeExecutionError) as exc_info:
        await supervisor.run(StatePayload(prompt="fail me"), graph_run_id="fail-run")

    assert isinstance(exc_info.value.cause, RuntimeError)

    history = temp_db.get_state_history("fail-run")
    failed = [s for s in history if s.status == NodeStatus.FAILED]
    assert len(failed) == 1
    assert failed[0].payload.metadata["failure"]["error_type"] == "RuntimeError"
    assert "exploded" in failed[0].payload.metadata["failure"]["error"]


@pytest.mark.asyncio
async def test_step_budget_exhaustion_raises(temp_db: SQLiteStateStore) -> None:
    """An endlessly cycling graph raises instead of returning a bogus 'final' state."""
    graph = LoopGraph()
    graph.add_node("Plan", PlanNode())
    graph.add_node("Replan", PlanNode("Replan"))
    graph.add_node("DeployPromote", DeployPromoteNode())
    # Plan <-> Replan cycles forever; the finish point is never routed to.
    graph.add_edge("Plan", "Replan")
    graph.add_edge("Replan", "Plan")
    graph.set_entry_point("Plan")
    graph.set_finish_point("DeployPromote")

    supervisor = Supervisor(
        graph=graph,
        store=temp_db,
        harness=DeepSeekHarness(mock_mode=True),
        max_steps=3,
    )

    with pytest.raises(GraphExecutionError, match="step budget"):
        await supervisor.run(StatePayload(prompt="loop"), graph_run_id="loop-run")


@pytest.mark.asyncio
async def test_duplicate_append_raises_state_store_error(
    temp_db: SQLiteStateStore,
) -> None:
    """A rejected INSERT must raise rather than be reported as a successful append."""
    record = StateRecord(
        graph_run_id="dupe-run",
        node_name="Plan",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="x"),
        step_index=0,
    )
    temp_db.append_state(record)

    with pytest.raises(StateStoreError):
        temp_db.append_state(record)


@pytest.mark.asyncio
async def test_rollback_to_unknown_state_raises(temp_db: SQLiteStateStore) -> None:
    """Rolling back to a non-existent state raises instead of branching from nothing."""
    with pytest.raises(StateStoreError):
        temp_db.create_rollback_record(
            graph_run_id="missing-run",
            target_state_id="does-not-exist",
            reason="test",
        )


@pytest.mark.asyncio
async def test_unknown_parent_reference_raises(temp_db: SQLiteStateStore) -> None:
    """Foreign key violations on parent_state_id surface as StateStoreError."""
    orphan = StateRecord(
        graph_run_id="orphan-run",
        parent_state_id="no-such-parent",
        node_name="Plan",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="x"),
        step_index=1,
    )
    with pytest.raises(StateStoreError):
        temp_db.append_state(orphan)


@pytest.mark.asyncio
async def test_plan_node_structured_failure_is_recorded(
    temp_db: SQLiteStateStore,
) -> None:
    """A harness that cannot satisfy StrategyPlanSchema fails the run visibly."""
    graph = LoopGraph()
    graph.add_node("Plan", PlanNode())
    graph.set_entry_point("Plan")
    graph.set_finish_point("Plan")

    supervisor = Supervisor(
        graph=graph,
        store=temp_db,
        harness=MockLLMHarness(programmed_responses=['{"wrong": "schema"}']),
    )

    with pytest.raises(NodeExecutionError):
        await supervisor.run(StatePayload(prompt="plan"), graph_run_id="schema-run")

    history = temp_db.get_state_history("schema-run")
    assert any(s.status == NodeStatus.FAILED for s in history)
    assert StrategyPlanSchema.__name__ in str(
        [s.payload.metadata.get("failure") for s in history]
    )
