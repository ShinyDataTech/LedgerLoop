"""Automated Test Suite for LoopGraph Supervisor.

Validates:
1. Database immutability triggers (UPDATE / DELETE prevention).
2. SQLite state persistence, parent-child DAG linkage, and lineage tracing.
3. Adapter-first LLM Harness neutrality and structured output parsing.
4. Human-in-the-Loop (HITL) pause, state persistence, and resume workflow.
5. Non-destructive rollback branching.
6. End-to-end self-improvement and version promotion.
"""

from __future__ import annotations

import stat
import sqlite3
from typing import Any

import pytest
from pathlib import Path
from pydantic import BaseModel

from core.harness import (
    DeepSeekHarness,
    HarnessError,
    HarnessResponseError,
    LLMMessage,
    LLMResponse,
    MockLLMHarness,
    Role,
    TokenUsage,
)
from core.state import (
    FeedbackDecision,
    HumanFeedback,
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
    StateRecord,
    TelemetryRecord,
    init_db,
)
from core.graph import (
    DeployPromoteNode,
    GenerateCodeNode,
    HumanApprovalNode,
    LoopGraph,
    PlanNode,
    SelfImproveNode,
    Supervisor,
    VerifyNode,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> SQLiteStateStore:
    """Fixture providing a temporary SQLiteStateStore instance."""
    db_file = tmp_path / "test_states.db"
    return SQLiteStateStore(db_path=db_file)


@pytest.fixture
def mock_harness() -> MockLLMHarness:
    """Fixture providing a deterministic MockLLMHarness."""
    return MockLLMHarness()


@pytest.mark.asyncio
async def test_database_immutability_triggers(temp_db: SQLiteStateStore) -> None:
    """Verify that SQLite triggers strictly prohibit UPDATE and DELETE operations."""
    record = StateRecord(
        graph_run_id="run-immutability-test",
        parent_state_id=None,
        node_name="Plan",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="Test prompt"),
        step_index=0,
    )
    temp_db.append_state(record)

    # 1. Attempting an UPDATE must throw an operational error / trigger abort
    with pytest.raises(sqlite3.Error, match="Illegal Operation: State table is immutable"):
        with temp_db._get_connection() as conn:
            conn.execute(
                "UPDATE states SET status = 'FAILED' WHERE state_id = ?",
                (record.state_id,),
            )

    # 2. Attempting a DELETE must throw an operational error / trigger abort
    with pytest.raises(sqlite3.Error, match="Illegal Operation: State table is immutable"):
        with temp_db._get_connection() as conn:
            conn.execute(
                "DELETE FROM states WHERE state_id = ?",
                (record.state_id,),
            )


@pytest.mark.asyncio
async def test_state_parent_child_lineage(temp_db: SQLiteStateStore) -> None:
    """Verify parent_state_id chaining and lineage reconstruction."""
    r0 = StateRecord(
        graph_run_id="run-lineage",
        parent_state_id=None,
        node_name="Plan",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="Root"),
        step_index=0,
    )
    temp_db.append_state(r0)

    r1 = StateRecord(
        graph_run_id="run-lineage",
        parent_state_id=r0.state_id,
        node_name="GenerateCode",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="Child 1"),
        step_index=1,
    )
    temp_db.append_state(r1)

    r2 = StateRecord(
        graph_run_id="run-lineage",
        parent_state_id=r1.state_id,
        node_name="Verify",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="Child 2"),
        step_index=2,
    )
    temp_db.append_state(r2)

    lineage = temp_db.get_lineage_path("run-lineage", r2.state_id)
    assert len(lineage) == 3
    assert lineage[0].state_id == r0.state_id
    assert lineage[1].state_id == r1.state_id
    assert lineage[2].state_id == r2.state_id


@pytest.mark.asyncio
async def test_harness_adapter_neutrality() -> None:
    """Test that DeepSeekHarness and MockLLMHarness adhere to the standard interface."""
    dsh = DeepSeekHarness(mock_mode=True)
    messages = [
        LLMMessage(role=Role.USER, content="Plan a Mean-Reversion RSI strategy")
    ]
    resp = await dsh.generate(messages)
    assert resp.content is not None
    assert resp.latency_ms >= 0.0
    assert resp.usage.total_tokens > 0

    mock = MockLLMHarness(programmed_responses=['{"status": "custom_mock"}'])
    mock_resp = await mock.generate(messages)
    assert "custom_mock" in mock_resp.content


def test_deepseek_requires_api_key_without_mock_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that DeepSeekHarness does not infer simulation from missing credentials."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(HarnessError, match="DEEPSEEK_API_KEY.*mock_mode=True"):
        DeepSeekHarness()


def test_deepseek_rejects_non_local_http_base_url() -> None:
    """Verify that DeepSeek credentials cannot be sent to a remote HTTP endpoint."""
    with pytest.raises(HarnessError, match="must use https"):
        DeepSeekHarness(api_key="test-key", base_url="http://api.example.com/v1")


@pytest.mark.asyncio
async def test_generate_structured_rejects_unparseable_response() -> None:
    """Verify that malformed structured output is rejected instead of fabricated."""

    class ResponseModel(BaseModel):
        value: str

    class GarbageHarness(DeepSeekHarness):
        async def generate(
            self,
            messages: list[LLMMessage],
            temperature: float | None = None,
            max_tokens: int | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            return LLMResponse(content="not json", model="test")

    harness = GarbageHarness(mock_mode=True)
    with pytest.raises(HarnessResponseError, match="response length"):
        await harness.generate_structured([], ResponseModel)


@pytest.mark.asyncio
async def test_hitl_pause_and_resume_lifecycle(temp_db: SQLiteStateStore) -> None:
    """Test that execution halts at HumanApprovalNode and resumes when feedback is injected."""
    harness = DeepSeekHarness(mock_mode=True)
    graph = LoopGraph()
    graph.add_node("Plan", PlanNode())
    graph.add_node("GenerateCode", GenerateCodeNode())
    graph.add_node("Verify", VerifyNode())
    graph.add_node("HumanApproval", HumanApprovalNode())
    graph.add_node("DeployPromote", DeployPromoteNode())

    graph.add_edge("Plan", "GenerateCode")
    graph.add_edge("GenerateCode", "Verify")
    graph.add_edge("Verify", "HumanApproval")
    graph.add_conditional_edge(
        "HumanApproval",
        lambda state, key: key or "pause",
        {"approved": "DeployPromote", "pause": "HumanApproval"},
    )
    graph.set_entry_point("Plan")
    graph.set_finish_point("DeployPromote")

    supervisor = Supervisor(graph=graph, store=temp_db, harness=harness)
    payload = StatePayload(prompt="Create RSI strategy")

    # Step 1: Run graph -> should pause at HumanApproval with WAITING_FOR_HUMAN
    state_paused = await supervisor.run(payload, graph_run_id="hitl-test-run")
    assert state_paused.node_name == "HumanApproval"
    assert state_paused.status == NodeStatus.WAITING_FOR_HUMAN

    # Step 2: Inject Approval Feedback and Resume
    feedback = HumanFeedback(
        decision=FeedbackDecision.APPROVE,
        feedback_text="Strategy looks great!",
        reviewer_id="tester",
    )
    state_final = await supervisor.resume("hitl-test-run", human_feedback=feedback)

    assert state_final.node_name == "DeployPromote"
    assert state_final.status == NodeStatus.COMPLETED
    assert state_final.payload.promotion_status == "v1.1.0-prod"


@pytest.mark.asyncio
async def test_rollback_branching(temp_db: SQLiteStateStore) -> None:
    """Test non-destructive rollback branching from a rejected state."""
    harness = DeepSeekHarness(mock_mode=True)
    graph = LoopGraph()
    graph.add_node("Plan", PlanNode())
    graph.add_node("GenerateCode", GenerateCodeNode())
    graph.add_node("Verify", VerifyNode())
    graph.add_node("HumanApproval", HumanApprovalNode())
    graph.add_node("SelfImprove", SelfImproveNode())
    graph.add_node("DeployPromote", DeployPromoteNode())

    graph.add_edge("Plan", "GenerateCode")
    graph.add_edge("GenerateCode", "Verify")
    graph.add_edge("Verify", "HumanApproval")
    graph.add_conditional_edge(
        "HumanApproval",
        lambda s, k: k or "pause",
        {"approved": "DeployPromote", "rejected": "SelfImprove", "pause": "HumanApproval"},
    )
    graph.add_edge("SelfImprove", "GenerateCode")
    graph.set_entry_point("Plan")
    graph.set_finish_point("DeployPromote")

    supervisor = Supervisor(graph=graph, store=temp_db, harness=harness)
    initial_payload = StatePayload(prompt="Baseline RSI Strategy")
    run_id = "rollback-test-run"

    # 1. Run until initial pause
    state1 = await supervisor.run(initial_payload, graph_run_id=run_id)
    assert state1.status == NodeStatus.WAITING_FOR_HUMAN

    # Find the Plan state
    history = temp_db.get_state_history(run_id)
    plan_state = [s for s in history if s.node_name == "Plan"][0]

    # 2. Trigger Rollback to Plan state
    rejection = HumanFeedback(
        decision=FeedbackDecision.REJECT,
        feedback_text="Add ATR volatility filter.",
        reviewer_id="lead_reviewer",
    )
    post_rollback = await supervisor.rollback(
        run_id, plan_state.state_id, "Critique received", rejection
    )

    # Execution branches and pauses at HumanApproval again
    assert post_rollback.status == NodeStatus.WAITING_FOR_HUMAN
    assert post_rollback.payload.plan is not None

    # Verify that total states grew (append-only, no deleted history)
    post_history = temp_db.get_state_history(run_id)
    assert len(post_history) > len(history)
    rollback_records = [s for s in post_history if s.status == NodeStatus.ROLLED_BACK]
    assert len(rollback_records) == 1
    assert rollback_records[0].parent_state_id == plan_state.state_id


@pytest.mark.asyncio
async def test_auto_database_initialization_and_isolation(tmp_path: Path) -> None:
    """Verify that SQLiteStateStore/init_db automatically creates non-existent folders and files on startup."""
    # Define a nested path that does not yet exist
    nested_db_path = tmp_path / "deeply" / "nested" / "dir" / "auto_init_test.db"
    assert not nested_db_path.exists()
    assert not nested_db_path.parent.exists()

    # Call init_db - must auto-create directory and initialize schema/triggers
    store = init_db(db_path=nested_db_path)
    assert nested_db_path.exists()
    assert stat.S_IMODE(nested_db_path.stat().st_mode) == 0o600

    # Verify tables, indexes, and triggers exist in the newly created database
    with store._get_connection() as conn:
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='states';")
        assert cursor.fetchone() is not None

        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name='trg_prevent_state_update';")
        assert cursor.fetchone() is not None

        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name='trg_prevent_state_delete';")
        assert cursor.fetchone() is not None

    # Confirm isolated state insertion works on this brand-new database
    record = StateRecord(
        graph_run_id="run-isolated-test",
        parent_state_id=None,
        node_name="Plan",
        status=NodeStatus.COMPLETED,
        payload=StatePayload(prompt="Test Auto-Init"),
        step_index=0,
    )
    store.append_state(record)
    fetched = store.get_state(record.state_id)
    assert fetched is not None
    assert fetched.payload.prompt == "Test Auto-Init"


@pytest.mark.asyncio
async def test_replayed_human_feedback_is_consumed_once(
    temp_db: SQLiteStateStore,
) -> None:
    """Verify that replaying the same feedback object does not route it twice."""
    feedback = HumanFeedback(
        decision=FeedbackDecision.APPROVE,
        feedback_text="Approved once.",
        reviewer_id="tester",
    )
    state = StateRecord(
        graph_run_id="replay-test",
        parent_state_id=None,
        node_name="HumanApproval",
        status=NodeStatus.RUNNING,
        payload=StatePayload(feedback_history=[feedback, feedback]),
        step_index=0,
    )
    node = HumanApprovalNode()

    first_payload, first_status, _, first_route = await node.execute(
        state, MockLLMHarness()
    )
    assert first_status == NodeStatus.COMPLETED
    assert first_route == "approved"
    assert first_payload.metadata["consumed_feedback_ids"] == [feedback.feedback_id]

    replay_state = state.model_copy(
        deep=True, update={"payload": first_payload}
    )
    _, replay_status, _, replay_route = await node.execute(
        replay_state, MockLLMHarness()
    )
    assert replay_status == NodeStatus.WAITING_FOR_HUMAN
    assert replay_route == "pause"
