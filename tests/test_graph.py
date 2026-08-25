"""Unit tests for the FSM engine (core.graph).

Covers node-level behavior in isolation, graph construction guardrails,
conditional routing resolution, and Supervisor error/edge-case paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.graph import (
    CodeSchema,
    ConditionalEdge,
    DeployPromoteNode,
    Edge,
    GenerateCodeNode,
    HumanApprovalNode,
    LoopGraph,
    Node,
    PlanNode,
    SelfImproveNode,
    StrategyPlanSchema,
    Supervisor,
    VerifyNode,
)
from core.harness import LLMHarness, MockLLMHarness
from core.state import (
    FeedbackDecision,
    HumanFeedback,
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
    StateRecord,
    TelemetryRecord,
)

PLAN_JSON = json.dumps(
    {
        "strategy_name": "Unit-Test-RSI",
        "version": "1.2.3",
        "hypothesis": "h",
        "entry_rules": ["RSI < 30"],
        "exit_rules": ["RSI > 70"],
        "risk_management": {"position_sizing_pct": "1.0%"},
    }
)

CODE_JSON = json.dumps(
    {
        "code": "class S:\n    pass\n",
        "language": "python",
        "dependencies": ["pandas"],
        "entrypoint_class": "S",
    }
)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStateStore:
    return SQLiteStateStore(db_path=tmp_path / "graph.db")


def make_state(
    payload: StatePayload | None = None,
    node_name: str = "Plan",
    status: NodeStatus = NodeStatus.PENDING,
    step_index: int = 0,
) -> StateRecord:
    return StateRecord(
        graph_run_id="run-unit",
        parent_state_id=None,
        node_name=node_name,
        status=status,
        payload=payload or StatePayload(prompt="Build an RSI strategy"),
        step_index=step_index,
    )


class RecordingNode(Node):
    """Node that reports a caller-supplied status and routing key."""

    def __init__(
        self,
        name: str,
        status: NodeStatus = NodeStatus.COMPLETED,
        routing_key: str | None = "default",
    ) -> None:
        super().__init__(name)
        self.status = status
        self.routing_key = routing_key
        self.calls = 0

    async def execute(
        self, state: StateRecord, harness: LLMHarness
    ) -> tuple[StatePayload, NodeStatus, TelemetryRecord, str | None]:
        self.calls += 1
        payload = state.payload.model_copy(deep=True)
        payload.metadata[f"visited_{self.name}"] = self.calls
        return payload, self.status, TelemetryRecord(model_name=self.name), self.routing_key


def build_graph(*nodes: Node) -> LoopGraph:
    graph = LoopGraph()
    for node in nodes:
        graph.add_node(node.name, node)
    return graph


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def test_node_is_abstract() -> None:
    with pytest.raises(TypeError):
        Node("bare")  # type: ignore[abstract]


async def test_plan_node_persists_plan_and_telemetry() -> None:
    harness = MockLLMHarness(programmed_responses=[PLAN_JSON])
    payload, status, telemetry, routing_key = await PlanNode().execute(make_state(), harness)

    assert status is NodeStatus.COMPLETED
    assert routing_key == "default"
    assert payload.plan is not None
    assert payload.plan["strategy_name"] == "Unit-Test-RSI"
    assert "last_planned_at" in payload.metadata
    assert telemetry.total_tokens == 20
    assert telemetry.model_name == "mock-v1"
    # The prompt is forwarded to the harness
    assert "Build an RSI strategy" in harness.call_history[0][-1].content


def test_plan_node_uses_custom_name() -> None:
    assert PlanNode(name="Plan-A").name == "Plan-A"


async def test_generate_code_node_uses_existing_plan() -> None:
    harness = MockLLMHarness(programmed_responses=[CODE_JSON])
    state = make_state(StatePayload(prompt="p", plan={"strategy_name": "Unit-Test-RSI"}))

    payload, status, _, routing_key = await GenerateCodeNode().execute(state, harness)

    assert status is NodeStatus.COMPLETED
    assert routing_key == "default"
    assert payload.code == "class S:\n    pass\n"
    assert payload.metadata["entrypoint_class"] == "S"
    assert payload.metadata["dependencies"] == ["pandas"]
    assert "Unit-Test-RSI" in harness.call_history[0][-1].content


async def test_generate_code_node_falls_back_to_prompt_when_plan_missing() -> None:
    harness = MockLLMHarness(programmed_responses=[CODE_JSON])
    await GenerateCodeNode().execute(make_state(), harness)

    user_msg = harness.call_history[0][-1].content
    assert "'summary': 'Build an RSI strategy'" in user_msg


async def test_verify_node_passes_on_valid_syntax() -> None:
    harness = MockLLMHarness()
    state = make_state(StatePayload(prompt="p", code="x = 1\n"))

    payload, status, telemetry, routing_key = await VerifyNode().execute(state, harness)

    assert status is NodeStatus.COMPLETED
    assert routing_key == "pass"
    assert payload.verification is not None
    assert payload.verification["passed"] is True
    assert payload.verification["ast_error"] is None
    assert payload.verification["simulated_sharpe_ratio"] == 2.25
    assert telemetry.model_name == "static_ast_engine"
    # Verification is local: no LLM call is made
    assert harness.call_history == []


async def test_verify_node_fails_and_routes_on_syntax_error() -> None:
    state = make_state(StatePayload(prompt="p", code="def broken(:\n"))

    payload, status, _, routing_key = await VerifyNode().execute(state, MockLLMHarness())

    assert status is NodeStatus.COMPLETED
    assert routing_key == "fail"
    assert payload.verification is not None
    assert payload.verification["passed"] is False
    assert payload.verification["simulated_max_drawdown"] == "100%"
    assert "AST Syntax Error at line 1" in payload.verification["ast_error"]
    assert "Verification Failed" in payload.verification["diagnostics"]


async def test_verify_node_treats_missing_code_as_valid_empty_module() -> None:
    payload, _, _, routing_key = await VerifyNode().execute(make_state(), MockLLMHarness())

    assert routing_key == "pass"
    assert payload.verification is not None
    assert payload.verification["syntax_valid"] is True


async def test_human_approval_node_pauses_without_feedback() -> None:
    state = make_state()

    payload, status, telemetry, routing_key = await HumanApprovalNode().execute(
        state, MockLLMHarness()
    )

    assert status is NodeStatus.WAITING_FOR_HUMAN
    assert routing_key == "pause"
    assert payload is state.payload
    assert telemetry.model_name == "hitl_gateway"


async def test_human_approval_node_routes_approved_and_marks_feedback_consumed() -> None:
    feedback = HumanFeedback(decision=FeedbackDecision.APPROVE, feedback_text="ship it")
    state = make_state(StatePayload(prompt="p", feedback_history=[feedback]))

    payload, status, _, routing_key = await HumanApprovalNode().execute(
        state, MockLLMHarness()
    )

    assert status is NodeStatus.COMPLETED
    assert routing_key == "approved"
    assert payload.metadata["consumed_feedback_timestamps"] == [
        feedback.timestamp.isoformat()
    ]


@pytest.mark.parametrize(
    "decision", [FeedbackDecision.REJECT, FeedbackDecision.MODIFY]
)
async def test_human_approval_node_routes_non_approvals_to_self_improve(
    decision: FeedbackDecision,
) -> None:
    feedback = HumanFeedback(decision=decision, feedback_text="add ATR filter")
    state = make_state(StatePayload(prompt="p", feedback_history=[feedback]))

    _, status, _, routing_key = await HumanApprovalNode().execute(state, MockLLMHarness())

    assert status is NodeStatus.COMPLETED
    assert routing_key == "rejected"


async def test_human_approval_node_pauses_again_for_already_consumed_feedback() -> None:
    feedback = HumanFeedback(decision=FeedbackDecision.APPROVE, feedback_text="ship it")
    state = make_state(
        StatePayload(
            prompt="p",
            feedback_history=[feedback],
            metadata={
                "consumed_feedback_timestamps": [feedback.timestamp.isoformat()]
            },
        )
    )

    _, status, _, routing_key = await HumanApprovalNode().execute(state, MockLLMHarness())

    assert status is NodeStatus.WAITING_FOR_HUMAN
    assert routing_key == "pause"


async def test_self_improve_node_upgrades_plan_and_bumps_iteration() -> None:
    harness = MockLLMHarness(programmed_responses=[PLAN_JSON])
    feedback = HumanFeedback(
        decision=FeedbackDecision.REJECT, feedback_text="Reduce drawdown"
    )
    state = make_state(
        StatePayload(
            prompt="p",
            plan={"strategy_name": "old"},
            feedback_history=[feedback],
            metadata={"self_improvement_iteration": 2},
        )
    )

    payload, status, _, routing_key = await SelfImproveNode().execute(state, harness)

    assert status is NodeStatus.COMPLETED
    assert routing_key == "default"
    assert payload.plan is not None and payload.plan["strategy_name"] == "Unit-Test-RSI"
    assert payload.prompt_version == "2026.08-rsi-v1.1-enhanced"
    assert payload.metadata["self_improvement_iteration"] == 3
    assert "Reduce drawdown" in harness.call_history[0][-1].content


async def test_self_improve_node_uses_default_critique_without_feedback() -> None:
    harness = MockLLMHarness(programmed_responses=[PLAN_JSON])

    payload, _, _, _ = await SelfImproveNode().execute(make_state(), harness)

    assert payload.metadata["self_improvement_iteration"] == 1
    assert "ATR volatility filters" in harness.call_history[0][-1].content


async def test_deploy_promote_node_tags_production_release() -> None:
    payload, status, telemetry, routing_key = await DeployPromoteNode().execute(
        make_state(), MockLLMHarness()
    )

    assert status is NodeStatus.COMPLETED
    assert routing_key == "default"
    assert payload.promotion_status == "v1.1.0-prod"
    assert payload.graph_version == "1.1.0"
    assert payload.metadata["deployed_at"] == "2026-08-25T00:00:00Z"
    assert telemetry.model_name == "promotion_engine"


def test_node_schemas_expose_defaults() -> None:
    plan = StrategyPlanSchema(strategy_name="S", hypothesis="h")
    assert (plan.version, plan.entry_rules, plan.risk_management) == ("1.0.0", [], {})

    code = CodeSchema(code="x = 1", entrypoint_class="S")
    assert (code.language, code.dependencies) == ("python", [])


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------


def test_edge_stores_source_and_target() -> None:
    edge = Edge("A", "B")
    assert (edge.source, edge.target) == ("A", "B")


def test_graph_builders_are_chainable() -> None:
    node_a, node_b = RecordingNode("A"), RecordingNode("B")
    graph = (
        LoopGraph()
        .add_node("A", node_a)
        .add_node("B", node_b)
        .add_edge("A", "B")
        .set_entry_point("A")
        .set_finish_point("B")
    )

    assert graph.nodes == {"A": node_a, "B": node_b}
    assert graph.edges == {"A": "B"}
    assert graph.entry_point == "A"
    assert graph.finish_points == {"B"}
    graph.validate()


def test_add_edge_rejects_unregistered_nodes() -> None:
    graph = build_graph(RecordingNode("A"))

    with pytest.raises(ValueError, match="Source node 'Z' not registered"):
        graph.add_edge("Z", "A")
    with pytest.raises(ValueError, match="Target node 'Z' not registered"):
        graph.add_edge("A", "Z")


def test_add_conditional_edge_rejects_unregistered_nodes() -> None:
    graph = build_graph(RecordingNode("A"))

    with pytest.raises(ValueError, match="Source node 'Z' not registered"):
        graph.add_conditional_edge("Z", lambda s, k: "x", {"x": "A"})
    with pytest.raises(ValueError, match="Target node 'Z' in route_map not registered"):
        graph.add_conditional_edge("A", lambda s, k: "x", {"x": "Z"})


def test_set_entry_and_finish_points_reject_unknown_nodes() -> None:
    graph = build_graph(RecordingNode("A"))

    with pytest.raises(ValueError, match="Entry node 'Z' is not in graph"):
        graph.set_entry_point("Z")
    with pytest.raises(ValueError, match="Finish node 'Z' is not in graph"):
        graph.set_finish_point("Z")


def test_validate_requires_entry_point() -> None:
    graph = build_graph(RecordingNode("A"))
    graph.set_finish_point("A")

    with pytest.raises(ValueError, match="No entry point set"):
        graph.validate()


def test_validate_requires_finish_points() -> None:
    graph = build_graph(RecordingNode("A"))
    graph.set_entry_point("A")

    with pytest.raises(ValueError, match="No finish points designated"):
        graph.validate()


def test_conditional_edge_resolves_mapped_key() -> None:
    edge = ConditionalEdge("A", lambda state, key: key or "pause", {"pause": "A"})
    assert edge.resolve_next(make_state(), None) == "A"


def test_conditional_edge_raises_for_unmapped_key() -> None:
    edge = ConditionalEdge("A", lambda state, key: "unknown", {"pause": "A"})

    with pytest.raises(KeyError, match="which is not in route_map"):
        edge.resolve_next(make_state(), "pause")


def test_conditional_edge_router_receives_state_and_key() -> None:
    seen: list[tuple[str, str | None]] = []

    def router(state: StateRecord, key: str | None) -> str:
        seen.append((state.node_name, key))
        return "go"

    edge = ConditionalEdge("A", router, {"go": "A"})
    edge.resolve_next(make_state(node_name="Verify"), "pass")

    assert seen == [("Verify", "pass")]


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------


def make_supervisor(
    store: SQLiteStateStore, *nodes: Node, max_steps: int = 50
) -> tuple[Supervisor, LoopGraph]:
    graph = build_graph(*nodes)
    graph.set_entry_point(nodes[0].name)
    graph.set_finish_point(nodes[-1].name)
    return (
        Supervisor(
            graph=graph, store=store, harness=MockLLMHarness(), max_steps=max_steps
        ),
        graph,
    )


def test_supervisor_validates_graph_on_construction(store: SQLiteStateStore) -> None:
    graph = build_graph(RecordingNode("A"))

    with pytest.raises(ValueError, match="No entry point set"):
        Supervisor(graph=graph, store=store, harness=MockLLMHarness())


async def test_supervisor_run_generates_run_id_and_seeds_root_state(
    store: SQLiteStateStore,
) -> None:
    supervisor, _ = make_supervisor(store, RecordingNode("A"))

    final = await supervisor.run(StatePayload(prompt="seeded"))

    history = store.get_state_history(final.graph_run_id)
    assert len(history) == 2
    root = history[0]
    assert root.parent_state_id is None
    assert root.status is NodeStatus.PENDING
    assert root.node_name == "A"
    assert root.telemetry.model_name == "supervisor_init"
    assert final.parent_state_id == root.state_id
    assert final.status is NodeStatus.COMPLETED


async def test_supervisor_run_traverses_static_edges_to_finish_point(
    store: SQLiteStateStore,
) -> None:
    first, second = RecordingNode("A"), RecordingNode("B")
    supervisor, graph = make_supervisor(store, first, second)
    graph.add_edge("A", "B")

    final = await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-static")

    assert final.node_name == "B"
    assert [r.node_name for r in store.get_state_history("run-static")] == ["A", "A", "B"]
    assert (first.calls, second.calls) == (1, 1)


async def test_supervisor_run_stops_when_path_has_no_outgoing_edge(
    store: SQLiteStateStore,
) -> None:
    dead_end = RecordingNode("A")
    terminal = RecordingNode("B")
    graph = build_graph(dead_end, terminal)
    graph.set_entry_point("A")
    graph.set_finish_point("B")  # never reached: A has no outgoing edge
    supervisor = Supervisor(graph=graph, store=store, harness=MockLLMHarness())

    final = await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-dead-end")

    assert final.node_name == "A"
    assert dead_end.calls == 1
    assert terminal.calls == 0


async def test_supervisor_run_honors_max_steps_on_cycles(store: SQLiteStateStore) -> None:
    looping = RecordingNode("A")
    graph = build_graph(looping, RecordingNode("Z"))
    graph.add_edge("A", "A")
    graph.set_entry_point("A")
    graph.set_finish_point("Z")
    supervisor = Supervisor(
        graph=graph, store=store, harness=MockLLMHarness(), max_steps=4
    )

    final = await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-cycle")

    assert looping.calls == 4
    assert final.step_index == 4


async def test_supervisor_run_raises_for_unregistered_entry_node(
    store: SQLiteStateStore,
) -> None:
    supervisor, graph = make_supervisor(store, RecordingNode("A"))
    graph.nodes.pop("A")

    with pytest.raises(KeyError, match="Node 'A' not found in graph definition"):
        await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-missing-node")


async def test_supervisor_resume_raises_without_history(store: SQLiteStateStore) -> None:
    supervisor, _ = make_supervisor(store, RecordingNode("A"))

    with pytest.raises(ValueError, match="No execution history found for run"):
        await supervisor.resume("never-started")


async def test_supervisor_resume_without_feedback_reruns_latest_node(
    store: SQLiteStateStore,
) -> None:
    gate = RecordingNode("Gate", status=NodeStatus.WAITING_FOR_HUMAN, routing_key="pause")
    graph = build_graph(gate, RecordingNode("Done"))
    graph.add_edge("Gate", "Done")
    graph.set_entry_point("Gate")
    graph.set_finish_point("Done")
    supervisor = Supervisor(graph=graph, store=store, harness=MockLLMHarness())

    paused = await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-resume")
    assert paused.status is NodeStatus.WAITING_FOR_HUMAN

    resumed = await supervisor.resume("run-resume")

    assert resumed.node_name == "Gate"
    assert resumed.status is NodeStatus.WAITING_FOR_HUMAN
    assert gate.calls == 2
    # No human-intervention transition state was inserted
    history = store.get_state_history("run-resume")
    assert [r.telemetry.model_name for r in history] == [
        "supervisor_init",
        "Gate",
        "Gate",
    ]


async def test_supervisor_resume_records_human_intervention_state(
    store: SQLiteStateStore,
) -> None:
    gate = RecordingNode("Gate", status=NodeStatus.WAITING_FOR_HUMAN, routing_key="pause")
    graph = build_graph(gate)
    graph.set_entry_point("Gate")
    graph.set_finish_point("Gate")
    supervisor = Supervisor(graph=graph, store=store, harness=MockLLMHarness())
    await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-feedback")

    feedback = HumanFeedback(decision=FeedbackDecision.APPROVE, feedback_text="ok")
    await supervisor.resume("run-feedback", human_feedback=feedback)

    history = store.get_state_history("run-feedback")
    intervention = [r for r in history if r.telemetry.model_name == "human_intervention"]
    assert len(intervention) == 1
    assert intervention[0].status is NodeStatus.RUNNING
    assert [f.feedback_text for f in intervention[0].payload.feedback_history] == ["ok"]


async def test_supervisor_rollback_resumes_target_node_without_self_improve(
    store: SQLiteStateStore,
) -> None:
    plan, gate = RecordingNode("Plan"), RecordingNode(
        "Gate", status=NodeStatus.WAITING_FOR_HUMAN, routing_key="pause"
    )
    graph = build_graph(plan, gate)
    graph.add_edge("Plan", "Gate")
    graph.set_entry_point("Plan")
    graph.set_finish_point("Gate")
    supervisor = Supervisor(graph=graph, store=store, harness=MockLLMHarness())
    await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-rollback")

    plan_state = [
        r
        for r in store.get_state_history("run-rollback")
        if r.node_name == "Plan" and r.status is NodeStatus.COMPLETED
    ][0]

    final = await supervisor.rollback("run-rollback", plan_state.state_id, "revert")

    assert plan.calls == 2  # target node re-executed since SelfImprove is absent
    assert final.status is NodeStatus.WAITING_FOR_HUMAN
    rollbacks = [
        r
        for r in store.get_state_history("run-rollback")
        if r.status is NodeStatus.ROLLED_BACK
    ]
    assert len(rollbacks) == 1
    assert rollbacks[0].payload.metadata["rollback_reason"] == "revert"


async def test_supervisor_rollback_prefers_self_improve_node(
    store: SQLiteStateStore,
) -> None:
    plan = RecordingNode("Plan")
    improve = RecordingNode("SelfImprove")
    gate = RecordingNode("Gate", status=NodeStatus.WAITING_FOR_HUMAN, routing_key="pause")
    graph = build_graph(plan, improve, gate)
    graph.add_edge("Plan", "Gate")
    graph.add_edge("SelfImprove", "Gate")
    graph.set_entry_point("Plan")
    graph.set_finish_point("Gate")
    supervisor = Supervisor(graph=graph, store=store, harness=MockLLMHarness())
    await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-rollback-rsi")

    plan_state = [
        r
        for r in store.get_state_history("run-rollback-rsi")
        if r.node_name == "Plan" and r.status is NodeStatus.COMPLETED
    ][0]
    rejection = HumanFeedback(
        decision=FeedbackDecision.REJECT, feedback_text="needs volatility filter"
    )

    await supervisor.rollback(
        "run-rollback-rsi", plan_state.state_id, "critique", rejection
    )

    assert improve.calls == 1
    assert plan.calls == 1
    rollbacks = [
        r
        for r in store.get_state_history("run-rollback-rsi")
        if r.status is NodeStatus.ROLLED_BACK
    ]
    assert [f.feedback_text for f in rollbacks[0].payload.feedback_history] == [
        "needs volatility filter"
    ]


def test_resolve_next_node_prefers_conditional_edge_over_static(
    store: SQLiteStateStore,
) -> None:
    supervisor, graph = make_supervisor(
        store, RecordingNode("A"), RecordingNode("B"), RecordingNode("C")
    )
    graph.add_edge("A", "B")
    graph.add_conditional_edge("A", lambda s, k: k or "x", {"x": "C"})

    assert supervisor._resolve_next_node(make_state(), "A", "x") == "C"
    assert supervisor._resolve_next_node(make_state(), "B", None) is None


def test_resolve_next_node_returns_static_target(store: SQLiteStateStore) -> None:
    supervisor, graph = make_supervisor(store, RecordingNode("A"), RecordingNode("B"))
    graph.add_edge("A", "B")

    assert supervisor._resolve_next_node(make_state(), "A", "ignored") == "B"


async def test_supervisor_execute_loop_raises_when_history_missing(
    store: SQLiteStateStore,
) -> None:
    supervisor, _ = make_supervisor(store, RecordingNode("A"))

    with pytest.raises(RuntimeError, match="Corrupted graph execution"):
        await supervisor._execute_loop("run-without-states", "A")


async def test_supervisor_execute_loop_returns_immediately_for_empty_start_node(
    store: SQLiteStateStore,
) -> None:
    supervisor, _ = make_supervisor(store, RecordingNode("A"))
    await supervisor.run(StatePayload(prompt="p"), graph_run_id="run-empty-start")

    result: Any = await supervisor._execute_loop("run-empty-start", "")

    assert result is not None
    assert result.node_name == "A"
