"""Unit tests for the immutable state store (core.state).

Covers record serialization round-trips, query helpers, lineage tracing across
rollback branches, rollback record construction, and ASCII tree rendering.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.state import (
    FeedbackDecision,
    GraphStatus,
    HumanFeedback,
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
    StateRecord,
    TelemetryRecord,
)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStateStore:
    return SQLiteStateStore(db_path=tmp_path / "states.db")


def make_record(
    run_id: str,
    node_name: str,
    step_index: int,
    parent_state_id: str | None = None,
    status: NodeStatus = NodeStatus.COMPLETED,
    payload: StatePayload | None = None,
    telemetry: TelemetryRecord | None = None,
) -> StateRecord:
    return StateRecord(
        graph_run_id=run_id,
        parent_state_id=parent_state_id,
        node_name=node_name,
        status=status,
        payload=payload or StatePayload(prompt=node_name),
        telemetry=telemetry or TelemetryRecord(),
        step_index=step_index,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def test_state_payload_defaults() -> None:
    payload = StatePayload()
    assert payload.graph_version == "1.0.0"
    assert payload.prompt_version == "2026.08-rsi-v1"
    assert payload.schema_version == 1
    assert payload.feedback_history == []
    assert payload.metadata == {}
    assert payload.promotion_status is None


def test_state_record_generates_unique_ids_and_utc_timestamp() -> None:
    a = make_record("run", "Plan", 0)
    b = make_record("run", "Plan", 0)
    assert a.state_id != b.state_id
    assert a.created_at.tzinfo is not None


def test_state_record_to_row_serializes_payload_and_telemetry() -> None:
    record = make_record(
        "run-row",
        "Verify",
        3,
        parent_state_id="parent-id",
        status=NodeStatus.FAILED,
        telemetry=TelemetryRecord(total_tokens=42, model_name="unit-test"),
    )
    row = record.to_row()

    assert row[0] == record.state_id
    assert row[1:5] == ("run-row", "parent-id", "Verify", "FAILED")
    assert '"prompt":"Verify"' in row[5].replace(" ", "")
    assert '"model_name":"unit-test"' in row[6].replace(" ", "")
    assert row[7] == 3
    assert row[8] == record.created_at.isoformat()


def test_state_record_round_trips_through_sqlite(store: SQLiteStateStore) -> None:
    feedback = HumanFeedback(
        decision=FeedbackDecision.MODIFY,
        feedback_text="tweak the exits",
        modifications={"exit": "RSI>60"},
        reviewer_id="quant-lead",
    )
    original = make_record(
        "run-roundtrip",
        "HumanApproval",
        7,
        status=NodeStatus.WAITING_FOR_HUMAN,
        payload=StatePayload(
            prompt="p",
            plan={"strategy_name": "X"},
            code="print(1)",
            verification={"passed": True},
            feedback_history=[feedback],
            promotion_status="v1.1.0-prod",
            metadata={"k": "v"},
        ),
        telemetry=TelemetryRecord(prompt_tokens=5, cost_usd=0.25, latency_ms=12.5),
    )
    store.append_state(original)

    fetched = store.get_state(original.state_id)
    assert fetched is not None
    assert fetched.status is NodeStatus.WAITING_FOR_HUMAN
    assert fetched.step_index == 7
    assert fetched.payload.code == "print(1)"
    assert fetched.payload.verification == {"passed": True}
    assert fetched.payload.metadata == {"k": "v"}
    assert fetched.telemetry.cost_usd == 0.25
    assert len(fetched.payload.feedback_history) == 1
    assert fetched.payload.feedback_history[0].decision is FeedbackDecision.MODIFY
    assert fetched.payload.feedback_history[0].modifications == {"exit": "RSI>60"}
    assert fetched.created_at == original.created_at


def test_enums_expose_expected_members() -> None:
    assert NodeStatus("WAITING_FOR_HUMAN") is NodeStatus.WAITING_FOR_HUMAN
    assert GraphStatus("ROLLED_BACK") is GraphStatus.ROLLED_BACK
    assert FeedbackDecision("APPROVE") is FeedbackDecision.APPROVE


def test_human_feedback_defaults() -> None:
    feedback = HumanFeedback(decision=FeedbackDecision.APPROVE, feedback_text="ok")
    assert feedback.reviewer_id == "human_operator"
    assert feedback.modifications == {}
    assert feedback.timestamp <= datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Store setup & queries
# ---------------------------------------------------------------------------


def test_store_enables_wal_journal_mode(store: SQLiteStateStore) -> None:
    with store._get_connection() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"


def test_get_state_returns_none_for_unknown_id(store: SQLiteStateStore) -> None:
    assert store.get_state("does-not-exist") is None


def test_get_latest_state_returns_none_for_unknown_run(store: SQLiteStateStore) -> None:
    assert store.get_latest_state("no-such-run") is None


def test_get_latest_state_prefers_highest_step_index(store: SQLiteStateStore) -> None:
    root = make_record("run-latest", "Plan", 0)
    store.append_state(root)
    mid = make_record("run-latest", "GenerateCode", 1, parent_state_id=root.state_id)
    store.append_state(mid)
    last = make_record("run-latest", "Verify", 2, parent_state_id=mid.state_id)
    store.append_state(last)
    # A record from another run must not leak into the query
    store.append_state(make_record("other-run", "Verify", 99))

    latest = store.get_latest_state("run-latest")
    assert latest is not None
    assert latest.state_id == last.state_id


def test_get_state_history_is_ordered_and_run_scoped(store: SQLiteStateStore) -> None:
    root = make_record("run-history", "Plan", 0)
    store.append_state(root)
    store.append_state(make_record("run-history", "Verify", 2, parent_state_id=root.state_id))
    store.append_state(
        make_record("run-history", "GenerateCode", 1, parent_state_id=root.state_id)
    )
    store.append_state(make_record("other", "Plan", 0))

    history = store.get_state_history("run-history")
    assert [r.node_name for r in history] == ["Plan", "GenerateCode", "Verify"]


def test_get_state_history_empty_for_unknown_run(store: SQLiteStateStore) -> None:
    assert store.get_state_history("nothing") == []


# ---------------------------------------------------------------------------
# Lineage
# ---------------------------------------------------------------------------


def test_get_lineage_path_defaults_to_latest_state(store: SQLiteStateStore) -> None:
    root = make_record("run-lin", "Plan", 0)
    store.append_state(root)
    child = make_record("run-lin", "GenerateCode", 1, parent_state_id=root.state_id)
    store.append_state(child)

    lineage = store.get_lineage_path("run-lin")
    assert [r.state_id for r in lineage] == [root.state_id, child.state_id]


def test_get_lineage_path_returns_empty_when_no_states(store: SQLiteStateStore) -> None:
    assert store.get_lineage_path("empty-run") == []
    assert store.get_lineage_path("empty-run", "missing-state") == []


def test_get_lineage_path_follows_branch_not_step_order(store: SQLiteStateStore) -> None:
    root = make_record("run-branch", "Plan", 0)
    store.append_state(root)
    branch_a = make_record("run-branch", "GenerateCode", 1, parent_state_id=root.state_id)
    store.append_state(branch_a)
    branch_b = make_record("run-branch", "SelfImprove", 2, parent_state_id=root.state_id)
    store.append_state(branch_b)

    lineage = store.get_lineage_path("run-branch", branch_b.state_id)
    assert [r.state_id for r in lineage] == [root.state_id, branch_b.state_id]


# ---------------------------------------------------------------------------
# Rollback branching
# ---------------------------------------------------------------------------


def test_create_rollback_record_branches_from_target(store: SQLiteStateStore) -> None:
    root = make_record(
        "run-rb", "Plan", 0, payload=StatePayload(prompt="p", plan={"strategy_name": "base"})
    )
    store.append_state(root)
    latest = make_record("run-rb", "HumanApproval", 1, parent_state_id=root.state_id)
    store.append_state(latest)

    feedback = HumanFeedback(
        decision=FeedbackDecision.REJECT, feedback_text="needs ATR filter"
    )
    rollback = store.create_rollback_record(
        "run-rb", root.state_id, "human rejection", feedback
    )

    assert rollback.parent_state_id == root.state_id
    assert rollback.node_name == "RollbackBranch"
    assert rollback.status is NodeStatus.ROLLED_BACK
    assert rollback.step_index == 2
    assert rollback.payload.plan == {"strategy_name": "base"}
    assert rollback.payload.metadata == {
        "rollback_from": latest.state_id,
        "rollback_target": root.state_id,
        "rollback_reason": "human rejection",
    }
    assert [f.feedback_text for f in rollback.payload.feedback_history] == [
        "needs ATR filter"
    ]
    # Original target payload must not be mutated (append-only semantics)
    persisted_root = store.get_state(root.state_id)
    assert persisted_root is not None
    assert persisted_root.payload.feedback_history == []
    assert persisted_root.payload.metadata == {}


def test_create_rollback_record_without_feedback(store: SQLiteStateStore) -> None:
    root = make_record("run-rb2", "Plan", 0)
    store.append_state(root)

    rollback = store.create_rollback_record("run-rb2", root.state_id, "manual revert")

    assert rollback.payload.feedback_history == []
    assert rollback.step_index == 1
    assert rollback.telemetry.model_name == "supervisor_internal"


def test_create_rollback_record_raises_for_missing_target(store: SQLiteStateStore) -> None:
    with pytest.raises(ValueError, match="not found in database"):
        store.create_rollback_record("run-rb3", "ghost-state", "reason")


# ---------------------------------------------------------------------------
# ASCII tree export
# ---------------------------------------------------------------------------


def test_export_tree_ascii_reports_missing_run(store: SQLiteStateStore) -> None:
    assert "No state records found for graph_run_id=absent" == store.export_tree_ascii(
        "absent"
    )


def test_export_tree_ascii_renders_root_children_and_costs(
    store: SQLiteStateStore,
) -> None:
    root = make_record("run-tree", "Plan", 0)
    store.append_state(root)
    child = make_record(
        "run-tree",
        "GenerateCode",
        1,
        parent_state_id=root.state_id,
        telemetry=TelemetryRecord(cost_usd=0.00123),
    )
    store.append_state(child)
    sibling = make_record("run-tree", "SelfImprove", 2, parent_state_id=root.state_id)
    store.append_state(sibling)

    tree = store.export_tree_ascii("run-tree")
    lines = tree.splitlines()

    assert lines[0] == "=== State Tree DAG: run-tree (Total States: 3) ==="
    assert f"Step 0: Plan [COMPLETED] ID:{root.state_id[:8]} (ROOT)" in lines[1]
    assert lines[1].startswith("\\-- ")
    child_line = next(line for line in lines if "GenerateCode" in line)
    assert f"(parent: {root.state_id[:8]})" in child_line
    assert "$0.00123" in child_line
    assert child_line.startswith("    |-- ")
    sibling_line = next(line for line in lines if "SelfImprove" in line)
    assert sibling_line.startswith("    \\-- ")
    assert "$" not in sibling_line


def test_export_tree_ascii_renders_multiple_roots(store: SQLiteStateStore) -> None:
    first = make_record("run-roots", "Plan", 0)
    second = make_record("run-roots", "Plan", 1)
    store.append_state(first)
    store.append_state(second)

    lines = store.export_tree_ascii("run-roots").splitlines()
    assert lines[1].startswith("|-- ")
    assert lines[2].startswith("\\-- ")
