"""Persistent Immutable State Store.

Provides Pydantic state representations and a strictly append-only SQLite state engine.
Enforces event sourcing, immutability triggers, tree-based parent linkage, and rollback branching.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from core.errors import StateStoreError


class NodeStatus(str, Enum):
    """Execution status of an individual node in the graph."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"
    PAUSED = "PAUSED"
    ROLLED_BACK = "ROLLED_BACK"


class GraphStatus(str, Enum):
    """Overall execution lifecycle status of the LoopGraph run."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ROLLED_BACK = "ROLLED_BACK"


class FeedbackDecision(str, Enum):
    """Human-in-the-Loop review decision."""

    APPROVE = "APPROVE"
    REJECT = "REJECT"
    MODIFY = "MODIFY"


class HumanFeedback(BaseModel):
    """Payload representing out-of-band human intervention."""

    decision: FeedbackDecision
    feedback_text: str
    modifications: dict[str, Any] = Field(default_factory=dict)
    reviewer_id: str = "human_operator"
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class TelemetryRecord(BaseModel):
    """Observability metrics recorded during node execution."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model_name: str = "default"


class StatePayload(BaseModel):
    """Typed domain payload carried across graph state transitions."""

    prompt: str = ""
    plan: dict[str, Any] | None = None
    code: str | None = None
    verification: dict[str, Any] | None = None
    feedback_history: list[HumanFeedback] = Field(default_factory=list)
    graph_version: str = "1.0.0"
    prompt_version: str = "2026.08-rsi-v1"
    schema_version: int = 1
    promotion_status: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StateRecord(BaseModel):
    """Immutable state snapshot persisted into SQLite."""

    state_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    graph_run_id: str
    parent_state_id: str | None = None
    node_name: str
    status: NodeStatus
    payload: StatePayload
    telemetry: TelemetryRecord = Field(default_factory=TelemetryRecord)
    step_index: int = 0
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def to_row(self) -> tuple[str, str, str | None, str, str, str, str, int, str]:
        """Convert record to raw SQL parameter tuple."""
        return (
            self.state_id,
            self.graph_run_id,
            self.parent_state_id,
            self.node_name,
            self.status.value,
            self.payload.model_dump_json(),
            self.telemetry.model_dump_json(),
            self.step_index,
            self.created_at.isoformat(),
        )

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> StateRecord:
        """Hydrate record from SQLite row.

        Raises:
            StateStoreError: if the persisted row cannot be decoded, so corrupt
                ledger entries surface instead of being skipped.
        """
        try:
            return cls(
                state_id=row["state_id"],
                graph_run_id=row["graph_run_id"],
                parent_state_id=row["parent_state_id"],
                node_name=row["node_name"],
                status=NodeStatus(row["status"]),
                payload=StatePayload.model_validate_json(row["payload_json"]),
                telemetry=TelemetryRecord.model_validate_json(row["telemetry_json"]),
                step_index=row["step_index"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
        except (ValidationError, ValueError, IndexError, KeyError) as exc:
            raise StateStoreError(
                f"Corrupt state row could not be decoded: {exc}"
            ) from exc


class SQLiteStateStore:
    """Production SQLite state persistence engine with append-only immutability triggers.

    Ensures zero state mutations (only INSERTs), supports tree branching, and enables
    instant recovery of paused or rolled back graphs.
    """

    def __init__(self, db_path: str | Path = "loopgraph_states.db") -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StateStoreError(
                f"Could not create ledger directory '{self.db_path.parent}': {exc}"
            ) from exc
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Establish a SQLite connection with foreign keys and WAL mode enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextlib.contextmanager
    def _connect(self, operation: str) -> Iterator[sqlite3.Connection]:
        """Open a connection, translate sqlite failures, and always close the handle."""
        conn = self._get_connection()
        try:
            yield conn
        except sqlite3.Error as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
            raise StateStoreError(f"SQLite failure during {operation}: {exc}") from exc
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initialize append-only schema and immutable audit triggers."""
        with self._connect("schema initialization") as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS states (
                    state_id TEXT PRIMARY KEY,
                    graph_run_id TEXT NOT NULL,
                    parent_state_id TEXT,
                    node_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (parent_state_id) REFERENCES states(state_id)
                );

                CREATE INDEX IF NOT EXISTS idx_states_run_id ON states(graph_run_id);
                CREATE INDEX IF NOT EXISTS idx_states_parent ON states(parent_state_id);
                CREATE INDEX IF NOT EXISTS idx_states_step ON states(graph_run_id, step_index);

                -- Enforce Immutability at the Database Level: Prevent any UPDATE or DELETE
                CREATE TRIGGER IF NOT EXISTS trg_prevent_state_update
                BEFORE UPDATE ON states
                BEGIN
                    SELECT RAISE(ABORT, 'Illegal Operation: State table is immutable. Updates are strictly prohibited.');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_prevent_state_delete
                BEFORE DELETE ON states
                BEGIN
                    SELECT RAISE(ABORT, 'Illegal Operation: State table is immutable. Deletions are strictly prohibited.');
                END;
                """
            )
            conn.commit()

    def append_state(self, record: StateRecord) -> StateRecord:
        """Append an immutable state record (INSERT only).

        Raises:
            StateStoreError: if the insert is rejected (duplicate id, unknown
                parent, disk failure). The write is never reported as successful
                when SQLite refused it.
        """
        with self._connect(f"append of state '{record.state_id}'") as conn:
            conn.execute(
                """
                INSERT INTO states (
                    state_id, graph_run_id, parent_state_id, node_name,
                    status, payload_json, telemetry_json, step_index, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                record.to_row(),
            )
            conn.commit()
        return record

    def get_state(self, state_id: str) -> StateRecord | None:
        """Fetch a specific state record by ID."""
        with self._connect(f"lookup of state '{state_id}'") as conn:
            cursor = conn.execute(
                "SELECT * FROM states WHERE state_id = ?", (state_id,)
            )
            row = cursor.fetchone()
            return StateRecord.from_row(row) if row else None

    def get_latest_state(self, graph_run_id: str) -> StateRecord | None:
        """Fetch the most recent state record for a run (highest step_index and latest creation)."""
        with self._connect(f"latest-state lookup for run '{graph_run_id}'") as conn:
            cursor = conn.execute(
                """
                SELECT * FROM states
                WHERE graph_run_id = ?
                ORDER BY step_index DESC, created_at DESC
                LIMIT 1
                """,
                (graph_run_id,),
            )
            row = cursor.fetchone()
            return StateRecord.from_row(row) if row else None

    def get_state_history(self, graph_run_id: str) -> list[StateRecord]:
        """Fetch chronological execution history for a run."""
        with self._connect(f"history lookup for run '{graph_run_id}'") as conn:
            cursor = conn.execute(
                """
                SELECT * FROM states
                WHERE graph_run_id = ?
                ORDER BY step_index ASC, created_at ASC
                """,
                (graph_run_id,),
            )
            return [StateRecord.from_row(r) for r in cursor.fetchall()]

    def get_lineage_path(
        self, graph_run_id: str, target_state_id: str | None = None
    ) -> list[StateRecord]:
        """Trace lineage backwards from target_state_id to the root state via parent_state_id."""
        latest = (
            self.get_state(target_state_id)
            if target_state_id
            else self.get_latest_state(graph_run_id)
        )
        if not latest:
            return []

        path: list[StateRecord] = []
        current: StateRecord | None = latest
        visited: set[str] = set()

        while current and current.state_id not in visited:
            path.append(current)
            visited.add(current.state_id)
            if not current.parent_state_id:
                break
            current = self.get_state(current.parent_state_id)

        path.reverse()  # root to target
        return path

    def create_rollback_record(
        self,
        graph_run_id: str,
        target_state_id: str,
        reason: str,
        reviewer_feedback: HumanFeedback | None = None,
    ) -> StateRecord:
        """Branch the state tree by creating an immutable rollback record rooted at target_state_id.

        Does not overwrite or delete previous states.
        """
        target_state = self.get_state(target_state_id)
        if not target_state:
            raise StateStoreError(
                f"Target state {target_state_id} not found in database."
            )

        latest_state = self.get_latest_state(graph_run_id)
        next_step = (latest_state.step_index + 1) if latest_state else 1

        # Deep clone payload and record feedback
        new_payload = StatePayload.model_validate(
            target_state.payload.model_dump()
        )
        if reviewer_feedback:
            new_payload.feedback_history.append(reviewer_feedback)
        new_payload.metadata["rollback_from"] = (
            latest_state.state_id if latest_state else None
        )
        new_payload.metadata["rollback_target"] = target_state_id
        new_payload.metadata["rollback_reason"] = reason

        rollback_record = StateRecord(
            graph_run_id=graph_run_id,
            parent_state_id=target_state_id,  # Points back to the rollback target!
            node_name="RollbackBranch",
            status=NodeStatus.ROLLED_BACK,
            payload=new_payload,
            telemetry=TelemetryRecord(
                model_name="supervisor_internal", latency_ms=0.5
            ),
            step_index=next_step,
        )
        return self.append_state(rollback_record)

    def export_tree_ascii(self, graph_run_id: str) -> str:
        """Render the complete execution state tree / DAG branches in ASCII format."""
        history = self.get_state_history(graph_run_id)
        if not history:
            return f"No state records found for graph_run_id={graph_run_id}"

        # Map parent_id -> list of children
        children_map: dict[str | None, list[StateRecord]] = {}
        root_nodes: list[StateRecord] = []

        for record in history:
            if record.parent_state_id is None:
                root_nodes.append(record)
            else:
                children_map.setdefault(record.parent_state_id, []).append(record)

        lines: list[str] = [
            f"=== State Tree DAG: {graph_run_id} (Total States: {len(history)}) ==="
        ]

        def build_tree(
            node: StateRecord, prefix: str = "", is_last: bool = True
        ) -> None:
            branch = "\\-- " if is_last else "|-- "
            status_tag = f"[{node.status.value}]"
            short_id = node.state_id[:8]
            parent_short = (
                f" (parent: {node.parent_state_id[:8]})"
                if node.parent_state_id
                else " (ROOT)"
            )
            cost_str = (
                f" | ${node.telemetry.cost_usd:.5f}"
                if node.telemetry.cost_usd > 0
                else ""
            )
            lines.append(
                f"{prefix}{branch}Step {node.step_index}: {node.node_name} {status_tag} ID:{short_id}{parent_short}{cost_str}"
            )

            children = children_map.get(node.state_id, [])
            new_prefix = prefix + ("    " if is_last else "|   ")
            for i, child in enumerate(children):
                build_tree(child, new_prefix, i == (len(children) - 1))

        for i, root in enumerate(root_nodes):
            build_tree(root, "", i == (len(root_nodes) - 1))

        return "\n".join(lines)


def init_db(db_path: str | Path = "artifacts/ledgerloop_demo.db") -> SQLiteStateStore:
    """Convenience initialization function.

    Automatically ensures parent directories exist, creates the SQLite file,
    and applies append-only schema, indexes, and immutability triggers.
    """
    return SQLiteStateStore(db_path=db_path)

