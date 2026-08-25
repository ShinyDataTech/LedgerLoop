"""LoopGraph Supervisor - Core Package.

Production-grade, fault-tolerant Agentic FSM / Directed Graph lifecycle manager
with immutable event-sourcing SQLite backend and harness-neutral adapter architecture.
"""

from core.errors import (
    GraphExecutionError,
    HarnessError,
    LLMRequestError,
    LLMResponseError,
    LoopGraphError,
    NodeExecutionError,
    StateStoreError,
    StructuredOutputError,
)
from core.harness import (
    DeepSeekHarness,
    LLMHarness,
    LLMMessage,
    LLMResponse,
    MockLLMHarness,
    OllamaHarness,
    Role,
    TokenUsage,
)
from core.state import (
    FeedbackDecision,
    GraphStatus,
    HumanFeedback,
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
    StateRecord,
    TelemetryRecord,
    init_db,
)
from core.graph import (
    ConditionalEdge,
    DeployPromoteNode,
    Edge,
    GenerateCodeNode,
    HumanApprovalNode,
    LoopGraph,
    Node,
    PlanNode,
    SelfImproveNode,
    Supervisor,
    VerifyNode,
)

__all__ = [
    # Errors
    "LoopGraphError",
    "StateStoreError",
    "HarnessError",
    "LLMRequestError",
    "LLMResponseError",
    "StructuredOutputError",
    "NodeExecutionError",
    "GraphExecutionError",
    # Harness
    "LLMHarness",
    "DeepSeekHarness",
    "MockLLMHarness",
    "OllamaHarness",
    "LLMMessage",
    "LLMResponse",
    "Role",
    "TokenUsage",
    # State & Persistence
    "SQLiteStateStore",
    "StateRecord",
    "StatePayload",
    "NodeStatus",
    "GraphStatus",
    "HumanFeedback",
    "FeedbackDecision",
    "TelemetryRecord",
    "init_db",
    # Graph Engine & Nodes
    "LoopGraph",
    "Supervisor",
    "Node",
    "Edge",
    "ConditionalEdge",
    "PlanNode",
    "GenerateCodeNode",
    "VerifyNode",
    "HumanApprovalNode",
    "SelfImproveNode",
    "DeployPromoteNode",
]
