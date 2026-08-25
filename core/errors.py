"""Exception hierarchy for the LoopGraph Supervisor.

All failures raised by the persistence layer, the LLM harnesses, and the graph
engine derive from LoopGraphError so callers can distinguish expected domain
failures from programming errors.
"""

from __future__ import annotations


class LoopGraphError(Exception):
    """Base class for all LoopGraph failures."""


class StateStoreError(LoopGraphError):
    """Persistence layer failure (SQLite I/O, integrity, or record decoding)."""


class HarnessError(LoopGraphError):
    """Base class for LLM harness failures."""


class LLMRequestError(HarnessError):
    """The provider could not be reached or returned a non-recoverable status."""


class LLMResponseError(HarnessError):
    """The provider returned a payload that does not match the expected shape."""


class StructuredOutputError(HarnessError):
    """The provider output could not be parsed into the requested schema."""


class NodeExecutionError(LoopGraphError):
    """A graph node raised while executing.

    The FAILED state is persisted to the ledger before this is raised, so the
    audit trail always contains the failure.
    """

    def __init__(self, node_name: str, graph_run_id: str, cause: BaseException) -> None:
        super().__init__(
            f"Node '{node_name}' failed during run '{graph_run_id}': "
            f"{type(cause).__name__}: {cause}"
        )
        self.node_name = node_name
        self.graph_run_id = graph_run_id
        self.cause = cause


class GraphExecutionError(LoopGraphError):
    """The supervisor could not advance the run (missing state, step budget exhausted)."""
