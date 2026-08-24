# LoopGraph Supervisor MVP - Architecture & Implementation Plan

## Goal Description
Develop a production-grade, local-first **LoopGraph Supervisor** in Python from scratch (without black-box agent frameworks like LangChain or AutoGen) to manage AI agent execution lifecycles for Recursive Self-Improvement (RSI) quantitative trading strategies. The system enforces adapter-first harness neutrality (DeepSeekHarness), an explicit FSM / Directed Graph supervisor, persistent event-sourcing with an immutable SQLite state tree, rollback branching, out-of-band Human-in-the-Loop (HITL) pause/resume, and observable version promotion.

---

## User Review Required

> [!IMPORTANT]
> - **Dependency Management**: We will set up a dedicated virtual environment (`.venv`) using Python's built-in `venv` and `pip` with `requirements.txt` containing `pydantic` and `httpx`.
> - **Zero-Magic / From-Scratch FSM**: No third-party agent orchestration frameworks will be used. Every node transition, routing edge, state insertion, rollback, and resume mechanism is explicitly built using core Python, Pydantic, and SQLite.
> - **Mock & Live Execution Mode**: `DeepSeekHarness` will natively support live DeepSeek API keys (via `DEEPSEEK_API_KEY`) with automatic mock simulation fallback if no key is present, guaranteeing complete offline testability.

---

## Architecture Design

```
                     ┌──────────────────────────────────────────────┐
                     │          LoopGraph Supervisor FSM            │
                     └──────────────────────┬───────────────────────┘
                                            │
               ┌────────────────────────────┼────────────────────────────┐
               ▼                            ▼                            ▼
    ┌────────────────────┐       ┌────────────────────┐       ┌────────────────────┐
    │    core/harness    │       │     core/state     │       │     core/graph     │
    │                    │       │                    │       │                    │
    │ - LLMHarness (ABC) │       │ - Pydantic Schemas │       │ - Node & Edge      │
    │ - DeepSeekHarness  │       │ - SQLiteStateStore │       │ - LoopGraph Engine │
    │ - Ollama / Mock    │       │ - Append-Only DB   │       │ - HITL & Rollback  │
    └────────────────────┘       └────────────────────┘       └────────────────────┘
                                            │
                                            ▼
                               ┌────────────────────────┐
                               │  RSI Strategy Workflow │
                               │                        │
                               │  [PlanNode]            │
                               │      │                 │
                               │  [GenerateCodeNode]    │
                               │      │                 │
                               │  [VerifyNode]          │
                               │      │                 │
                               │  [HumanApprovalNode]   │
                               │      │ (Pause / HITL)  │
                               │      ├─── Reject ──┐   │
                               │      │             │   │
                               │      ▼ (Approve)   ▼   │
                               │  [DeployPromote] [Rollback/Refine]
                               └────────────────────────┘
```

---

## Proposed Changes

### 1. Environment & Project Foundation
- Create `.venv` virtual environment.
- Create `requirements.txt` (`pydantic>=2.0.0`, `httpx>=0.27.0`, `pytest>=8.0.0`).
- Create package structure: `core/__init__.py`.

---

### 2. Core Modules

#### [NEW] [core/harness.py](file:///c:/AI_Tools/LedgerLoop/core/harness.py)
- `LLMMessage`, `LLMResponse`, `Role`, `TokenUsage`, `ToolDefinition` dataclasses / Pydantic models.
- `LLMHarness` abstract base class defining `generate`, `generate_structured`, `embed` (async & typed).
- `DeepSeekHarness` concrete adapter interacting with DeepSeek API (`https://api.deepseek.com/v1`) using `httpx.AsyncClient`, with exponential backoff retries, telemetry tracking (latency, token accounting), and deterministic mock mode for local testing.
- `MockLLMHarness` & `OllamaHarness` for multi-provider extensibility demonstration.

#### [NEW] [core/state.py](file:///c:/AI_Tools/LedgerLoop/core/state.py)
- Pydantic state representations: `NodeStatus`, `GraphStatus`, `TelemetryRecord`, `HumanFeedback`, `StatePayload`, `StateRecord`.
- `SQLiteStateStore`:
  - WAL mode, foreign keys, schema initialization.
  - Append-only `states` table (`state_id`, `graph_run_id`, `parent_state_id`, `node_name`, `status`, `payload_json`, `telemetry_json`, `step_index`, `created_at`).
  - Zero-mutation guarantee: No `UPDATE` or `DELETE` statements on state history.
  - Lineage methods: `append_state()`, `get_state()`, `get_latest_state()`, `get_state_history()`, `get_lineage_path()`, `rollback_branch()`.

#### [NEW] [core/graph.py](file:///c:/AI_Tools/LedgerLoop/core/graph.py)
- `Node` abstract class and concrete nodes:
  - `PlanNode` (generates structured trading hypothesis).
  - `GenerateCodeNode` (synthesizes Python RSI algorithmic trading strategy).
  - `VerifyNode` (runs static analysis, code linting, backtest sanity checks).
  - `HumanApprovalNode` (sets status to `WAITING_FOR_HUMAN`, halts thread for out-of-band signal).
  - `RefinePlanNode` / `SelfImproveNode` (recursive prompt & logic refinement on feedback).
  - `DeployPromoteNode` (promotes version, tags strategy artifacts for release).
- `Edge`, `ConditionalEdge` with dynamic predicate functions.
- `LoopGraph`: Graph definition builder (`add_node`, `add_edge`, `add_conditional_edge`, `set_entry_point`).
- `Supervisor`:
  - Execution coordinator: executes active nodes, saves state to SQLite on every hop, computes metrics.
  - Pause & Resume: gracefully stops at `WAITING_FOR_HUMAN`, resumes with `resume(graph_run_id, human_feedback)`.
  - Rollback: `rollback(graph_run_id, target_state_id, reason)` non-destructively branches the state tree.
  - Telemetry & Version promotion tracking.

---

### 3. Demo & End-to-End Walkthrough

#### [NEW] [demo.py](file:///c:/AI_Tools/LedgerLoop/demo.py)
- Complete executable demonstration illustrating:
  1. Bootstrapping the graph and SQLite state ledger.
  2. First pass: Planning -> Code Generation -> Verification -> HITL Pause (`WAITING_FOR_HUMAN`).
  3. Inspecting persisted database records and state tree.
  4. Human rejection with constructive feedback -> Rollback to previous state.
  5. Recursive self-improvement pass -> Enhanced RSI code generation -> Verification -> HITL Pause.
  6. Human approval -> Version promotion -> Graph completion.
  7. Visualizing the complete state tree audit trail, latency breakdown, and token telemetry.

---

### 4. Comprehensive Architecture Decision Records & Documentation

#### [NEW] [README.md](file:///c:/AI_Tools/LedgerLoop/README.md)
- Complete technical documentation with Architecture Decision Records (ADRs):
  - **ADR-001**: SQLite as an Append-Only Immutable State Ledger (Event Sourcing vs Mutable State).
  - **ADR-002**: Adapter-First LLM Harness Pattern (DeepSeek First-Class, Zero Vendor Lock-In).
  - **ADR-003**: Explicit Finite State Machine (FSM) & DAG vs Black-Box Agent Frameworks.
  - **ADR-004**: Git-like State Trees and Non-Destructive Rollback Branching.
  - **ADR-005**: Asynchronous Human-in-the-Loop (HITL) via Disconnected Pause/Resume.
  - **ADR-006**: Structured Telemetry, Cost Accounting, and Version Promotion Metadata.
- Visual Architecture Diagrams, Code Walkthroughs, Benchmark/Latency Tables, and Quickstart instructions.

---

### 5. Automated Test Suite

#### [NEW] [tests/test_loopgraph.py](file:///c:/AI_Tools/LedgerLoop/tests/test_loopgraph.py)
- Unit and integration tests covering:
  - Immutability checks (ensuring no row mutations occur in SQLite).
  - Pause and Resume lifecycle.
  - Rollback branching and DAG integrity.
  - DeepSeek harness serialization, error handling, and mock fallback.
  - Complete end-to-end supervisor loop.

---

## Verification Plan

### Automated Tests
1. Set up virtual environment and install packages:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install pydantic httpx pytest
   ```
2. Run automated test suite:
   ```powershell
   .\.venv\Scripts\pytest tests/ -v
   ```
3. Run end-to-end demo:
   ```powershell
   .\.venv\Scripts\python demo.py
   ```

### Manual Verification
- Inspect generated SQLite database tables (`states`, foreign key integrity, parent-child links).
- Verify state tree output matches expected branching behavior (initial proposal -> rejection -> rollback child -> refinement -> approval -> deployment).
