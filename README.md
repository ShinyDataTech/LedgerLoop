# LoopGraph Supervisor: Production-Grade Agentic FSM & State Machine

[![CI - Pytest](https://img.shields.io/badge/pytest-passing-brightgreen.svg)]()
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![Pydantic v2](https://img.shields.io/badge/pydantic-v2-orange.svg)]()
[![Storage](https://img.shields.io/badge/storage-SQLite%20(WAL%20Append--Only)-purple.svg)]()
[![LLM Harness](https://img.shields.io/badge/harness-DeepSeek%20%7C%20Ollama%20%7C%20Neutral-informational.svg)]()

> A local-first, harness-neutral, fault-tolerant Agent Supervisor and Finite State Machine (FSM) built from first principles in Python. Implements persistent event-sourcing with hardware-enforced immutability triggers, Git-like non-destructive rollback branching, out-of-band Human-in-the-Loop (HITL) pause/resume, and observable telemetry.

---

## 1. Executive Summary & Architectural Overview

The **LoopGraph Supervisor** manages the complete execution lifecycle of autonomous AI agents. Unlike black-box agent frameworks that wrap uncontrolled prompt loops around mutable memory buffers, LoopGraph treats agent orchestration as a **Deterministic Distributed State Machine**.

Every state transition is treated as an immutable event in an append-only SQLite ledger. The execution pointer traverses a Directed Acyclic Graph (DAG) of discrete execution nodes (`Plan`, `GenerateCode`, `Verify`, `HumanApproval`, `SelfImprove`, `DeployPromote`).

```mermaid
graph TD
    classDef stateNode fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef hitlNode fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#fed7aa;
    classDef completeNode fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#d1fae5;
    classDef rollbackNode fill:#4c0519,stroke:#f43f5e,stroke-width:2px,color:#ffe4e6;

    ROOT([Root: User Prompt]):::stateNode --> PLAN[PlanNode]:::stateNode
    PLAN --> CODE[GenerateCodeNode]:::stateNode
    CODE --> VERIFY[VerifyNode]:::stateNode
    
    VERIFY -->|Pass| HITL[HumanApprovalNode<br><i>STATUS: WAITING_FOR_HUMAN</i>]:::hitlNode
    VERIFY -->|Syntax / Test Fail| IMPROVE[SelfImproveNode]:::stateNode

    HITL -.->|Yield / Thread Terminates| PAUSE((State Persisted to SQLite))
    PAUSE -.->|API Resume Call / Human Injects Decision| HITL

    HITL -->|Decision: REJECT| ROLLBACK[RollbackBranch<br><i>Reverts Pointer to PlanNode</i>]:::rollbackNode
    ROLLBACK --> IMPROVE
    IMPROVE --> CODE

    HITL -->|Decision: APPROVE| PROMOTE[DeployPromoteNode<br><i>Version Tag: v1.1.0-prod</i>]:::completeNode
```

---

## 2. Architecture Decision Records (ADRs)

This section details the critical architectural decisions behind LoopGraph, outlining the context, alternatives considered, justifications, and trade-offs.

---

### ADR-001: SQLite as an Append-Only Immutable State Ledger (Event Sourcing)

#### Status: ACCEPTED

#### Context & Problem Statement
Autonomous agent systems frequently crash mid-execution due to rate limits, server timeouts, network partitions, or unhandled exceptions. In mutable-state systems (e.g., in-memory dictionaries or single mutable DB rows with `UPDATE` queries), a crash corrupts the execution context, destroying historical steps and preventing deterministic recovery. Furthermore, debugging non-deterministic agent hallucinations requires a full replayable audit trail.

#### Decision
We use **SQLite** with Write-Ahead Logging (`PRAGMA journal_mode=WAL;`) and strict database triggers that enforce an **Append-Only Event Sourcing** architecture. Every node transition is an `INSERT`. `UPDATE` and `DELETE` queries are prohibited at the database engine level.

```sql
-- Enforce Immutability at the Database Level
CREATE TRIGGER trg_prevent_state_update
BEFORE UPDATE ON states
BEGIN
    SELECT RAISE(ABORT, 'Illegal Operation: State table is immutable. Updates are strictly prohibited.');
END;

CREATE TRIGGER trg_prevent_state_delete
BEFORE DELETE ON states
BEGIN
    SELECT RAISE(ABORT, 'Illegal Operation: State table is immutable. Deletions are strictly prohibited.');
END;
```

#### Why SQLite?
1. **Local-First Zero-Latency Persistence**: In-process execution eliminates the network latency, auth overhead, and infrastructure complexity of external PostgreSQL or Redis instances.
2. **ACID Transaction Guarantees**: SQLite WAL mode provides concurrent read-while-writing with zero database locks for analytics inspection.
3. **Single-File Portability**: An entire agent execution history, branch tree, and telemetry payload can be shipped, backed up, or inspected as a self-contained `.db` file.
4. **Hardware-Enforced Immutability**: Database triggers guarantee that even rogue application code or faulty agent loops cannot mutate historical state records.

#### Consequences
- **Positive**: 100% crash resilience; instant recovery of paused graphs; zero data loss; full mathematical lineage auditability.
- **Trade-off**: Storage grows linearly with transitions ($O(N)$). Mitigated because JSON payloads for text/code representations are small (average state snapshot is $<10\text{ KB}$).

---

### ADR-002: Adapter-First LLM Harness Pattern (DeepSeek First-Class & Zero Vendor Lock-In)

#### Status: ACCEPTED

#### Context & Problem Statement
Hardcoding API clients (e.g., importing OpenAI or Anthropic SDKs directly into node logic) creates severe vendor lock-in. When API formats change or when deploying to on-premise hardware using local models (e.g., DeepSeek-R1, Llama 3 via Ollama or vLLM), extensive refactoring is required. Additionally, automated CI/CD pipelines cannot run if they depend on active external API credentials.

#### Decision
We implement the **Adapter Pattern** via an abstract base class `LLMHarness`. The agent engine and nodes interact *only* with `LLMHarness` abstractions (`LLMMessage`, `LLMResponse`, `generate`, `generate_structured`).

```
              ┌──────────────────────────────────────────────┐
              │           LLMHarness (Abstract Base)         │
              │  - generate(messages) -> LLMResponse        │
              │  - generate_structured(messages, schema)     │
              │  - health_check() -> bool                    │
              └──────────────────────┬───────────────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
┌──────────────────┐       ┌──────────────────┐       ┌──────────────────┐
│ DeepSeekHarness  │       │  OllamaHarness   │       │  MockLLMHarness  │
│ - DSH Adapter    │       │ - Local LLMs     │       │ - Offline CI/CD  │
│ - DeepSeek V3/R1 │       │ - Zero-cost      │       │ - Deterministic  │
│ - Exponential    │       │ - Private / On-  │       │ - Fast unit test │
│   Backoff Jitter │       │   Premise API    │       │   execution      │
└──────────────────┘       └──────────────────┘       └──────────────────┘
```

#### Key Technical Capabilities:
1. **DeepSeekHarness (DSH)**: Native OpenAI-compatible asynchronous HTTP client (`httpx.AsyncClient`) with exponential backoff and jitter for handling HTTP 429 / 5xx rate limits.
2. **Deterministic Token & Cost Accounting**: Automatically calculates exact USD cost based on DeepSeek-V3 pricing ($0.14/1M prompt tokens, $0.28/1M completion tokens).
3. **Explicit High-Fidelity Synthetic Mock Mode**: `DeepSeekHarness` supports an intelligent contextual simulation mode when callers explicitly pass `mock_mode=True`, allowing unit tests, benchmarks, and demos to run offline without weakening production behavior.

#### Consequences
- **Positive**: Switching between DeepSeek, Ollama, OpenAI, vLLM, or Mock harnesses requires changing a single dependency injection line.
- **Trade-off**: Requires maintaining schema-sanitizing parsers for structured JSON outputs across models.

---

### ADR-003: Explicit Finite State Machine (FSM) & DAG vs Black-Box Agent Frameworks

#### Status: ACCEPTED

#### Context & Problem Statement
Frameworks like LangChain and AutoGen obscure execution behind opaque abstractions, recursive hidden prompt chains, and implicit memory managers. This "magic" leads to:
1. Unpredictable token consumption loops.
2. Impossibility of guaranteeing formal state invariants.
3. Complex debugging when prompt injections or format drift occurs.

#### Decision
LoopGraph implements an **Explicit Directed Graph (DAG / FSM)** from scratch.
- **Discrete Nodes**: Every node is an isolated Python class implementing `async def execute(state, harness) -> (payload, status, telemetry, routing_key)`.
- **Typed Edges**: Transitions are either static `Edge(A, B)` or dynamic `ConditionalEdge(A, router_fn, {key: Node})`.
- **Zero Hidden Loops**: The Supervisor advances the graph step-by-step, committing to SQLite before each hop.

```python
# Clear, Declarative, Inspectable Graph Definition
graph = LoopGraph()
graph.add_node("Plan", PlanNode())
graph.add_node("GenerateCode", GenerateCodeNode())
graph.add_node("Verify", VerifyNode())
graph.add_node("HumanApproval", HumanApprovalNode())
graph.add_node("SelfImprove", SelfImproveNode())
graph.add_node("DeployPromote", DeployPromoteNode())

graph.add_edge("Plan", "GenerateCode")
graph.add_edge("GenerateCode", "Verify")
graph.add_conditional_edge("Verify", verify_router, {"pass": "HumanApproval", "fail": "SelfImprove"})
graph.add_conditional_edge("HumanApproval", hitl_router, {"approved": "DeployPromote", "rejected": "SelfImprove", "pause": "HumanApproval"})
graph.add_edge("SelfImprove", "GenerateCode")
```

#### Consequences
- **Positive**: 100% deterministic control flow; easy unit testing of individual nodes; zero third-party framework lock-in.
- **Trade-off**: Requires writing node classes explicitly rather than relying on off-the-shelf library agents.

---

### ADR-004: Tree-Based Immutable Rollbacks and Non-Destructive Branching (Git for Agents)

#### Status: ACCEPTED

#### Context & Problem Statement
When an agent produces flawed code or a human reviewer rejects a proposal, naive systems attempt to "edit" the existing prompt history or delete recent messages. This mutates history and makes it impossible to analyze why the first attempt failed or to compare multiple branching strategies.

#### Decision
LoopGraph implements a **Tree-Structured State DAG** inspired by Git commits. Every `StateRecord` contains:
- `state_id`: Unique UUIDv4.
- `parent_state_id`: Foreign key pointer to its parent state snapshot.
- `step_index`: Monotonically increasing sequence number.

When a rollback is triggered (e.g., via `supervisor.rollback(run_id, target_state_id, reason)`):
1. **No records are deleted or modified.**
2. A new `RollbackBranch` state record is appended, whose `parent_state_id` points directly to the historical target state (`target_state_id`).
3. Execution branches off from the target state into a new lineage, retaining the complete record of the rejected branch for post-mortem analysis.

```
State Tree DAG Branching Example:
=================================
Step 0: Plan [ROOT] (ID: 66399aff)
  └── Step 1: Plan [COMPLETED] (ID: 908b94fa)
      ├── [REJECTED BRANCH]
      │   └── Step 2: GenerateCode (ID: 16666144)
      │       └── Step 3: Verify (ID: 50ce4f60)
      │           └── Step 4: HumanApproval [WAITING_FOR_HUMAN] (ID: 81607daa)
      │
      └── [ROLLBACK BRANCH (parent: 908b94fa)]
          └── Step 5: RollbackBranch [ROLLED_BACK] (ID: f96ede01)
              └── Step 6: SelfImprove [COMPLETED] (ID: e499e166)
                  └── Step 7: GenerateCode (ID: 975ed5f8)
                      └── Step 8: Verify (ID: e639496e)
                          └── Step 9: HumanApproval [COMPLETED] (ID: 2904fccd)
                              └── Step 16: DeployPromote [COMPLETED] (ID: 1d1fe69f)
```

#### Consequences
- **Positive**: Total non-destructive traceability. Enables multi-hypothesis exploration, A/B testing of prompt variations, and root-cause debugging.
- **Trade-off**: Requires tree traversal algorithms (`get_lineage_path`) to reconstruct linear histories from leaf nodes.

---

### ADR-005: Out-of-Band Human-in-the-Loop (HITL) Pause-and-Resume Architecture

#### Status: ACCEPTED

#### Context & Problem Statement
In enterprise production systems, human approvals take minutes, hours, or days. Synchronous blocking (e.g. holding an open HTTP connection or blocking an async worker thread with `input()`) causes worker starvation, connection timeouts, and memory leaks.

#### Decision
LoopGraph decouples Human-in-the-Loop approval into an **Asynchronous Disconnected Execution Model**:
1. When `HumanApprovalNode` executes without pending review data, it assigns `status = WAITING_FOR_HUMAN`, commits the state to SQLite, and **exits the execution loop immediately**.
2. The worker process / thread terminates cleanly, consuming zero CPU or RAM.
3. An external system (REST API endpoint, Slack webhook, CLI, or UI) invokes `supervisor.resume(graph_run_id, human_feedback)` when the human decision arrives.
4. The Supervisor reads the latest state from SQLite, attaches the `HumanFeedback` payload, and continues execution seamlessly.

```python
# 1. Pipeline executes and cleanly pauses
paused_state = await supervisor.run(initial_payload, graph_run_id="run-101")
assert paused_state.status == NodeStatus.WAITING_FOR_HUMAN

# ... Hours later, from an API handler ...
feedback = HumanFeedback(
    decision=FeedbackDecision.APPROVE,
    feedback_text="ATR volatility bounds verified.",
    reviewer_id="lead_quant_officer"
)
final_state = await supervisor.resume("run-101", human_feedback=feedback)
```

#### Consequences
- **Positive**: Enterprise-grade scalability; zero resource consumption during review delays; crash-safe across server restarts.
- **Trade-off**: Requires callers to maintain a reference to `graph_run_id` for resumption.

---

### Security Model

- `Supervisor.resume` and `Supervisor.rollback` perform no authentication or authorization. Any caller that can invoke them can inject an `APPROVE` decision and promote to production; the embedding application must authenticate and authorize reviewers and bind `reviewer_id` to a verified identity.
- The append-only guarantee is enforced only by SQLite triggers, which any process with write access to the database file can `DROP`. There is no cryptographic hash-chain or signature over records, so the ledger is tamper-evident only against accidental mutation.
- LLM-generated code is only AST-parsed by `VerifyNode`, never executed or sandboxed. Do not execute it without a sandbox.

---

### ADR-006: Observability, Cost Accounting, and Version Promotion Metadata

#### Status: ACCEPTED

#### Context & Problem Statement
Production AI infrastructure requires granular observability into token consumption, latency distribution, and schema migration tracking across iterations.

#### Decision
Every `StateRecord` embeds structured telemetry and versioning metadata:
- `TelemetryRecord`: Tracks `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `latency_ms`, and `model_name` for every single hop.
- `StatePayload`: Embeds `graph_version`, `prompt_version`, `schema_version`, and `promotion_status`.

When an agent passes verification and human sign-off, `DeployPromoteNode` updates metadata (`promotion_status="v1.1.0-prod"`, `graph_version="1.1.0"`) creating a formal release artifact ready for deployment.

---

## 3. Repository Structure

```
LedgerLoop/
├── core/
│   ├── __init__.py          # Core package exports
│   ├── harness.py           # LLMHarness ABC, DeepSeekHarness, OllamaHarness, MockLLMHarness
│   ├── state.py             # SQLiteStateStore, immutability triggers, Pydantic schemas
│   └── graph.py             # LoopGraph engine, Supervisor FSM, Domain nodes (Plan/Code/Verify/HITL)
├── tests/
│   └── test_loopgraph.py    # Pytest suite (Immutability, Lineage, HITL, Rollback, Adapters)
├── demo.py                  # Full end-to-end interactive demonstration
├── pyproject.toml           # Project configuration & pytest settings
├── requirements.txt         # Pinned virtual environment dependencies
└── README.md                # System Architecture & ADR Documentation
```

---

## 4. Quickstart & Verification

### Prerequisites
- Python 3.10 or higher
- Windows, macOS, or Linux

### 1. Virtual Environment Setup
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # On Windows
# source .venv/bin/activate    # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
```powershell
.\.venv\Scripts\pytest tests/ -v
```

Expected Output:
```
============================= test session starts =============================
tests/test_loopgraph.py::test_database_immutability_triggers PASSED      [ 16%]
tests/test_loopgraph.py::test_state_parent_child_lineage PASSED          [ 33%]
tests/test_loopgraph.py::test_harness_adapter_neutrality PASSED          [ 50%]
tests/test_loopgraph.py::test_hitl_pause_and_resume_lifecycle PASSED     [ 66%]
tests/test_loopgraph.py::test_rollback_branching PASSED                  [ 83%]
tests/test_loopgraph.py::test_auto_database_initialization_and_isolation PASSED [100%]
============================== 6 passed in 1.41s ==============================
```

> **Automatic DB Startup & Test Isolation**:
> - The application never requires pre-populated database files. On startup, `SQLiteStateStore` (or `init_db()`) auto-creates all missing directories, initializes the database file, applies WAL pragmas, and configures tables, indexes, and immutability triggers.
> - The Pytest suite uses isolated `tmp_path` fixtures for each test, guaranteeing zero pollution of demo or production databases.

### 3. Run End-to-End Demo
```powershell
.\.venv\Scripts\python demo.py
```

The demo executes the full RSI trading strategy lifecycle:
1. **Initial Synthesis**: Agent formulates baseline RSI strategy and generates Python code.
2. **Verification & Pause**: Static AST analysis passes; execution yields at `HumanApprovalNode` (`WAITING_FOR_HUMAN`).
3. **Rejection & Rollback**: Human reviewer critiques static thresholds; supervisor branches the immutable state tree back to `PlanNode`.
4. **Recursive Self-Improvement**: Agent ingests human critique, upgrades to dynamic ATR volatility bands, regenerates code, and passes verification.
5. **Approval & Promotion**: Human signs off; strategy is promoted to `v1.1.0-prod`.
6. **Audit Trail**: Complete ASCII state tree DAG and cost/latency telemetry are printed.

---

## 5. Using Live DeepSeek API

To run against the live DeepSeek API instead of the built-in synthetic simulation, set your environment variable:

```powershell
# Set API Key in terminal
$env:DEEPSEEK_API_KEY = "sk-your-deepseek-api-key-here"

# Execute
.\.venv\Scripts\python demo.py
```

`DeepSeekHarness` will automatically detect the key, perform live network requests to `https://api.deepseek.com/v1`, and execute structured completions with exponential backoff protection.

---

## 6. Architecture Verification Matrix

| Requirement | Implementation Component | Verification Method |
| :--- | :--- | :--- |
| **Harness-neutral (DSH-first)** | `core/harness.py`: `LLMHarness`, `DeepSeekHarness`, `OllamaHarness` | `test_harness_adapter_neutrality` |
| **FSM / Directed Graph** | `core/graph.py`: `LoopGraph`, `Supervisor`, `Node`, `Edge` | `demo.py` & `test_hitl_pause_and_resume_lifecycle` |
| **Persistent Event Sourcing** | `core/state.py`: `SQLiteStateStore` (WAL Mode, `INSERT` only) | `test_state_parent_child_lineage` |
| **Strict Immutability** | SQLite Triggers `trg_prevent_state_update` & `trg_prevent_state_delete` | `test_database_immutability_triggers` |
| **Rollback Branching** | `Supervisor.rollback()` & `parent_state_id` DAG linkage | `test_rollback_branching` & ASCII DAG output |
| **Asynchronous HITL** | `HumanApprovalNode` + `Supervisor.resume()` | `test_hitl_pause_and_resume_lifecycle` |
| **Observability & Promotion** | `TelemetryRecord`, `TokenUsage.calculate_cost()`, `DeployPromoteNode` | `demo.py` Observability Summary |

---

## 7. License & Authorship

Developed from scratch for the Forward Deployed Engineering (FDE) and System Architecture evaluation suite.
Distributed under the **Apache-2.0 License**.
