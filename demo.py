"""LoopGraph Supervisor - End-to-End Lifecycle Demonstration.

Demonstrates the full autonomous agent lifecycle:
1. Agent plans and generates a Fintech RSI algorithmic trading strategy.
2. Verification passes and execution safely halts at HumanApprovalNode (WAITING_FOR_HUMAN).
3. State is persisted into SQLite with parent-child event sourcing links.
4. Human operator rejects the initial strategy with critique, triggering an immutable rollback.
5. Recursive Self-Improvement (RSI) engine refines hypothesis and regenerates volatility-filtered code.
6. Verification passes, human operator approves, and the strategy is promoted to v1.1.0-prod.
7. Complete audit trail, latency breakdown, and DAG state tree are rendered.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

# Configure logging for crisp CLI output
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

from core.harness import DeepSeekHarness, LLMMessage, Role
from core.state import (
    FeedbackDecision,
    HumanFeedback,
    NodeStatus,
    SQLiteStateStore,
    StatePayload,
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


def print_banner(title: str, character: str = "=") -> None:
    """Print visually distinct section header."""
    width = 80
    print(f"\n{character * width}")
    print(f" {title.upper()} ".center(width, character))
    print(f"{character * width}\n")


async def main() -> None:
    print_banner("LoopGraph Supervisor: Autonomous Fintech RSI Strategy Lifecycle", "=")

    db_file = Path("artifacts/ledgerloop_demo.db")
    try:
        db_file.unlink(missing_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"Cannot reset demo ledger '{db_file}': {exc}. "
            "Remove or fix permissions on the file and re-run."
        ) from exc

    # 1. Initialize SQLite State Store (Append-Only Event Ledger)
    store = SQLiteStateStore(db_path=db_file)
    print(f"[+] Initialized SQLite Immutable State Ledger at: {db_file}")

    # 2. Initialize DeepSeek Harness (DSH)
    # Uses DEEPSEEK_API_KEY if present; otherwise runs in high-fidelity mock simulation mode
    harness = DeepSeekHarness(
        model="deepseek-chat",
        temperature=0.3,
        mock_mode=False if os.getenv("DEEPSEEK_API_KEY") else True,
    )
    print(f"[+] Initialized LLM Harness: {harness.__class__.__name__} (Mock Mode: {harness.mock_mode})")

    # 3. Construct the Directed Graph (LoopGraph FSM)
    graph = LoopGraph()
    graph.add_node("Plan", PlanNode())
    graph.add_node("GenerateCode", GenerateCodeNode())
    graph.add_node("Verify", VerifyNode())
    graph.add_node("HumanApproval", HumanApprovalNode())
    graph.add_node("SelfImprove", SelfImproveNode())
    graph.add_node("DeployPromote", DeployPromoteNode())

    # Edges: Plan -> GenerateCode -> Verify
    graph.add_edge("Plan", "GenerateCode")
    graph.add_edge("GenerateCode", "Verify")

    # Conditional Edge: Verify -> pass: HumanApproval | fail: SelfImprove
    graph.add_conditional_edge(
        "Verify",
        lambda state, routing_key: "pass" if routing_key == "pass" else "fail",
        {"pass": "HumanApproval", "fail": "SelfImprove"},
    )

    # Conditional Edge: HumanApproval -> approved: DeployPromote | rejected: SelfImprove | pause: HumanApproval
    graph.add_conditional_edge(
        "HumanApproval",
        lambda state, routing_key: routing_key or "pause",
        {
            "approved": "DeployPromote",
            "rejected": "SelfImprove",
            "pause": "HumanApproval",
        },
    )

    # Edge: SelfImprove -> GenerateCode (Closing the Recursive Self-Improvement Loop)
    graph.add_edge("SelfImprove", "GenerateCode")

    graph.set_entry_point("Plan")
    graph.set_finish_point("DeployPromote")

    # 4. Instantiate Supervisor
    supervisor = Supervisor(graph=graph, store=store, harness=harness)

    # 5. Define Initial Mission Prompt
    initial_payload = StatePayload(
        prompt="Design a high-frequency Mean-Reversion RSI strategy with dynamic stop-loss and risk controls.",
        graph_version="1.0.0",
        prompt_version="2026.08-rsi-v1",
    )

    # =========================================================================
    # PHASE 1: Initial Autonomous Execution (Plan -> Code -> Verify -> HITL)
    # =========================================================================
    print_banner("Phase 1: Initial Autonomous Strategy Generation", "-")
    run_id = "rsi-run-alpha-001"

    print(f"[*] Dispatching Mission: '{initial_payload.prompt}'")
    current_state = await supervisor.run(initial_payload, graph_run_id=run_id)

    print(f"\n[!] Execution Paused at Step {current_state.step_index}: Node '{current_state.node_name}'")
    print(f"[!] Current State ID: {current_state.state_id}")
    print(f"[!] Node Status: {current_state.status.value}")
    print(f"[!] Generated Strategy Plan Name: {current_state.payload.plan.get('strategy_name') if current_state.payload.plan else 'N/A'}")
    print(f"[!] Code Class: {current_state.payload.metadata.get('entrypoint_class')}")
    print(f"[!] Verification Status: {current_state.payload.verification.get('diagnostics') if current_state.payload.verification else 'N/A'}")

    # Inspect SQLite database state
    states = store.get_state_history(run_id)
    print(f"\n[+] SQLite State Ledger: {len(states)} immutable records written so far.")

    # =========================================================================
    # PHASE 2: Human-in-the-Loop Review (REJECTION & ROLLBACK BRANCHING)
    # =========================================================================
    print_banner("Phase 2: Human Review -> Rejection & Rollback Branching", "-")

    rejection_feedback = HumanFeedback(
        decision=FeedbackDecision.REJECT,
        feedback_text=(
            "REJECTED: Static 30/70 RSI levels generate too many false positives in trending markets. "
            "Incorporate a 200-EMA trend filter, dynamic ATR volatility bands, and volatility-weighted position sizing."
        ),
        reviewer_id="lead_quant_officer",
    )
    print(f"[-] Human Reviewer '{rejection_feedback.reviewer_id}' submitted critique:")
    print(f"    \"{rejection_feedback.feedback_text}\"")

    # Locate the PlanNode state to roll back to (Target State)
    plan_states = [s for s in states if s.node_name == "Plan"]
    target_plan_state = plan_states[-1] if plan_states else states[0]

    print(f"\n[*] Initiating Rollback to State ID: {target_plan_state.state_id} (Node: {target_plan_state.node_name})")
    
    # Execute non-destructive rollback branch
    rolled_back_state = await supervisor.rollback(
        graph_run_id=run_id,
        target_state_id=target_plan_state.state_id,
        reason="Human Rejection: Volatility filter required.",
        reviewer_feedback=rejection_feedback,
    )

    print(f"\n[!] Post-Rollback Execution Paused at Step {rolled_back_state.step_index}: Node '{rolled_back_state.node_name}'")
    print(f"[!] Current State ID: {rolled_back_state.state_id}")
    print(f"[!] Node Status: {rolled_back_state.status.value}")
    print(f"[!] Upgraded Plan: {rolled_back_state.payload.plan.get('strategy_name') if rolled_back_state.payload.plan else 'N/A'}")
    print(f"[!] Upgraded Code Class: {rolled_back_state.payload.metadata.get('entrypoint_class')}")
    print(f"[!] Upgraded Prompt Version: {rolled_back_state.payload.prompt_version}")

    # =========================================================================
    # PHASE 3: Second Human Review (APPROVAL & VERSION PROMOTION)
    # =========================================================================
    print_banner("Phase 3: Human Review -> Approval & Version Promotion", "-")

    approval_feedback = HumanFeedback(
        decision=FeedbackDecision.APPROVE,
        feedback_text="APPROVED: ATR volatility bounds and 200-EMA macro filter verified. Excellent risk management.",
        reviewer_id="lead_quant_officer",
    )
    print(f"[+] Human Reviewer '{approval_feedback.reviewer_id}' submitted approval:")
    print(f"    \"{approval_feedback.feedback_text}\"")

    print("\n[*] Resuming execution pipeline to promote strategy...")
    final_state = await supervisor.resume(run_id, human_feedback=approval_feedback)

    print(f"\n[+] Execution Completed Successfully!")
    print(f"[+] Final State ID: {final_state.state_id}")
    print(f"[+] Final Node: {final_state.node_name} (Status: {final_state.status.value})")
    print(f"[+] Promoted Release Version: {final_state.payload.promotion_status}")
    print(f"[+] Graph Version: {final_state.payload.graph_version}")

    # =========================================================================
    # PHASE 4: Database Lineage, Telemetry & Immutability Audit
    # =========================================================================
    print_banner("Phase 4: Observability, State Tree DAG & Audit Trail", "=")

    # 1. Render ASCII State Tree
    tree_ascii = store.export_tree_ascii(run_id)
    print(tree_ascii)

    # 2. Lineage Path to Final Promotion
    lineage = store.get_lineage_path(run_id, final_state.state_id)
    print(f"\n=== Direct Lineage Path to Production (Root -> Promoted Leaf) ===")
    for idx, node in enumerate(lineage):
        print(f"  [{idx + 1}] Step {node.step_index:02d}: Node '{node.node_name}' ({node.status.value}) -> ID: {node.state_id[:8]}...")

    # 3. Telemetry & Cost Accounting
    all_states = store.get_state_history(run_id)
    total_tokens = sum(s.telemetry.total_tokens for s in all_states)
    total_cost = sum(s.telemetry.cost_usd for s in all_states)
    total_latency = sum(s.telemetry.latency_ms for s in all_states)

    print(f"\n=== Execution Observability Summary ===")
    print(f"  * Total Graph Transitions: {len(all_states)}")
    print(f"  * Total Tokens Consumed:   {total_tokens:,}")
    print(f"  * Total Cumulative Cost:   ${total_cost:.6f} USD")
    print(f"  * Total Execution Latency: {total_latency:.2f} ms")

    # 4. Enforce Database Immutability Guarantee Test
    print(f"\n=== Immutability Engine Verification ===")
    try:
        with store._get_connection() as conn:
            conn.execute("UPDATE states SET status = 'MUTATED' WHERE step_index = 0")
        print("[!] FAILURE: Database allowed an UPDATE mutation!")
    except Exception as err:
        print(f"[PASS] SUCCESS: Database rejected UPDATE with expected trigger error:\n    '{err}'")

    print_banner("Demo Run Completed Successfully", "=")


if __name__ == "__main__":
    asyncio.run(main())
