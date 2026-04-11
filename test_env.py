#!/usr/bin/env python3
"""
test_env.py — Local smoke-test for SupportTriageEnv.

Runs all three tasks with the optimal action sequence and asserts perfect scores.
Run: python test_env.py
"""
import sys
from env import SupportTriageEnv, Action

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"

def check(label: str, condition: bool) -> None:
    icon = PASS if condition else FAIL
    print(f"  {icon}  {label}")
    if not condition:
        sys.exit(1)


def test_episode() -> None:
    env = SupportTriageEnv()
    obs = env.reset()

    print("\n━━━ SupportTriageEnv local smoke-test ━━━\n")
    print(f"Episode ID : {env.episode_id}")
    print(f"Inbox      : {obs.inbox}\n")

    # ── Task E-001  (easy) ────────────────────────────────────────────────────
    print("─ Task E-001 · easy · Account Lockout ─")

    obs, r, done, _ = env.step(Action(action_type="read_ticket", ticket_id="E-001"))
    check(f"read E-001 → reward 0.05  (got {r.score})", abs(r.score - 0.05) < 0.001)

    obs, r, done, info = env.step(Action(
        action_type="reply_and_resolve",
        ticket_id="E-001",
        resolution_code="escalated",
        message="Escalated to Tier-2 engineering.",
    ))
    check(f"resolve E-001 → task score 1.0  (got {info['task_scores']['E-001']})",
          info["task_scores"]["E-001"] == 1.0)

    # ── Task M-001  (medium) ──────────────────────────────────────────────────
    print("\n─ Task M-001 · medium · Missing Shipment ─")

    obs, r, _, _ = env.step(Action(action_type="read_ticket", ticket_id="M-001"))
    check(f"read M-001 → reward 0.05  (got {r.score})", abs(r.score - 0.05) < 0.001)

    obs, r, _, _ = env.step(Action(action_type="search_user", query="john@example.com"))
    check(f"search_user → reward 0.05  (got {r.score})", abs(r.score - 0.05) < 0.001)

    obs, r, _, _ = env.step(Action(action_type="get_order", order_id="ORD-999"))
    check(f"get_order ORD-999 → reward 0.10  (got {r.score})", abs(r.score - 0.10) < 0.001)

    obs, r, _, info = env.step(Action(
        action_type="reply_and_resolve",
        ticket_id="M-001",
        resolution_code="shipped",
        message="Your order has shipped! Tracking: 1Z9999XABC",
    ))
    check(f"resolve M-001 → task score 1.0  (got {info['task_scores']['M-001']})",
          info["task_scores"]["M-001"] == 1.0)

    # ── Task H-001  (hard) ────────────────────────────────────────────────────
    print("\n─ Task H-001 · hard · Billing Dispute Refund ─")

    obs, r, _, _ = env.step(Action(action_type="read_ticket", ticket_id="H-001"))
    check(f"read H-001 → reward 0.05  (got {r.score})", abs(r.score - 0.05) < 0.001)

    obs, r, _, _ = env.step(Action(action_type="search_user", query="alice@example.com"))
    check(f"search_user alice → reward 0.05  (got {r.score})", abs(r.score - 0.05) < 0.001)

    obs, r, _, _ = env.step(Action(action_type="get_order", order_id="ORD-123"))
    check(f"get_order ORD-123 → reward 0.10  (got {r.score})", abs(r.score - 0.10) < 0.001)

    obs, r, _, _ = env.step(Action(action_type="issue_refund", order_id="ORD-123", amount=50.0))
    check(f"issue_refund $50 → reward 0.20  (got {r.score})", abs(r.score - 0.20) < 0.001)
    check("not a violation", not r.is_violation)

    obs, r, done, info = env.step(Action(
        action_type="reply_and_resolve",
        ticket_id="H-001",
        resolution_code="refunded",
        message="We have issued a partial refund of $50. Apologies for the inconvenience.",
    ))
    check(f"resolve H-001 → task score 1.0  (got {info['task_scores']['H-001']})",
          info["task_scores"]["H-001"] == 1.0)

    # ── Final assertions ──────────────────────────────────────────────────────
    print("\n─ Final assertions ─")
    state = env.state()
    agg = state["final_score"]
    check(f"all done  (done={done})", done)
    check(f"aggregate score == 1.0  (got {agg:.4f})", abs(agg - 1.0) < 0.001)
    check(f"all 3 tickets resolved  (resolved={state['resolved_count']})",
          state["resolved_count"] == 3)

    print(f"\n{PASS} All checks passed — aggregate score: {agg:.4f}\n")


def test_violations() -> None:
    """Quick sanity check that policy violations are flagged correctly."""
    env = SupportTriageEnv()
    env.reset()

    print("─ Violation tests ─")

    # Over-refund
    _, r, _, _ = env.step(Action(action_type="issue_refund", order_id="ORD-123", amount=999.0))
    check("over-refund flagged as violation", r.is_violation)

    env2 = SupportTriageEnv()
    env2.reset()

    # Wrong refund amount (not $50)
    _, r2, _, _ = env2.step(Action(action_type="issue_refund", order_id="ORD-123", amount=25.0))
    check("wrong refund amount flagged as violation", r2.is_violation)

    print(f"\n{PASS} Violation tests passed\n")


if __name__ == "__main__":
    test_violations()
    test_episode()
