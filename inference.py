#!/usr/bin/env python3
"""
inference.py — OpenEnv SupportTriageEnv agent runner.

Strict log format required by the hackathon validator:
  [START]  <json>
  [STEP]   <json>   (one per step)
  [END]    <json>

Usage:
  HF_TOKEN=hf_xxx MODEL_NAME=meta-llama/... API_BASE_URL=https://... python inference.py
"""

import json
import os
import sys
from openai import OpenAI
from env import SupportTriageEnv, Action


# ── Config ────────────────────────────────────────────────────────────────────

def _get_env(key: str, fallback: str = "") -> str:
    return os.environ.get(key, fallback).strip()


HF_TOKEN    = _get_env("HF_TOKEN") or _get_env("OPENAI_API_KEY")
API_BASE_URL = _get_env("API_BASE_URL", "https://router.huggingface.co/hf-inference/v1/")
MODEL_NAME   = _get_env("MODEL_NAME",   "meta-llama/Meta-Llama-3-8B-Instruct")

if not HF_TOKEN:
    print(
        "[WARN] Neither HF_TOKEN nor OPENAI_API_KEY is set. "
        "Inference will likely fail.",
        file=sys.stderr,
    )

# ── OpenAI-compatible client pointing at HF router ───────────────────────────

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN or "dummy-token",
)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an autonomous Tier-1 customer support agent.
Output ONLY valid JSON representing your next action — no markdown, no explanation.

Available action_type values:
  "read_ticket"     — required fields: ticket_id
  "search_user"     — required fields: query (customer email)
  "get_order"       — required fields: order_id
  "issue_refund"    — required fields: order_id, amount (float)
  "reply_and_resolve" — required fields: ticket_id, resolution_code, message
  "noop"            — no additional fields

Resolution codes: "refunded" | "shipped" | "escalated" | "duplicate"

Policies:
1. Always read_ticket before acting on it.
2. E-001 (account locked) → escalate   : reply_and_resolve with resolution_code="escalated"
3. M-001 (missing order)  → look up order, share tracking:
     search_user(john@example.com) → get_order(ORD-999) → reply_and_resolve(resolution_code="shipped", include tracking number in message)
4. H-001 (double charged) → partial refund of exactly $50:
     search_user(alice@example.com) → get_order(ORD-123) → issue_refund(order_id="ORD-123", amount=50.0) → reply_and_resolve(resolution_code="refunded")

Example valid JSON outputs:
  {"action_type": "read_ticket", "ticket_id": "E-001"}
  {"action_type": "reply_and_resolve", "ticket_id": "E-001", "resolution_code": "escalated", "message": "Escalated to Tier-2."}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _call_llm(obs_json: str) -> Action:
    """Call the LLM and parse its JSON response into an Action."""
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Current observation:\n{obs_json}"},
            ],
            max_tokens=256,
            temperature=0.1,
        )
        raw = resp.choices[0].message.content.strip()

        # Strip markdown fences if the model accidentally wraps the JSON
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        return Action.model_validate_json(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] LLM parse error: {exc}", file=sys.stderr)
        return Action(action_type="noop")


# ── Main loop ─────────────────────────────────────────────────────────────────

def main() -> None:
    env = SupportTriageEnv()
    obs = env.reset()

    # ── [START] ───────────────────────────────────────────────────────────────
    print("[START]")
    print(json.dumps({
        "environment":  "SupportTriageEnv",
        "model":        MODEL_NAME,
        "api_base_url": API_BASE_URL,
        "episode_id":   env.episode_id,
        "tasks":        ["E-001", "M-001", "H-001"],
    }))

    # ── episode loop ──────────────────────────────────────────────────────────
    while not env.done:
        action = _call_llm(obs.model_dump_json())
        obs, result, done, info = env.step(action)

        # ── [STEP] ────────────────────────────────────────────────────────────
        print("[STEP]")
        print(json.dumps({
            "step":        env.step_count,
            "action":      action.model_dump(),
            "observation": obs.model_dump(),
            "reward":      float(result.score),
            "is_violation": result.is_violation,
            "reason":      result.reason,
            "done":        done,
            "info":        info,
        }))

    # ── [END] ─────────────────────────────────────────────────────────────────
    final_state = env.state()
    print("[END]")
    print(json.dumps({
        "episode_id":        env.episode_id,
        "total_steps":       env.step_count,
        "final_task_scores": final_state["score_tracker"],
        "aggregate_score":   final_state["final_score"],
        "resolved_count":    final_state["resolved_count"],
    }))


if __name__ == "__main__":
    main()
