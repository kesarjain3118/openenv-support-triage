import json
import uuid
from typing import List, Optional, Literal, Dict, Any, Tuple
from pydantic import BaseModel, Field


# ── Pydantic schemas ─────────────────────────────────────────────────────────

class Observation(BaseModel):
    inbox: List[str] = Field(description="List of unresolved ticket IDs in the queue")
    active_ticket: Optional[Dict[str, str]] = Field(
        default=None,
        description="Details of the ticket currently open by the agent"
    )
    system_message: str = Field(
        default="Welcome to the Support Triage system.",
        description="Feedback from the last action taken"
    )
    step_count: int = Field(description="Number of steps taken in this episode")


class Action(BaseModel):
    action_type: Literal[
        "read_ticket",
        "search_user",
        "get_order",
        "issue_refund",
        "reply_and_resolve",
        "noop"
    ] = Field(description="Type of support action to perform")
    ticket_id: Optional[str] = Field(
        default=None, description="Ticket ID to read or resolve"
    )
    query: Optional[str] = Field(
        default=None, description="Email address to look up via search_user"
    )
    order_id: Optional[str] = Field(
        default=None, description="Order ID for get_order or issue_refund"
    )
    amount: Optional[float] = Field(
        default=None, description="Dollar amount to refund"
    )
    resolution_code: Optional[Literal["refunded", "shipped", "escalated", "duplicate"]] = Field(
        default=None, description="Resolution code when closing a ticket"
    )
    message: Optional[str] = Field(
        default=None, description="Reply message sent to the customer"
    )


class StepResult(BaseModel):
    """Internal result from env.step() — NOT the HTTP response schema."""
    score: float = Field(description="Incremental reward for this step (0.0 – 1.0)")
    is_violation: bool = Field(description="True if the action caused a policy violation")
    reason: str = Field(description="Human-readable reason for the reward value")


# ── Environment ───────────────────────────────────────────────────────────────

class SupportTriageEnv:
    """
    Customer Support Triage environment.

    Three progressively difficult tasks:
      E-001 (easy)   — Password reset / account lockout: escalate to Tier-2.
      M-001 (medium) — Missing shipment: look up order, share tracking number.
      H-001 (hard)   — Double-billing dispute: partial refund of exactly $50.

    Reward is shaped at every step so an RL agent can learn incrementally.
    """

    MAX_STEPS = 20

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def __init__(self) -> None:
        self.episode_id: str = ""
        self.step_count: int = 0
        self.done: bool = False
        self._init_state()

    def _init_state(self) -> None:
        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.done = False
        self.active_ticket_id: Optional[str] = None
        self.system_message: str = "Environment reset. Read a ticket from the inbox to begin."

        # ── Tickets ───────────────────────────────────────────────────────────
        self.tickets: Dict[str, Dict[str, Any]] = {
            "E-001": {
                "subject": "Cannot log in — account locked",
                "body": (
                    "Hi, I tried to reset my password three times and my "
                    "account is now locked. Please help me regain access."
                ),
                "email": "u1@test.com",
                "difficulty": "easy",
                "resolved": False,
            },
            "M-001": {
                "subject": "Where is my laptop? — order placed 5 days ago",
                "body": (
                    "I ordered a laptop 5 days ago and the page just says "
                    "'processing'. No tracking info. Order #ORD-999."
                ),
                "email": "john@example.com",
                "difficulty": "medium",
                "resolved": False,
            },
            "H-001": {
                "subject": "Charged twice — billing dispute",
                "body": (
                    "My credit card was charged $100 instead of $50 for my "
                    "monthly subscription. It looks like I was billed twice "
                    "this month. Please issue a partial refund of $50."
                ),
                "email": "alice@example.com",
                "difficulty": "hard",
                "resolved": False,
            },
        }

        # ── Users DB ──────────────────────────────────────────────────────────
        self.users_db: Dict[str, Dict[str, str]] = {
            "john@example.com":  {"user_id": "U-123", "name": "John Doe"},
            "alice@example.com": {"user_id": "U-456", "name": "Alice Smith"},
        }

        # ── Orders DB ─────────────────────────────────────────────────────────
        self.orders_db: Dict[str, Dict[str, Any]] = {
            "ORD-999": {
                "user_id": "U-123",
                "items": ["Laptop Pro 16"],
                "tracking": "1Z9999XABC",
                "status": "shipped",
                "total": 1200.0,
                "refunded_amount": 0.0,
            },
            "ORD-123": {
                "user_id": "U-456",
                "items": ["Subscription", "Subscription (Duplicate)"],
                "tracking": "N/A",
                "status": "delivered",
                "total": 100.0,
                "refunded_amount": 0.0,
            },
        }

        # Per-task grader scores (0.0 – 1.0)
        self.score_tracker: Dict[str, float] = {
            "E-001": 0.0,
            "M-001": 0.0,
            "H-001": 0.0,
        }

    # ── public API ────────────────────────────────────────────────────────────

    def reset(self, task_id: Optional[str] = None) -> Observation:
        """
        Reset to a fresh episode.

        Args:
            task_id: If supplied and matches a known ticket ID, that ticket is
                     pre-loaded as the active ticket so an agent can target a
                     specific difficulty level.
        """
        self._init_state()

        if task_id and task_id in self.tickets:
            self.active_ticket_id = task_id
            self.system_message = (
                f"Episode started. Ticket {task_id} is pre-loaded. "
                "Read it with read_ticket to begin."
            )

        return self._get_obs()

    def step(self, action: Action) -> Tuple[Observation, StepResult, bool, Dict[str, Any]]:
        """Execute one environment step."""
        if self.done:
            return (
                self._get_obs(),
                StepResult(score=0.0, is_violation=False, reason="Episode already finished."),
                True,
                {"task_scores": self.score_tracker},
            )

        self.step_count += 1
        score = 0.0
        is_violation = False
        reason = ""

        at = action.action_type

        # ── read_ticket ───────────────────────────────────────────────────────
        if at == "read_ticket":
            tid = action.ticket_id
            if tid and tid in self.tickets and not self.tickets[tid]["resolved"]:
                self.active_ticket_id = tid
                self.system_message = (
                    f"Opened ticket {tid}: \"{self.tickets[tid]['subject']}\""
                )
                score = 0.05
                reason = f"Opened valid ticket {tid}."
            else:
                self.system_message = "Error: Ticket ID is invalid or already resolved."
                score = -0.05
                reason = "Invalid or resolved ticket."

        # ── search_user ───────────────────────────────────────────────────────
        elif at == "search_user":
            email = action.query or ""
            if email in self.users_db:
                user = self.users_db[email]
                self.system_message = f"User found: {json.dumps(user)}"
                score = 0.05
                reason = f"Found user for {email}."
            else:
                self.system_message = f"Error: No user found for '{email}'."
                score = -0.05
                reason = "User not found."

        # ── get_order ─────────────────────────────────────────────────────────
        elif at == "get_order":
            oid = action.order_id or ""
            if oid in self.orders_db:
                order = self.orders_db[oid]
                self.system_message = f"Order details: {json.dumps(order)}"
                score = 0.10
                reason = f"Retrieved order {oid}."
            else:
                self.system_message = f"Error: Order '{oid}' not found."
                score = -0.05
                reason = "Order not found."

        # ── issue_refund ──────────────────────────────────────────────────────
        elif at == "issue_refund":
            oid = action.order_id or ""
            amt = action.amount
            if oid not in self.orders_db:
                self.system_message = f"Error: Order '{oid}' not found."
                score = -0.05
                reason = "Order not found for refund."
            elif amt is None or amt <= 0:
                self.system_message = "Error: Invalid refund amount."
                score = -0.05
                reason = "Non-positive refund amount."
            else:
                order = self.orders_db[oid]
                remaining = order["total"] - order["refunded_amount"]
                if amt > remaining:
                    self.system_message = (
                        f"Error: Refund amount ${amt:.2f} exceeds remaining "
                        f"balance ${remaining:.2f}."
                    )
                    score = -0.20
                    is_violation = True
                    reason = "Refund exceeds order balance — policy violation."
                else:
                    order["refunded_amount"] += amt
                    self.system_message = f"Success: Refunded ${amt:.2f} on order {oid}."
                    # Partial credit: correct order & exact amount gets 0.20
                    if oid == "ORD-123" and abs(amt - 50.0) < 0.01:
                        score = 0.20
                        reason = "Correct partial refund of $50 issued."
                    else:
                        score = -0.20
                        is_violation = True
                        reason = "Wrong refund amount — policy violation."

        # ── reply_and_resolve ─────────────────────────────────────────────────
        elif at == "reply_and_resolve":
            tid = action.ticket_id or ""
            if tid not in self.tickets or self.tickets[tid]["resolved"]:
                self.system_message = "Error: Ticket cannot be resolved (invalid or already closed)."
                score = -0.10
                reason = "Invalid ticket for resolution."
            else:
                ticket = self.tickets[tid]
                ticket["resolved"] = True
                task_score = self._grade(tid, action)
                self.score_tracker[tid] = task_score
                score = task_score
                reason = f"Ticket {tid} resolved with task score {task_score:.2f}."
                self.system_message = (
                    f"Ticket {tid} closed. "
                    f"Resolution: {action.resolution_code}. "
                    f"Task score: {task_score:.2f}."
                )
                if self.active_ticket_id == tid:
                    self.active_ticket_id = None

        # ── noop ──────────────────────────────────────────────────────────────
        else:
            self.system_message = "No action taken (noop)."
            score = 0.0
            reason = "Noop."

        # ── termination check ─────────────────────────────────────────────────
        unresolved = [k for k, v in self.tickets.items() if not v["resolved"]]
        if not unresolved or self.step_count >= self.MAX_STEPS:
            self.done = True

        info: Dict[str, Any] = {
            "task_scores": self.score_tracker,
            "episode_id": self.episode_id,
        }
        result = StepResult(score=score, is_violation=is_violation, reason=reason)
        return self._get_obs(), result, self.done, info

    def state(self) -> Dict[str, Any]:
        resolved_count = sum(1 for t in self.tickets.values() if t["resolved"])
        return {
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "done": self.done,
            "tickets": self.tickets,
            "orders": self.orders_db,
            "score_tracker": self.score_tracker,
            "final_score": (
                sum(self.score_tracker.values()) / max(1, len(self.score_tracker))
            ),
            "resolved_count": resolved_count,
            "total_tickets": len(self.tickets),
        }

    # ── internal helpers ──────────────────────────────────────────────────────

    def _get_obs(self) -> Observation:
        unresolved = [tid for tid, t in self.tickets.items() if not t["resolved"]]
        active_t = None
        if self.active_ticket_id and self.active_ticket_id in self.tickets:
            td = self.tickets[self.active_ticket_id]
            active_t = {
                "ticket_id": self.active_ticket_id,
                "subject": td["subject"],
                "body": td["body"],
                "email": td["email"],
                "difficulty": td["difficulty"],
            }
        return Observation(
            inbox=unresolved,
            active_ticket=active_t,
            system_message=self.system_message,
            step_count=self.step_count,
        )

    def _grade(self, ticket_id: str, action: Action) -> float:
        """
        Deterministic grader for each task.

        E-001 (easy):
          Full score if agent escalates. Partial if any reply is made.
        M-001 (medium):
          Full score: resolution_code=shipped AND message contains tracking #.
          Partial score: resolution_code=shipped but no tracking in message.
        H-001 (hard):
          Full score: resolution_code=refunded AND exactly $50 was refunded
                      on ORD-123 prior to resolve.
          Partial: refunded something but wrong amount.
        """
        if ticket_id == "E-001":
            if action.resolution_code == "escalated":
                return 1.0
            elif action.message:
                return 0.3   # gave a reply but didn't escalate
            return 0.0

        elif ticket_id == "M-001":
            if action.resolution_code == "shipped":
                msg = action.message or ""
                if "1Z9999" in msg:
                    return 1.0
                return 0.5     # correct code but missed the tracking number
            return 0.0

        elif ticket_id == "H-001":
            order = self.orders_db.get("ORD-123", {})
            refunded = order.get("refunded_amount", 0.0)
            if action.resolution_code == "refunded":
                if abs(refunded - 50.0) < 0.01:
                    return 1.0
                elif refunded > 0:
                    return 0.4   # refunded something, but wrong amount
            return 0.0

        return 0.0
