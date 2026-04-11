---
title: hackathon
emoji: 🎧
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
tags:
  - openenv
  - support-triage
  - fastapi
  - reinforcement-learning
short_description: OpenEnv customer support triage environment with 3 tasks
---

# 🎧 OpenEnv — Customer Support Triage Environment

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-brightgreen)](https://huggingface.co)
[![HF Space](https://img.shields.io/badge/HuggingFace-Space-yellow)](https://huggingface.co/spaces)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](https://python.org)

A production-grade **OpenEnv-compliant** environment for benchmarking autonomous LLM agents on real-world customer support tasks.  
Agents must triage tickets, query databases, issue partial refunds, and follow company policy — all scored deterministically.

---

## 📁 Project Structure

```
openenv-support-triage/
├── app.py            # FastAPI server — exposes /reset /step /state /schema /health
├── env.py            # SupportTriageEnv class + Pydantic models
├── inference.py      # Agent runner with [START]/[STEP]/[END] logging
├── test_env.py       # Local smoke-test (15 assertions)
├── openenv.yaml      # OpenEnv manifest with tasks array
├── requirements.txt  # Python dependencies
├── Dockerfile        # HF Spaces-compatible Docker image
└── README.md
```

---

## 🧠 Tasks

| ID    | Difficulty | Description | Optimal Actions |
|-------|-----------|-------------|-----------------|
| E-001 | Easy      | Account locked / password reset | `read_ticket` → `reply_and_resolve(escalated)` |
| M-001 | Medium    | Missing shipment inquiry | `read_ticket` → `search_user` → `get_order` → `reply_and_resolve(shipped, tracking)` |
| H-001 | Hard      | Double-billing dispute refund | `read_ticket` → `search_user` → `get_order` → `issue_refund($50)` → `reply_and_resolve(refunded)` |

Each task is graded **independently on 0.0 – 1.0**. The aggregate score is the mean.

---

## 🔌 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET/POST` | `/` | Health ping — must return 200 |
| `GET` | `/health` | HF Space readiness check |
| `POST` | `/reset` | Start a new episode. Body: `{"task_id": "E-001"}` (optional) |
| `POST` | `/step` | Execute an action. Body: `{"action": {...}}` |
| `GET/POST` | `/state` | Full internal state + scores |
| `GET` | `/schema` | JSON schema for Action + Observation |
| `GET` | `/docs` | Interactive Swagger UI |

### Example: POST /reset

```bash
curl -X POST https://YOUR-SPACE.hf.space/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "E-001"}'
```

Response:
```json
{
  "observation": {
    "inbox": ["E-001", "M-001", "H-001"],
    "active_ticket": { "ticket_id": "E-001", ... },
    "system_message": "...",
    "step_count": 0
  },
  "task_id": "E-001",
  "episode_id": "uuid-here",
  "done": false
}
```

### Example: POST /step

```bash
curl -X POST https://YOUR-SPACE.hf.space/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"action_type": "reply_and_resolve", "ticket_id": "E-001", "resolution_code": "escalated", "message": "Escalated."}}'
```

---

## ⚡ Available Actions

```json
{ "action_type": "read_ticket",      "ticket_id": "E-001" }
{ "action_type": "search_user",      "query": "john@example.com" }
{ "action_type": "get_order",        "order_id": "ORD-999" }
{ "action_type": "issue_refund",     "order_id": "ORD-123", "amount": 50.0 }
{ "action_type": "reply_and_resolve","ticket_id": "H-001", "resolution_code": "refunded", "message": "Done." }
{ "action_type": "noop" }
```

Resolution codes: `refunded` | `shipped` | `escalated` | `duplicate`

---

## 🏆 Reward Shaping

| Action | Reward |
|--------|--------|
| Read valid ticket | +0.05 |
| Search user (found) | +0.05 |
| Get order (found) | +0.10 |
| Correct partial refund ($50) | +0.20 |
| Resolve with perfect score | +1.0 |
| Invalid ticket / order | −0.05 |
| Policy violation (over-refund / wrong amount) | −0.20 |

---

## 🚀 Local Development

```bash
# Install
pip install -r requirements.txt

# Run smoke-test (no server needed)
python test_env.py

# Run server
uvicorn app:app --host 0.0.0.0 --port 7860 --reload

# Run inference agent (requires HF_TOKEN)
HF_TOKEN=hf_xxx MODEL_NAME=meta-llama/Meta-Llama-3-8B-Instruct python inference.py
```

---

## 🐳 Docker

```bash
docker build -t support-triage-env .
docker run -p 7860:7860 support-triage-env
```

---

## 📋 Inference Log Format

```
[START]
{"environment": "SupportTriageEnv", "model": "...", "episode_id": "..."}

[STEP]
{"step": 1, "action": {...}, "observation": {...}, "reward": 0.05, "done": false, ...}

[END]
{"episode_id": "...", "total_steps": 9, "final_task_scores": {...}, "aggregate_score": 1.0}
```

---

## ✅ openenv validate Checklist

- [x] `GET /` returns 200
- [x] `POST /reset` returns `{"observation": {...}, "episode_id": "...", "done": false}`
- [x] `POST /step` accepts `{"action": {...}}` and returns `{"observation": {...}, "reward": float, "done": bool}`
- [x] `GET /schema` returns `{"action": {...}, "observation": {...}}`
- [x] `GET /state` returns full state
- [x] CORS enabled (all origins)
- [x] Runs on port 7860 with `0.0.0.0` binding
- [x] Dockerfile builds and starts cleanly
- [x] `openenv.yaml` has `tasks` array with difficulty levels
- [x] `inference.py` at repo root with `[START]` / `[STEP]` / `[END]` format
- [x] All rewards are scalar floats in 0.0 – 1.0 range
- [x] 3 tasks with deterministic graders
