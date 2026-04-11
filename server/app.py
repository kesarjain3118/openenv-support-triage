"""
OpenEnv – Customer Support Triage Environment
FastAPI server that exposes: /reset  /step  /state  /schema  /health
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import sys
import os

# Add parent directory to path so it can find env.py
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from env import Action, Observation, SupportTriageEnv

# ── App & CORS ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="OpenEnv – SupportTriageEnv",
    description=(
        "An autonomous customer-support triage environment with 3 progressively "
        "difficult tasks (easy / medium / hard) and deterministic graders."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton environment — one episode per server instance (stateless HF Space)
environment = SupportTriageEnv()


# ── Request / Response models ─────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: Optional[str] = None   # allow validator to pass task_id


class ResetResponse(BaseModel):
    observation: Observation
    task_id: Optional[str] = None
    episode_id: str
    done: bool


class StepRequest(BaseModel):
    """OpenEnv standard: action is WRAPPED inside a StepRequest body."""
    action: Action


class StepResponse(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=JSONResponse)
@app.post("/", response_class=JSONResponse)
async def root(request: Request):
    """Health-ping — OpenEnv validator requires 200 here."""
    try:
        await request.json()
    except Exception:
        pass
    return {"status": "ok", "environment": "SupportTriageEnv", "version": "1.0.0"}


@app.get("/health", response_class=JSONResponse)
async def health():
    """Secondary health check used by HF Space ping."""
    return {"status": "healthy"}


@app.post("/reset", response_model=ResetResponse)
async def reset(body: Optional[ResetRequest] = None):
    """
    Reset the environment to a fresh episode.

    Accepts an optional JSON body: { "task_id": "E-001" }
    Returns the initial observation wrapped in ResetResponse.
    """
    task_id = body.task_id if body else None
    obs = environment.reset(task_id=task_id)
    return ResetResponse(
        observation=obs,
        task_id=task_id,
        episode_id=environment.episode_id,
        done=environment.done,
    )


@app.post("/step", response_model=StepResponse)
async def step(body: StepRequest):
    """
    Execute one action inside the environment.

    Body: { "action": { "action_type": "...", ... } }
    Returns observation, scalar reward, done flag, and info dict.
    """
    obs, result, done, info = environment.step(body.action)
    return StepResponse(
        observation=obs,
        reward=float(result.score),
        done=done,
        info={
            **info,
            "is_violation": result.is_violation,
            "reason": result.reason,
        },
    )


@app.get("/state", response_class=JSONResponse)
@app.post("/state", response_class=JSONResponse)
async def state(request: Request):
    """Return full internal state for debugging / grading."""
    try:
        await request.json()
    except Exception:
        pass
    return environment.state()


@app.get("/schema", response_class=JSONResponse)
async def schema():
    """
    Return JSON schemas for Action and Observation.
    Required by openenv validate.
    """
    return {
        "action": Action.model_json_schema(),
        "observation": Observation.model_json_schema(),
    }

def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
