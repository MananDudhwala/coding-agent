from __future__ import annotations

from ast import List
import json
from typing import Any, Literal, TypedDict
import re
from pydantic import BaseModel, Field

RiskLevel = Literal["low","medium","high"]
ExecutorStatus = Literal["completed","blocked"]
Verdict = Literal["PASS","FAIL","ESCALATE"]

_VALID_VERDICTS = {"PASS","FAIL","ESCALATE"}
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

# ---------------------------------------------------------------------------
# LangGraph State (plain JSON/msgpack-native types only for strict msgpack!)
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    # identity and git isolation
    ticket_id: str
    task: str
    trace_id: str
    base_branch: str
    worktree_path: str
    branch_name: str

    # storage outputs (serialized via json.dump)
    plan: dict[str, Any] | None
    plan_approved: bool
    executor_output: dict[str, Any] | None
    verify_script_result: dict[str, Any] | None
    verifier_output: dict[str, Any] | None
    verifier_verdict: str

    # retry loop
    retry_count: int
    max_retries: int
    retry_instructions: str

    # Escalation & HITL
    escalation_source: str  # "" | "planner" | "executor" | "verifier" | "retry_limit" | "contract_error" | "verify_env"
    escalation_reason: str
    human_decision: str     # "" | "approve" | "retry" | "replan" | "reject"
    human_feedback: str
    hitl_events: list[dict[str, Any]]

    # Completion
    final_status: str       # "" | "COMPLETED" | "REJECTED"


class PlannerOutput(BaseModel):
    summary: str
    files_to_modify: List[str] = Field(default_factory=list)
    files_to_create: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    risk_level: RiskLevel
    requires_human: bool
    escalation_reason: str | None = None

class ExecutorOutput(BaseModel):
    status: ExecutorStatus
    modified_files: list[str] = Field(default_factory=list)
    tests_added_or_updated: list[str] = Field(default_factory=list)
    notes: str = ""
    blockers: list[str] = Field(default_factory=list)

class VerifierOutput(BaseModel):
    verdict: Verdict
    checks_passed: bool
    issues: list[str] = Field(default_factory=list)
    retry_instructions: str | None = None
    escalation_reason: str | None = None

# ---------------------------------------------------------------------------
# Parsing & Deterministic Guardrails
# ---------------------------------------------------------------------------

def extract_json_object(raw: str)->dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty input for JSON extraction")
        
    # Unwrap ```json ... ``` fences if present
    fence_match = _FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end <= start:
             raise ValueError(f"Could not find a JSON object in response: {raw[:200]!r}")
        try: 
            parsed =   parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON object in response: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object (dict), got {type(parsed).__name__}.")
    return parsed
