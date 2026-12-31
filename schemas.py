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

def parse_planner_output(raw: str) -> PlannerOutput:
    plan = PlannerOutput.model_validate(extract_json_object(raw))
        # Deterministic overrides — never trust the LLM alone on hard escalation rules
    override_reasons: list[str] = []

    if len(plan.files_to_modify) > 6:
        override_reasons.append( f"Plan modifies {len(plan.files_to_modify)} files (limit is 6).")
    if plan.risk_level == "high":
        override_reasons.append("Plan risk_level is 'high'.")

    if override_reasons:
        existing = (plan.escalation_reason or "").strip()
        all_reasons = [existing, *override_reasons] if existing else override_reasons
        plan = plan.model_copy(
            update={
                "requires_human": True,
                "escalation_reason": "; ".join(all_reasons),
            }
        )

    return plan

def parse_executor_output(raw: str) -> ExecutorOutput:
    output = ExecutorOutput.model_validate(extract_json_object(raw))

    if output.status == "blocked" and not output.blockers:
        fallback = output.notes.strip() or "Executor reported blocked without details."
        output = output.model_copy(update={"blockers": [fallback]})

    return output


    def parse_verifier_output(raw: str, verifiy_exit_code: int) -> VerifierOutput:
        lines = raw.splitlines()
        first_idx: int | None = None
        for idx, line in enumerate(lines):
            if line.strip():
                first_idx = idx
                break
        if first_idx is None:
                raise ValueError("Empty verifier response; first line must be PASS, FAIL, or ESCALATE.")

        first_line = lines[first_idx].strip()
        if first_line not in _VALID_VERDICTS:
            raise ValueError(
                f"Verifier first line must be strictly PASS, FAIL, or ESCALATE; got {first_line!r}."
            )   
        rest = "\n".join(lines[first_idx + 1 :])
        output = VerifierOutput.model_validate(extract_json_object(rest))
        if output.verdict != first_line:
            raise ValueError(
            f"Verifier verdict mismatch: first line is {first_line!r}, JSON verdict is {output.verdict!r}."
        )

    # Deterministic override — a failing verify.sh can NEVER pass
        if verify_exit_code != 0:
            updates: dict[str, Any] = {"checks_passed": False}
            if output.verdict == "PASS":
                issue = f"scripts/verify.sh exited with non-zero code {verify_exit_code}."
                updates["verdict"] = "FAIL"
                updates["issues"] = [*output.issues, issue]
                updates["retry_instructions"] = (
                output.retry_instructions
                or f"Fix all failures reported by scripts/verify.sh (exit code {verify_exit_code}) and re-run verification."
            )
            output = output.model_copy(update=updates)

        return output


