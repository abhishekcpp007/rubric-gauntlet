"""Claude reviews each rubric criterion the way an experienced rubric reviewer would."""

from __future__ import annotations

from typing import Any

from .claude import DEFAULT_MODEL, call_json
from .lint import Finding
from .schema import Task

SYSTEM = """You review grading rubrics for expert-written AI training tasks. A good criterion is:
- atomic: it checks exactly one thing, so it can be met or missed on its own;
- objective: two independent expert graders would agree whether a response meets it;
- verifiable: it can be decided from the response text alone, without outside context;
- consistent: a response matching the reference answer meets it (or, for a penalty, does not trigger it).
Be strict but fair: flag a property as false only when there is a concrete problem, and say what it is."""


def _schema(ids: list[str]) -> dict:
    item = {
        "type": "object",
        "properties": {
            "criterion_id": {"type": "string", "enum": ids},
            "atomic": {"type": "boolean"},
            "objective": {"type": "boolean"},
            "verifiable": {"type": "boolean"},
            "consistent_with_reference": {"type": "boolean"},
            "problem": {"type": "string"},
            "suggested_rewrite": {"type": "string"},
        },
        "required": ["criterion_id", "atomic", "objective", "verifiable",
                     "consistent_with_reference", "problem", "suggested_rewrite"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"reviews": {"type": "array", "items": item}},
        "required": ["reviews"],
        "additionalProperties": False,
    }


def llm_lint_task(client: Any, task: Task, model: str = DEFAULT_MODEL, effort: str = "high") -> list[Finding]:
    crit = "\n".join(f"- [{c.id}] ({c.kind}, weight {c.weight}) {c.text}" for c in task.rubric)
    user = (
        f"<task_prompt>\n{task.prompt}\n</task_prompt>\n\n"
        f"<reference_answer>\n{task.reference_answer}\n</reference_answer>\n\n"
        f"<rubric>\n{crit}\n</rubric>\n\n"
        "Review every criterion. Leave problem and suggested_rewrite empty for a criterion with no problems."
    )
    data = call_json(client, model=model, effort=effort, system=SYSTEM, user=user,
                     schema=_schema([c.id for c in task.rubric]))
    out: list[Finding] = []
    for r in data["reviews"]:
        failed = [k for k in ("atomic", "objective", "verifiable", "consistent_with_reference") if not r[k]]
        if not failed:
            continue
        severity = "error" if "consistent_with_reference" in failed else "warning"
        msg = f"Not {', '.join(failed)}: {r['problem']}"
        if r["suggested_rewrite"]:
            msg += f" Suggested: \"{r['suggested_rewrite']}\""
        out.append(Finding("LLM_REVIEW", severity, msg, r["criterion_id"], source="claude"))
    return out
