"""Data model for expert-authored tasks and their grading rubrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Kind = Literal["required", "bonus", "penalty"]


class Check(BaseModel):
    """A deterministic check that grades a criterion without an LLM."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["regex", "contains_all", "contains_any"]
    pattern: str | None = None
    values: list[str] = Field(default_factory=list)
    case_sensitive: bool = False

    @model_validator(mode="after")
    def _validate(self) -> "Check":
        if self.type == "regex":
            if not self.pattern:
                raise ValueError("a regex check needs 'pattern'")
            try:
                re.compile(self.pattern)
            except re.error as e:
                raise ValueError(f"invalid regex {self.pattern!r}: {e}") from e
        elif not self.values:
            raise ValueError(f"a {self.type} check needs 'values'")
        return self

    def evaluate(self, text: str) -> bool:
        if self.type == "regex":
            flags = 0 if self.case_sensitive else re.IGNORECASE
            return re.search(self.pattern or "", text, flags) is not None
        hay = text if self.case_sensitive else text.lower()
        vals = self.values if self.case_sensitive else [v.lower() for v in self.values]
        hits = [v in hay for v in vals]
        return all(hits) if self.type == "contains_all" else any(hits)


class Criterion(BaseModel):
    """One rubric line.

    kind:
      required - must be met for the response to pass
      bonus    - adds to the score, not needed to pass
      penalty  - met means the response made this error; any met penalty fails it
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    weight: float = 1.0
    kind: Kind = "required"
    check: Check | None = None


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str = "unknown"
    text: str


class Task(BaseModel):
    """An expert-authored task: a prompt, a reference answer and a rubric.

    responses:    model outputs already collected for this task (optional)
    human_labels: expert grades, response_id -> criterion_id -> met (optional)
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: str = "general"
    prompt: str
    reference_answer: str
    rubric: list[Criterion]
    responses: list[Response] = Field(default_factory=list)
    human_labels: dict[str, dict[str, bool]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> "Task":
        ids = [c.id for c in self.rubric]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate criterion ids: {sorted(dupes)}")
        response_ids = {r.id for r in self.responses}
        for rid, labels in self.human_labels.items():
            if rid not in response_ids:
                raise ValueError(f"human_labels names unknown response {rid!r}")
            unknown = set(labels) - set(ids)
            if unknown:
                raise ValueError(f"human_labels[{rid!r}] names unknown criteria {sorted(unknown)}")
        return self

    def criterion(self, cid: str) -> Criterion:
        return next(c for c in self.rubric if c.id == cid)


def load_tasks(path: str | Path) -> list[Task]:
    """Load one task file, or every *.json file in a directory (sorted by name)."""
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no task files found at {p}")
    tasks = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        tasks.extend(Task.model_validate(item) for item in items)
    return tasks
