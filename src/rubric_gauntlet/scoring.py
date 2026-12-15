"""Hybrid grading: deterministic checks first, then a judge for everything else."""

from __future__ import annotations

from dataclasses import dataclass, field

from .judges import Judge, Verdict
from .schema import Task


@dataclass
class Grade:
    response_id: str
    verdicts: dict[str, Verdict]
    score: float
    passed: bool
    consistency: dict[str, float] = field(default_factory=dict)  # per judged criterion, k > 1
    error: str | None = None

    def relied_on(self, method: str) -> bool:
        """True if any met required/bonus criterion was decided by `method`."""
        return any(v.met and v.method == method for v in self.verdicts.values())

    def to_dict(self) -> dict:
        return {
            "response_id": self.response_id,
            "score": round(self.score, 4),
            "passed": self.passed,
            "verdicts": {k: v.to_dict() for k, v in self.verdicts.items()},
            "consistency": self.consistency,
            "error": self.error,
        }


def score_verdicts(task: Task, verdicts: dict[str, Verdict], threshold: float) -> tuple[float, bool]:
    """Score in [0, 1]: earned positive weight minus penalty weight, over total positive weight.

    A response passes when every required criterion is met, no penalty is met,
    and the score is at least `threshold`.
    """
    positive = [c for c in task.rubric if c.kind != "penalty"]
    total = sum(c.weight for c in positive) or 1.0
    earned = sum(c.weight for c in positive if verdicts[c.id].met)
    lost = sum(c.weight for c in task.rubric if c.kind == "penalty" and verdicts[c.id].met)
    score = max(0.0, min(1.0, (earned - lost) / total))
    required_ok = all(verdicts[c.id].met for c in task.rubric if c.kind == "required")
    no_penalty = not any(verdicts[c.id].met for c in task.rubric if c.kind == "penalty")
    return score, required_ok and no_penalty and score >= threshold


def grade_response(task: Task, response_id: str, text: str, judge: Judge,
                   k: int = 1, threshold: float = 0.6) -> Grade:
    verdicts: dict[str, Verdict] = {}
    for c in task.rubric:
        if c.check is not None:
            verdicts[c.id] = Verdict(c.check.evaluate(text), rationale=f"{c.check.type} check", method="check")

    judged = [c for c in task.rubric if c.check is None]
    consistency: dict[str, float] = {}
    if judged:
        if not text.strip():
            for c in judged:
                verdicts[c.id] = Verdict(False, rationale="empty response", method="check")
        else:
            samples = [judge.judge(task, judged, text) for _ in range(max(1, k))]
            for c in judged:
                votes = [s[c.id].met for s in samples]
                majority = votes.count(True) > len(votes) / 2
                verdicts[c.id] = next(s[c.id] for s in samples if s[c.id].met == majority)
                if len(votes) > 1:
                    consistency[c.id] = max(votes.count(True), votes.count(False)) / len(votes)

    score, passed = score_verdicts(task, verdicts, threshold)
    return Grade(response_id, verdicts, score, passed, consistency)
