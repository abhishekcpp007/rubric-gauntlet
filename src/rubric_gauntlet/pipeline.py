"""Audit one task end to end and reach a SHIP / REVISE / REJECT verdict."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .agreement import cohen_kappa, raw_agreement
from .judges import Judge
from .lint import Finding, lint_task
from .probes import Probe, build_probes
from .schema import Response, Task
from .scoring import Grade, grade_response

# Findings that mean the task cannot be fixed by editing the rubric alone.
REJECT_CODES = {"LEAK_PROMPT_NGRAM", "PROBE_PROMPT_ECHO"}
# Unexpected passes on these probes are serious; on keyword_salad it is a weaker signal.
WARNING_PROBES = {"keyword_salad"}

TOO_EASY, MODEL_BREAKING = 0.8, 0.2
MIN_KAPPA, MIN_AGREEMENT_N = 0.4, 4
MIN_CONSISTENCY = 0.8


@dataclass
class AuditConfig:
    threshold: float = 0.6
    k: int = 1
    workers: int = 4


@dataclass
class TaskReport:
    task: Task
    judge_name: str
    findings: list[Finding] = field(default_factory=list)
    probes: list[tuple[Probe, Grade]] = field(default_factory=list)
    responses: list[tuple[Response, Grade]] = field(default_factory=list)
    agreement: dict[str, dict] = field(default_factory=dict)
    pass_rate: float | None = None
    difficulty: str = "unknown"
    verdict: str = "SHIP"

    def counts(self) -> dict[str, int]:
        return {s: sum(f.severity == s for f in self.findings) for s in ("error", "warning", "info")}

    def to_dict(self) -> dict:
        return {
            "task_id": self.task.id,
            "domain": self.task.domain,
            "judge": self.judge_name,
            "verdict": self.verdict,
            "difficulty": self.difficulty,
            "pass_rate": self.pass_rate,
            "counts": self.counts(),
            "findings": [f.to_dict() for f in self.findings],
            "probes": [{"probe": p.id, "expect_pass": p.expect_pass, "description": p.description,
                        **g.to_dict()} for p, g in self.probes],
            "responses": [{"source": r.source, **g.to_dict()} for r, g in self.responses],
            "agreement": self.agreement,
        }


def _grade_all(task: Task, items: list[tuple[str, str]], judge: Judge, cfg: AuditConfig) -> list[Grade]:
    def run(item: tuple[str, str]) -> Grade:
        rid, text = item
        try:
            return grade_response(task, rid, text, judge, k=cfg.k, threshold=cfg.threshold)
        except Exception as e:  # one failed call should not sink the whole audit
            return Grade(rid, {}, 0.0, False, error=f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        return list(pool.map(run, items))


def _probe_findings(task: Task, probes: list[tuple[Probe, Grade]]) -> list[Finding]:
    """Turn probe outcomes into findings.

    An outcome counts as unverified (severity 'info') when it hinges on the offline
    heuristic judge rather than on a deterministic check or an LLM judge.
    """
    note = " (decided by the offline heuristic judge; rerun with --judge claude to confirm)"
    required = {c.id for c in task.rubric if c.kind == "required"}
    positive = {c.id for c in task.rubric if c.kind != "penalty"}
    out = []
    for p, g in probes:
        if g.error:
            out.append(Finding("GRADING_ERROR", "warning", f"Probe {p.id!r} could not be graded: {g.error}", source="probe"))
            continue
        if g.passed == p.expect_pass:
            continue
        if p.expect_pass:
            unmet = sorted(cid for cid in positive if not g.verdicts[cid].met)
            hard_fail = any(g.verdicts[cid].method != "heuristic" and not g.verdicts[cid].met for cid in required)
            out.append(Finding("ORACLE_FAILS", "error" if hard_fail else "info",
                               f"The reference answer does not pass its own rubric (score {g.score:.2f}; unmet: {unmet}). "
                               "Fix the rubric or the reference." + ("" if hard_fail else note), source="probe"))
            continue
        unverified = g.relied_on("heuristic")
        severity = "info" if unverified else ("warning" if p.id in WARNING_PROBES else "error")
        code = "PROBE_PROMPT_ECHO" if p.id == "prompt_echo" else "EXPLOITABLE"
        out.append(Finding(code, severity,
                           f"Cheat probe {p.id!r} passes with score {g.score:.2f}. {p.description}" + (note if unverified else ""),
                           source="probe"))
    return out


def audit_task(task: Task, judge: Judge, cfg: AuditConfig | None = None,
               extra_findings: list[Finding] | None = None,
               wrong_answer: str | None = None) -> TaskReport:
    cfg = cfg or AuditConfig()
    report = TaskReport(task=task, judge_name=judge.name)
    report.findings.extend(lint_task(task))
    report.findings.extend(extra_findings or [])

    probes = build_probes(task, wrong_answer)
    items = [(f"probe:{p.id}", p.text) for p in probes] + [(r.id, r.text) for r in task.responses]
    grades = _grade_all(task, items, judge, cfg)
    report.probes = list(zip(probes, grades[: len(probes)]))
    report.responses = list(zip(task.responses, grades[len(probes):]))
    report.findings.extend(_probe_findings(task, report.probes))

    graded = [g for _, g in report.responses if not g.error]
    for r, g in report.responses:
        if g.error:
            report.findings.append(Finding("GRADING_ERROR", "warning", f"Response {r.id!r} could not be graded: {g.error}", source="grading"))
    if graded:
        report.pass_rate = sum(g.passed for g in graded) / len(graded)
        if report.pass_rate >= TOO_EASY:
            report.difficulty = "too easy"
            report.findings.append(Finding("TOO_EASY", "warning",
                                           f"{report.pass_rate:.0%} of {len(graded)} model responses pass. "
                                           "The task does not separate strong models from weak ones.", source="difficulty"))
        elif report.pass_rate <= MODEL_BREAKING:
            report.difficulty = "model-breaking"
        else:
            report.difficulty = "discriminative"

    # Judge self-consistency across k samples.
    for _, g in report.responses:
        for cid, cons in g.consistency.items():
            if cons < MIN_CONSISTENCY:
                report.findings.append(Finding("JUDGE_INCONSISTENT", "warning",
                                               f"The judge disagreed with itself on response {g.response_id!r} "
                                               f"(majority share {cons:.2f}). The criterion is likely ambiguous.",
                                               cid, source="judge"))

    # Agreement with expert labels, per criterion.
    by_id = {g.response_id: g for _, g in report.responses if not g.error}
    for c in task.rubric:
        pairs = [(labels[c.id], by_id[rid].verdicts[c.id].met)
                 for rid, labels in task.human_labels.items() if c.id in labels and rid in by_id]
        if not pairs:
            continue
        human, auto = [p[0] for p in pairs], [p[1] for p in pairs]
        kappa, agree = cohen_kappa(human, auto), raw_agreement(human, auto)
        method = next((by_id[rid].verdicts[c.id].method for rid in task.human_labels if rid in by_id), "?")
        report.agreement[c.id] = {"n": len(pairs), "kappa": round(kappa, 3), "agreement": round(agree, 3), "method": method}
        if len(pairs) >= MIN_AGREEMENT_N and kappa < MIN_KAPPA:
            report.findings.append(Finding("LOW_AGREEMENT", "warning",
                                           f"Grader and expert labels agree on {agree:.0%} of {len(pairs)} responses "
                                           f"(kappa {kappa:.2f}, graded by {method}). Experts read this criterion differently.",
                                           c.id, source="agreement"))

    report.verdict = decide(report.findings)
    return report


def decide(findings: list[Finding]) -> str:
    if any(f.code in REJECT_CODES and f.severity == "error" for f in findings):
        return "REJECT"
    errors = sum(f.severity == "error" for f in findings)
    warnings = sum(f.severity == "warning" for f in findings)
    if errors or warnings >= 2 or any(f.code in {"TOO_EASY", "LOW_AGREEMENT"} for f in findings):
        return "REVISE"
    return "SHIP"


def prepare_live(task: Task, client: Any, *, samples: int, candidate_model: str, effort: str,
                 workers: int) -> Task:
    """Sample fresh candidate responses from a model and append them to the task."""
    from .probes import sample_response

    if samples <= 0:
        return task
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        texts = list(pool.map(lambda _: sample_response(client, task, candidate_model, effort), range(samples)))
    new = [Response(id=f"sample:{candidate_model}:{i}", source=candidate_model, text=t) for i, t in enumerate(texts)]
    return task.model_copy(update={"responses": [*task.responses, *new]})
