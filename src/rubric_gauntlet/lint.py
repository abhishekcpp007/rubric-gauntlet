"""Deterministic rubric linter: catches the most common authoring mistakes without an LLM."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .schema import Task
from .text import content_words, jaccard, ngrams, words

Severity = str  # "error" | "warning" | "info"


@dataclass
class Finding:
    code: str
    severity: Severity
    message: str
    criterion_id: str | None = None
    source: str = "lint"

    def to_dict(self) -> dict:
        return asdict(self)


# Words that make a criterion depend on the grader's taste rather than the response.
VAGUE = (
    "good", "well", "clear", "clearly", "appropriate", "appropriately", "adequate",
    "adequately", "proper", "properly", "reasonable", "thorough", "thoroughly",
    "comprehensive", "detailed", "relevant", "sufficient", "sufficiently",
    "nice", "solid", "high-quality", "well-organized",
)
# Deliberately absent: words like "effective" or "strong" that are terms of art in
# expert domains ("effective revocation" in contract law, "strong acid" in chemistry).
SUBJECTIVE = ("insightful", "creative", "engaging", "interesting", "compelling", "elegant", "impressive")

_VAGUE_RE = re.compile(r"\b(" + "|".join(map(re.escape, VAGUE)) + r")\b", re.IGNORECASE)
_SUBJ_RE = re.compile(r"\b(" + "|".join(map(re.escape, SUBJECTIVE)) + r")\b", re.IGNORECASE)

MIN_CRITERIA, MAX_CRITERIA = 3, 20
MAX_CRITERION_WORDS = 40
DUPLICATE_JACCARD = 0.6
LEAK_NGRAM = 5
LEAK_RATIO = 0.3


def lint_task(task: Task) -> list[Finding]:
    out: list[Finding] = []
    rubric = task.rubric

    if len(rubric) < MIN_CRITERIA:
        out.append(Finding("RUBRIC_TOO_SMALL", "warning",
                           f"Rubric has {len(rubric)} criteria; fewer than {MIN_CRITERIA} rarely separates good from bad responses."))
    if len(rubric) > MAX_CRITERIA:
        out.append(Finding("RUBRIC_TOO_LARGE", "warning",
                           f"Rubric has {len(rubric)} criteria; graders and judges lose consistency past {MAX_CRITERIA}."))
    if not any(c.kind == "required" for c in rubric):
        out.append(Finding("NO_REQUIRED", "error", "No 'required' criterion, so any response can pass."))

    for c in rubric:
        if c.weight <= 0:
            out.append(Finding("BAD_WEIGHT", "error", f"Weight must be positive (got {c.weight}).", c.id))

        if c.check is None:
            plain = re.sub(r"\bas well as\b", " ", c.text, flags=re.IGNORECASE)
            vague = sorted({m.lower() for m in _VAGUE_RE.findall(plain)})
            if vague:
                out.append(Finding("VAGUE_LANGUAGE", "warning",
                                   f"Vague wording {vague}: two graders can disagree on it. State the observable thing to look for.", c.id))
            subj = sorted({m.lower() for m in _SUBJ_RE.findall(c.text)})
            if subj:
                out.append(Finding("SUBJECTIVE", "warning",
                                   f"Subjective wording {subj} cannot be verified from the response alone.", c.id))

        if ";" in c.text or " as well as " in c.text.lower() or len(re.findall(r"\band\b", c.text.lower())) >= 2:
            out.append(Finding("COMPOUND", "warning",
                               "Looks like several checks in one line. Split it so each criterion can be met or missed on its own.", c.id))

        n_words = len(words(c.text))
        if n_words > MAX_CRITERION_WORDS:
            out.append(Finding("TOO_LONG", "info", f"{n_words} words; long criteria are graded inconsistently.", c.id))

        if c.check is not None and c.kind == "required" and c.check.evaluate(task.prompt):
            out.append(Finding("CHECK_MATCHES_PROMPT", "error",
                               "The prompt alone satisfies this criterion's check: either the answer is in the question, "
                               "or the check gives credit for repeating it.", c.id))

    for i, a in enumerate(rubric):
        for b in rubric[i + 1 :]:
            sim = jaccard(set(content_words(a.text)), set(content_words(b.text)))
            if sim >= DUPLICATE_JACCARD:
                out.append(Finding("NEAR_DUPLICATE", "warning",
                                   f"Overlaps {b.id!r} (similarity {sim:.2f}); the same behavior gets counted twice.", a.id))

    ref_grams = ngrams(words(task.reference_answer), LEAK_NGRAM)
    if ref_grams:
        shared = ref_grams & ngrams(words(task.prompt), LEAK_NGRAM)
        ratio = len(shared) / len(ref_grams)
        if ratio >= LEAK_RATIO:
            out.append(Finding("LEAK_PROMPT_NGRAM", "error",
                               f"{ratio:.0%} of the reference answer's {LEAK_NGRAM}-word phrases appear in the prompt."))

    return out
