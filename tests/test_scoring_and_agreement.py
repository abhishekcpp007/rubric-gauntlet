import pytest

from rubric_gauntlet.agreement import cohen_kappa, raw_agreement
from rubric_gauntlet.judges import HeuristicJudge, Verdict
from rubric_gauntlet.scoring import grade_response, score_verdicts

from .conftest import make_task


class FlakyJudge:
    """Returns a scripted sequence of verdicts for criterion 'c'."""

    name = "flaky"

    def __init__(self, seq):
        self.seq = list(seq)
        self.calls = 0

    def judge(self, task, criteria, text):
        met = self.seq[self.calls % len(self.seq)]
        self.calls += 1
        return {c.id: Verdict(met, method="llm") for c in criteria}


def test_score_and_pass_rules():
    task = make_task(rubric=[
        {"id": "r", "text": "x", "weight": 2},
        {"id": "b", "kind": "bonus", "text": "y", "weight": 2},
        {"id": "p", "kind": "penalty", "text": "z", "weight": 1},
    ])
    v = lambda r, b, p: {"r": Verdict(r), "b": Verdict(b), "p": Verdict(p)}
    assert score_verdicts(task, v(True, True, False), 0.6) == (1.0, True)
    assert score_verdicts(task, v(True, False, False), 0.6) == (0.5, False)   # below threshold
    assert score_verdicts(task, v(True, False, False), 0.5) == (0.5, True)
    assert score_verdicts(task, v(False, True, False), 0.0)[1] is False       # required missed
    score, passed = score_verdicts(task, v(True, True, True), 0.6)
    assert score == pytest.approx(0.75) and passed is False                    # penalty fails it


def test_checks_run_without_judge_calls():
    task = make_task(rubric=[
        {"id": "a", "text": "Gives 42", "check": {"type": "regex", "pattern": "42"}},
        {"id": "b", "text": "Shows 6 x 7", "check": {"type": "contains_any", "values": ["6 x 7"]}},
        {"id": "c", "text": "Something", "check": {"type": "contains_any", "values": ["zzz"]}},
    ])
    judge = FlakyJudge([True])
    g = grade_response(task, "r", "6 x 7 = 42", judge)
    assert judge.calls == 0
    assert {k: v.met for k, v in g.verdicts.items()} == {"a": True, "b": True, "c": False}
    assert all(v.method == "check" for v in g.verdicts.values())


def test_majority_vote_and_consistency():
    task = make_task()
    judge = FlakyJudge([True, False, True])
    g = grade_response(task, "r", "6 x 7 = 42\nAnswer: 42", judge, k=3)
    assert judge.calls == 3
    assert g.verdicts["c"].met is True
    assert g.consistency["c"] == pytest.approx(2 / 3)


def test_empty_response_skips_judge():
    judge = FlakyJudge([True])
    g = grade_response(make_task(), "r", "   ", judge)
    assert judge.calls == 0 and g.score == 0 and not g.passed


def test_heuristic_judge_never_triggers_penalties():
    task = make_task(rubric=[{"id": "p", "kind": "penalty", "text": "Says the answer is 41"}])
    out = HeuristicJudge().judge(task, task.rubric, "the answer is 41")
    assert out["p"].met is False


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert cohen_kappa([True, True], [True, True]) == 1.0
    assert cohen_kappa([True, True], [False, False]) == 0.0
    # Classic 2x2 example: po = 0.7, pe = 0.5 -> kappa 0.4
    a = [True] * 5 + [False] * 5
    b = [True] * 4 + [False] + [True, True] + [False] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert raw_agreement(a, b) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        cohen_kappa([], [])
