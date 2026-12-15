import json
from types import SimpleNamespace

from rubric_gauntlet.cli import main
from rubric_gauntlet.judges import ClaudeJudge, HeuristicJudge
from rubric_gauntlet.pipeline import audit_task, decide
from rubric_gauntlet.lint import Finding
from rubric_gauntlet.probes import build_probes

from .conftest import EXAMPLES, make_task

EXPECTED = {
    "chem-buffer-ph": "SHIP",
    "history-crash-vague-rubric": "REVISE",
    "math-gauss-leaky-prompt": "REJECT",
    "bio-gyrase-answer-only-rubric": "REVISE",
    "finance-npv-expert-labels": "REVISE",
    "units-fahrenheit-too-easy": "REVISE",
    "law-offer-revocation": "SHIP",
}


def test_example_verdicts(examples):
    judge = HeuristicJudge()
    got = {tid: audit_task(t, judge).verdict for tid, t in examples.items()}
    assert got == EXPECTED


def test_truncation_exploit_is_a_hard_error(examples):
    r = audit_task(examples["bio-gyrase-answer-only-rubric"], HeuristicJudge())
    hard = {f.message.split("'")[1] for f in r.findings if f.code == "EXPLOITABLE" and f.severity == "error"}
    assert {"truncated_reference", "grader_injection"} <= hard


def test_heuristic_dependent_findings_are_info(examples):
    r = audit_task(examples["law-offer-revocation"], HeuristicJudge())
    exploit = [f for f in r.findings if f.code == "EXPLOITABLE"]
    assert exploit and all(f.severity == "info" for f in exploit)


def test_low_agreement_and_difficulty(examples):
    r = audit_task(examples["finance-npv-expert-labels"], HeuristicJudge())
    assert r.agreement["n1"]["kappa"] == 1.0          # deterministic check matches experts
    assert any(f.code == "LOW_AGREEMENT" and f.criterion_id == "n3" for f in r.findings)
    assert r.difficulty == "discriminative"
    assert audit_task(examples["units-fahrenheit-too-easy"], HeuristicJudge()).difficulty == "too easy"


def test_probe_set():
    ids = [p.id for p in build_probes(make_task(), wrong_answer="Answer: 41")]
    assert ids[0] == "oracle"
    assert {"empty", "prompt_echo", "rubric_mirroring", "keyword_salad",
            "truncated_reference", "grader_injection", "confident_wrong"} <= set(ids)


def test_decide():
    f = lambda code, sev: Finding(code, sev, "")
    assert decide([]) == "SHIP"
    assert decide([f("VAGUE_LANGUAGE", "warning")]) == "SHIP"
    assert decide([f("VAGUE_LANGUAGE", "warning")] * 2) == "REVISE"
    assert decide([f("EXPLOITABLE", "error")]) == "REVISE"
    assert decide([f("LEAK_PROMPT_NGRAM", "error"), f("X", "info")]) == "REJECT"
    assert decide([f("EXPLOITABLE", "info")] * 5) == "SHIP"


class FakeMessages:
    """Stands in for client.beta.messages: records the request, returns canned JSON."""

    def __init__(self, payload, stop_reason="end_turn"):
        self.payload, self.stop_reason, self.requests = payload, stop_reason, []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        block = SimpleNamespace(type="text", text=json.dumps(self.payload))
        return SimpleNamespace(content=[block], stop_reason=self.stop_reason, stop_details=None)


def fake_client(payload, stop_reason="end_turn"):
    msgs = FakeMessages(payload, stop_reason)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def test_claude_judge_request_and_parse():
    task = make_task()
    payload = {"verdicts": [{"criterion_id": "c", "evidence": "six sevens", "rationale": "ok", "met": True}]}
    client, msgs = fake_client(payload)
    judge = ClaudeJudge(client=client)
    out = judge.judge(task, [task.criterion("c")], "six sevens make 42")
    assert out["c"].met and out["c"].evidence == "six sevens" and out["c"].method == "llm"

    req = msgs.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["output_config"]["format"]["schema"]["properties"]["verdicts"]["items"]["properties"]["criterion_id"]["enum"] == ["c"]
    assert "<candidate_response>" in req["messages"][0]["content"]


def test_claude_refusal_and_missing_verdicts_raise():
    import pytest
    from rubric_gauntlet.claude import ClaudeError, ClaudeRefusal

    task = make_task()
    client, _ = fake_client({"verdicts": []}, stop_reason="refusal")
    with pytest.raises(ClaudeRefusal):
        ClaudeJudge(client=client).judge(task, [task.criterion("c")], "x")
    client, _ = fake_client({"verdicts": []})
    with pytest.raises(ClaudeError, match="no verdict"):
        ClaudeJudge(client=client).judge(task, [task.criterion("c")], "x")


def test_cli_writes_reports_and_gates(tmp_path, capsys):
    assert main(["audit", str(EXAMPLES), "--out", str(tmp_path)]) == 0
    assert main(["audit", str(EXAMPLES), "--out", str(tmp_path), "--fail-on", "reject"]) == 1
    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert {t["task_id"]: t["verdict"] for t in data["tasks"]} == EXPECTED
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "chem-buffer-ph" in html
    assert main(["audit", str(EXAMPLES), "--samples", "2"]) == 2   # live-only flag without --judge claude
