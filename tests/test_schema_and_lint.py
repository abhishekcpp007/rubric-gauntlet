import pytest
from pydantic import ValidationError

from rubric_gauntlet.lint import lint_task
from rubric_gauntlet.schema import Check

from .conftest import make_task


def codes(task):
    return {(f.code, f.criterion_id) for f in lint_task(task)}


def test_check_types():
    assert Check(type="regex", pattern=r"\b42\b").evaluate("it is 42.")
    assert not Check(type="regex", pattern=r"\b42\b").evaluate("it is 420")
    assert Check(type="contains_all", values=["a", "B"]).evaluate("A and b")
    assert not Check(type="contains_all", values=["a", "B"], case_sensitive=True).evaluate("A and b")
    assert Check(type="contains_any", values=["x", "y"]).evaluate("only y")


def test_check_validation():
    with pytest.raises(ValidationError):
        Check(type="regex")
    with pytest.raises(ValidationError):
        Check(type="regex", pattern="(unclosed")
    with pytest.raises(ValidationError):
        Check(type="contains_any")


def test_task_validation_rejects_bad_ids():
    with pytest.raises(ValidationError, match="duplicate"):
        make_task(rubric=[{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
    with pytest.raises(ValidationError, match="unknown response"):
        make_task(human_labels={"nope": {"a": True}})


def test_clean_task_has_no_findings():
    assert lint_task(make_task()) == []


def test_vague_subjective_compound():
    task = make_task(rubric=[
        {"id": "v", "text": "Gives a clear and thorough explanation"},
        {"id": "s", "text": "Offers an insightful take"},
        {"id": "c", "text": "Names the law; derives the formula"},
        {"id": "ok", "text": "Mentions X as well as Y"},
    ])
    found = codes(task)
    assert ("VAGUE_LANGUAGE", "v") in found
    assert ("SUBJECTIVE", "s") in found
    assert ("COMPOUND", "c") in found
    assert ("COMPOUND", "ok") in found          # "as well as" bundles two checks
    assert ("VAGUE_LANGUAGE", "ok") not in found  # ...but is not the vague word "well"


def test_checked_criteria_are_not_flagged_as_vague():
    task = make_task(rubric=[
        {"id": "a", "text": "Gives a clear answer of 42", "check": {"type": "regex", "pattern": "42"}},
        {"id": "b", "text": "x"}, {"id": "c", "text": "y"},
    ])
    assert ("VAGUE_LANGUAGE", "a") not in codes(task)


def test_structure_rules():
    task = make_task(rubric=[{"id": "a", "kind": "bonus", "weight": 0, "text": "Gives 42"}])
    found = {c for c, _ in codes(task)}
    assert {"RUBRIC_TOO_SMALL", "NO_REQUIRED", "BAD_WEIGHT"} <= found


def test_near_duplicate():
    task = make_task(rubric=[
        {"id": "a", "text": "Explains that HCl reacts with acetate to form acetic acid"},
        {"id": "b", "text": "Explains HCl reacting with acetate forming acetic acid"},
        {"id": "c", "text": "Gives the pH"},
    ])
    assert ("NEAR_DUPLICATE", "a") in codes(task)


def test_leak_detection():
    task = make_task(prompt="Show that 6 x 7 = 42. End with 'Answer: 42'.")
    assert ("CHECK_MATCHES_PROMPT", "a") in codes(task)

    ref = "The mitochondria is the powerhouse of the cell because it makes ATP through respiration."
    task = make_task(prompt=f"Explain why: {ref}", reference_answer=ref)
    assert ("LEAK_PROMPT_NGRAM", None) in codes(task)


def test_example_lint_expectations(examples):
    assert lint_task(examples["chem-buffer-ph"]) == []
    assert lint_task(examples["law-offer-revocation"]) == []
    assert any(f.code == "CHECK_MATCHES_PROMPT" for f in lint_task(examples["math-gauss-leaky-prompt"]))
    hist = {f.code for f in lint_task(examples["history-crash-vague-rubric"])}
    assert {"VAGUE_LANGUAGE", "SUBJECTIVE", "COMPOUND"} <= hist
