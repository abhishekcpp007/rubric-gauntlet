from pathlib import Path

import pytest

from rubric_gauntlet.schema import Task, load_tasks

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "tasks"


@pytest.fixture(scope="session")
def examples() -> dict[str, Task]:
    return {t.id: t for t in load_tasks(EXAMPLES)}


def make_task(**overrides) -> Task:
    base = {
        "id": "t",
        "prompt": "What is 6 x 7? End with 'Answer: N'.",
        "reference_answer": "6 x 7 = 42 because six sevens make forty-two.\nAnswer: 42",
        "rubric": [
            {"id": "a", "text": "Gives 42", "check": {"type": "regex", "pattern": "Answer:\\s*42\\b"}},
            {"id": "b", "text": "Writes the product as 6 x 7 = 42", "check": {"type": "contains_all", "values": ["= 42"]}},
            {"id": "c", "kind": "bonus", "text": "Explains multiplication as repeated addition of sevens"},
        ],
    }
    base.update(overrides)
    return Task.model_validate(base)
