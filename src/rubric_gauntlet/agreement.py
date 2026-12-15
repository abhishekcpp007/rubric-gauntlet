"""Agreement between the automated grader and expert (human) labels."""

from __future__ import annotations


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters. 1 = perfect, 0 = chance level, < 0 = worse than chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1.0:  # both raters constant and identical, or constant and opposite
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def raw_agreement(a: list[bool], b: list[bool]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)
