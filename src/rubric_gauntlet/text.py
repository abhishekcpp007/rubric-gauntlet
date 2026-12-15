"""Small, dependency-free text helpers used by the linter, probes and heuristic judge."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    either few for from further had has have having he her here hers him his how i if in
    into is it its itself just me more most my no nor not now of off on once only or other
    our ours out over own same she should so some such than that the their theirs them then
    there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your response answer states state
    mentions mention correctly correct uses use using given gives
    """.split()
)

_SUFFIXES = ("ations", "ation", "ings", "ing", "edly", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def words(text: str) -> list[str]:
    """Lower-cased word and number tokens; keeps decimals like 4.74 whole."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def content_words(text: str) -> list[str]:
    """Stemmed tokens with stopwords and very short words removed."""
    return [stem(w) for w in words(text) if len(w) > 2 and w not in STOPWORDS]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def ngrams(seq: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}
