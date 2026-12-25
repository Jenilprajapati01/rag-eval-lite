"""rag-eval-lite: lightweight, dependency-free evaluation for RAG answers.

Metrics are lexical (token-overlap based) by design: fast, deterministic,
offline, and easy to run in CI. They are a smoke-test signal for
groundedness, not a replacement for human or LLM-judge evaluation.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

_STOP = set("a an the and or of to in is are was were be been for on with as at by it this that from".split())
_TOKEN = re.compile(r"[a-z0-9]+")

def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]

def _overlap(a: str, b: str) -> float:
    """Fraction of content tokens in `a` that appear in `b`."""
    return _token_overlap(a, set(tokens(b)))

def _token_overlap(a: str, tb: set[str]) -> float:
    ta = tokens(a)
    if not ta:
        return 0.0
    return sum(1 for t in ta if t in tb) / len(ta)

def _cosine(a: str, b: str) -> float:
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[t] * cb.get(t, 0) for t in ca)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0

def faithfulness(answer: str, contexts: list[str]) -> float:
    """How much of the answer is supported by the retrieved contexts (0-1)."""
    return round(_overlap(answer, " ".join(contexts)), 4)

def context_relevance(question: str, contexts: list[str]) -> float:
    """How relevant the retrieved contexts are to the question (0-1)."""
    if not contexts:
        return 0.0
    return round(max(_cosine(question, c) for c in contexts), 4)

def answer_relevance(question: str, answer: str) -> float:
    """How on-topic the answer is for the question (0-1)."""
    return round(_cosine(question, answer), 4)

def _sentences(answer: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", answer) if s.strip()]

def citation_coverage(answer: str, contexts: list[str]) -> float:
    """Share of answer sentences with at least one supporting context token."""
    sentences = _sentences(answer)
    if not sentences:
        return 0.0
    ctx = set(tokens(" ".join(contexts)))
    covered = sum(1 for s in sentences if set(tokens(s)) & ctx)
    return round(covered / len(sentences), 4)

@dataclass
class EvalResult:
    faithfulness: float
    context_relevance: float
    answer_relevance: float
    citation_coverage: float
    overall: float

    def to_dict(self) -> dict:
        return asdict(self)

def evaluate(question: str, answer: str, contexts: list[str]) -> EvalResult:
    """Evaluate one RAG answer. All scores are in [0, 1]; higher is better."""
    f = faithfulness(answer, contexts)
    cr = context_relevance(question, contexts)
    ar = answer_relevance(question, answer)
    cc = citation_coverage(answer, contexts)
    overall = round((f + cr + ar + cc) / 4, 4)
    return EvalResult(f, cr, ar, cc, overall)

def evaluate_batch(cases: list[dict], *, sentence_breakdown: bool = False) -> dict:
    """Evaluate many cases: each {question, answer, contexts}. Returns means + rows."""
    rows = [evaluate(c["question"], c["answer"], c.get("contexts", [])).to_dict() for c in cases]
    if not rows:
        return {"count": 0, "means": {}, "rows": []}
    means = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]}
    if sentence_breakdown:
        for row, case in zip(rows, cases):
            context = set(tokens(" ".join(case.get("contexts", []))))
            row["sentence_faithfulness"] = [
                {"sentence": sentence, "faithfulness": round(_token_overlap(sentence, context), 4)}
                for sentence in _sentences(case["answer"])
            ]
    return {"count": len(rows), "means": means, "rows": rows}

__all__ = ["evaluate", "evaluate_batch", "faithfulness", "context_relevance",
           "answer_relevance", "citation_coverage", "EvalResult", "tokens"]
__version__ = "0.1.0"
