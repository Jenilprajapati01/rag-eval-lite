"""rag-eval-lite: lightweight, dependency-free evaluation for RAG answers.

Metrics are lexical (token-overlap based) by design: fast, deterministic,
offline, and easy to run in CI. They are a smoke-test signal for
groundedness, not a replacement for human or LLM-judge evaluation.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

_STOP = set("a an the and or of to in is are was were be been for on with as at by it this that from".split())
_TOKEN = re.compile(r"[a-z0-9]+")

def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]

def _overlap(a: str, b: str) -> float:
    """Fraction of content tokens in `a` that appear in `b`."""
    ta = tokens(a)
    if not ta:
        return 0.0
    tb = set(tokens(b))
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

def citation_coverage(answer: str, contexts: list[str]) -> float:
    """Share of answer sentences with at least one supporting context token."""
    sentences = [s for s in re.split(r"[.!?]+", answer) if s.strip()]
    if not sentences:
        return 0.0
    ctx = set(tokens(" ".join(contexts)))
    covered = sum(1 for s in sentences if set(tokens(s)) & ctx)
    return round(covered / len(sentences), 4)

def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping terminal punctuation."""
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]*", text) if s.strip()]

def sentence_breakdown(answer: str, contexts: list[str], threshold: float = 0.5) -> list[dict]:
    """Per-sentence faithfulness breakdown (issue #2).

    For each answer sentence: faithfulness score, supported/unsupported
    content tokens, and whether it meets `threshold`.
    """
    ctx = set(tokens(" ".join(contexts)))
    rows = []
    for sentence in split_sentences(answer):
        toks = tokens(sentence)
        supported = [t for t in toks if t in ctx]
        unsupported = [t for t in toks if t not in ctx]
        score = round(len(supported) / len(toks), 4) if toks else 0.0
        rows.append({
            "sentence": sentence,
            "faithfulness": score,
            "supported": score >= threshold,
            "supported_tokens": supported,
            "unsupported_tokens": unsupported,
        })
    return rows

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")

def _norm_number(raw: str) -> str:
    """Canonical form so 1,299 / 1299.0 / 50% compare equal to 1299 / 50."""
    value = float(raw.replace(",", "").rstrip("%"))
    return str(int(value)) if value == int(value) else str(value)

def unsupported_numbers(answer: str, contexts: list[str]) -> list[str]:
    """Numbers in the answer that appear in NO retrieved context.

    A wrong price, date or percentage is the hallucination users notice
    first, yet it barely moves a token-overlap score. This lists those
    numbers (original formatting, answer order) so CI can fail on them.
    """
    supported = {_norm_number(n) for c in contexts for n in _NUMBER.findall(c)}
    seen, out = set(), []
    for raw in _NUMBER.findall(answer):
        key = _norm_number(raw)
        if key not in supported and key not in seen:
            seen.add(key); out.append(raw)
    return out

def duplicate_contexts(contexts: list[str], threshold: float = 0.8) -> list[dict]:
    """Near-duplicate retrieved chunks: pairs at/above `threshold` cosine.

    Retrievers happily return the same chunk twice (overlap, re-indexing,
    near-identical pages). Duplicates waste context tokens and crowd out
    the chunk that actually answers the question. Returns
    [{"contexts": [i, j], "similarity": s}] with 1-based indices.
    """
    pairs = []
    for i in range(len(contexts)):
        for j in range(i + 1, len(contexts)):
            same = contexts[i].strip().lower() == contexts[j].strip().lower() and bool(contexts[i].strip())
            sim = 1.0 if same else round(_cosine(contexts[i], contexts[j]), 4)
            if sim >= threshold:
                pairs.append({"contexts": [i + 1, j + 1], "similarity": sim})
    return pairs

def context_redundancy(contexts: list[str], threshold: float = 0.8) -> float:
    """Share of contexts that duplicate an earlier one (0-1).

    5 chunks where 2 echo an earlier chunk = 0.4: 40% of the retrieved
    context bought no new evidence.
    """
    if len(contexts) < 2:
        return 0.0
    dupes = {pair["contexts"][1] for pair in duplicate_contexts(contexts, threshold)}
    return round(len(dupes) / len(contexts), 4)

def unused_contexts(answer: str, contexts: list[str]) -> list[int]:
    """1-based indices of retrieved chunks the answer never touches.

    A chunk counts as used when it shares at least 2 content tokens with
    the answer (1 for very short chunks). Unused chunks are retrieval
    noise you paid context tokens for: they dilute attention and signal
    top-k is too high or ranking is off.
    """
    ans = set(tokens(answer))
    out = []
    for i, ctx in enumerate(contexts, 1):
        toks = set(tokens(ctx))
        needed = 1 if len(toks) <= 2 else 2
        if len(toks & ans) < needed:
            out.append(i)
    return out

def context_utilization(answer: str, contexts: list[str]) -> float:
    """Share of retrieved chunks the answer actually uses (0-1).

    5 chunks retrieved, answer touches 2 = 0.4: 60% of the context
    window bought nothing. 0.0 when nothing was retrieved.
    """
    if not contexts:
        return 0.0
    return round(1 - len(unused_contexts(answer, contexts)) / len(contexts), 4)

_REFUSAL = re.compile(r"\b(i don'?t know|i do not know|i'?m not sure|not enough information|no information (?:is )?available|insufficient (?:information|context)|cannot (?:answer|determine|find)|can'?t (?:answer|determine|find)|unable to (?:answer|determine|find)|does not (?:contain|mention|provide)|not (?:mentioned|specified|provided) in the (?:context|documents?|sources?))\b", re.I)

def is_refusal(answer: str) -> bool:
    """True when the answer abstains instead of answering.

    Refusals are honest when retrieval failed -- and a silent quality
    bug when it did not. Pair with `is_false_refusal` to tell them apart.
    An empty answer counts as a refusal.
    """
    return not answer.strip() or bool(_REFUSAL.search(answer))

def is_false_refusal(question: str, answer: str, contexts: list[str], threshold: float = 0.15) -> bool:
    """Refusal despite relevant retrieved context: the evidence was there,
    the model still said "I don't know". Threshold is context relevance."""
    return is_refusal(answer) and context_relevance(question, contexts) >= threshold

@dataclass
class EvalResult:
    faithfulness: float
    context_relevance: float
    answer_relevance: float
    citation_coverage: float
    overall: float
    sentences: list = field(default_factory=list)
    unsupported_numbers: list = field(default_factory=list)
    context_redundancy: float = 0.0
    duplicate_contexts: list = field(default_factory=list)
    context_utilization: float = 0.0
    unused_contexts: list = field(default_factory=list)
    is_refusal: bool = False
    is_false_refusal: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

def evaluate(question: str, answer: str, contexts: list[str]) -> EvalResult:
    """Evaluate one RAG answer. All scores are in [0, 1]; higher is better."""
    f = faithfulness(answer, contexts)
    cr = context_relevance(question, contexts)
    ar = answer_relevance(question, answer)
    cc = citation_coverage(answer, contexts)
    overall = round((f + cr + ar + cc) / 4, 4)
    return EvalResult(f, cr, ar, cc, overall, sentence_breakdown(answer, contexts),
                      unsupported_numbers(answer, contexts),
                      context_redundancy(contexts), duplicate_contexts(contexts),
                      context_utilization(answer, contexts), unused_contexts(answer, contexts),
                      is_refusal(answer), is_false_refusal(question, answer, contexts))

def evaluate_batch(cases: list[dict]) -> dict:
    """Evaluate many cases: each {question, answer, contexts}. Returns means + rows."""
    rows = [evaluate(c["question"], c["answer"], c.get("contexts", [])).to_dict() for c in cases]
    if not rows:
        return {"count": 0, "means": {}, "mins": {}, "rows": []}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)]
    means = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    # Means hide failures: one hallucinated answer can vanish inside a
    # healthy average, so also report the worst score per metric.
    mins = {k: min(r[k] for r in rows) for k in keys}
    return {"count": len(rows), "means": means, "mins": mins, "rows": rows}

def worst_cases(report: dict, n: int = 3, metric: str = "overall") -> list[dict]:
    """The `n` lowest-scoring cases in a batch report, worst first.

    Returns [{"case": 1-based index, metric: score}, ...] so reviewers
    start with the answers most likely to be hallucinated, not the mean.
    """
    rows = report.get("rows", [])
    ranked = sorted(range(len(rows)), key=lambda i: rows[i].get(metric, 0))
    return [{"case": i + 1, metric: rows[i].get(metric, 0)} for i in ranked[:max(n, 0)]]

__all__ = ["evaluate", "evaluate_batch", "faithfulness", "context_relevance",
           "answer_relevance", "citation_coverage", "EvalResult", "tokens", "sentence_breakdown", "split_sentences", "compare_reports", "worst_cases", "unsupported_numbers",
           "duplicate_contexts", "context_redundancy", "unused_contexts", "context_utilization", "is_refusal", "is_false_refusal"]
__version__ = "0.11.0"


def compare_reports(baseline: dict, current: dict, max_drop: float = 0.05) -> dict:
    """Compare two evaluate_batch() reports; flag metrics that regressed.

    A metric regresses when its mean drops by more than `max_drop`.
    Returns per-metric deltas plus `regressed` (bool) and `regressions` (names),
    so CI can fail on a silent quality drop instead of only a fixed floor.
    """
    base, cur = baseline.get("means", {}), current.get("means", {})
    deltas = {k: round(cur[k] - base[k], 4) for k in base if k in cur}
    regressions = [k for k, d in deltas.items() if d < -max_drop]
    return {"deltas": deltas, "regressions": regressions,
            "regressed": bool(regressions), "max_drop": max_drop}
