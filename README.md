# rag-eval-lite

[![CI](https://github.com/Jenilprajapati01/rag-eval-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/Jenilprajapati01/rag-eval-lite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

A small, **dependency-free** Python library to evaluate Retrieval-Augmented Generation (RAG) answers. No API keys, no heavy models — deterministic lexical metrics you can run in CI on every change to your retriever, chunking, or prompt.

## Why

RAG demos look great until an answer quietly invents facts. rag-eval-lite gives you a fast groundedness smoke test:

| Metric | Question it answers |
|---|---|
| `faithfulness` | Is the answer supported by the retrieved contexts? |
| `context_relevance` | Did retrieval return chunks relevant to the question? |
| `answer_relevance` | Is the answer on-topic for the question? |
| `citation_coverage` | How many answer sentences touch the source context? |
| `overall` | Mean of the above (0-1) |

> Lexical metrics are a signal, not a judge. Use them to catch regressions and hallucinations early, alongside human review or LLM-judge evaluation for high-stakes use.

## Install

```bash
pip install git+https://github.com/Jenilprajapati01/rag-eval-lite.git
```

Or from a clone:

```bash
git clone https://github.com/Jenilprajapati01/rag-eval-lite.git
cd rag-eval-lite
pip install -e .
```

## Quickstart

```python
from rag_eval_lite import evaluate

result = evaluate(
    question="Where is the Eiffel Tower?",
    answer="The Eiffel Tower is located in Paris, France.",
    contexts=["The Eiffel Tower is located in Paris, France. It was completed in 1889."],
)
print(result)
# EvalResult(faithfulness=1.0, context_relevance=..., answer_relevance=..., citation_coverage=1.0, overall=...)
```

Per-sentence breakdown (which sentences are unsupported, and which tokens):

```python
from rag_eval_lite import sentence_breakdown
for row in sentence_breakdown(answer, contexts):
    print(row["supported"], row["faithfulness"], row["sentence"], row["unsupported_tokens"])
# CLI: rag-eval-lite examples/cases.json --breakdown
```

Batch evaluation:

```python
from rag_eval_lite import evaluate_batch
report = evaluate_batch(cases)  # [{"question":..., "answer":..., "contexts":[...]}]
print(report["means"], report["mins"])  # means hide failures — check the worst case too
```

## CLI (CI-friendly)

```bash
rag-eval-lite examples/cases.json --min-overall 0.3
rag-eval-lite examples/cases.jsonl --min-faithfulness 0.5  # JSONL eval sets work too
# prints a JSON report; exits 1 if mean overall < threshold
rag-eval-lite examples/cases.json --format markdown >> "$GITHUB_STEP_SUMMARY"
rag-eval-lite examples/cases.json --min-faithfulness 0.5
# exits 1 if ANY single answer is unfaithful, even when the mean looks fine
rag-eval-lite examples/cases.json --strict-numbers
# exits 1 if an answer invents a figure (price/date/%) found in no context
rag-eval-lite examples/cases.json --max-redundancy 0.3
# exits 1 if >30% of a case's retrieved chunks duplicate an earlier chunk
rag-eval-lite examples/cases.json --min-utilization 0.5
# exits 1 if any answer touches <50% of its retrieved chunks (retrieval noise)
rag-eval-lite examples/cases.json --strict-refusals
# exits 1 if an answer says "I don't know" despite relevant retrieved context
rag-eval-lite examples/cases.json --baseline baseline.json --max-drop 0.05
# exits 1 if any metric mean dropped >0.05 vs the saved baseline report
# Markdown table for PR comments / GitHub Actions summaries (also: --format html)
```

Use it as a quality gate in GitHub Actions for your RAG project — see [docs/ci.md](docs/ci.md).

## Examples

- [`examples/basic.py`](examples/basic.py) — grounded vs hallucinated answer
- [`examples/cases.json`](examples/cases.json) — sample cases for the CLI

## Development

```bash
pip install -e . pytest
pytest -q
```

## Roadmap

- [ ] Optional embedding-based metrics (sentence-transformers extra)
- [x] Per-sentence faithfulness breakdown
- [x] HTML/Markdown report export
- [x] Baseline regression gate (`compare_reports` / `--baseline`)
- [x] Worst-case reporting (`mins` / `worst_cases` / `--min-faithfulness` per-case gate)
- [x] JSONL/NDJSON eval-set loading with case validation (`load_cases`)
- [x] Unsupported-number detection (`unsupported_numbers` / `--strict-numbers` gate)
- [x] Duplicate-context detection (`duplicate_contexts` / `context_redundancy` / `--max-redundancy` gate)
- [x] Unused-context detection (`unused_contexts` / `context_utilization` / `--min-utilization` gate)
- [x] False-refusal detection (`is_refusal` / `is_false_refusal` / `--strict-refusals` gate)
- [ ] LangChain callback integration

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues are labelled — contributions welcome!

## Author

Jenil Prajapati — AI Engineer · [GitHub](https://github.com/Jenilprajapati01) · [LinkedIn](https://www.linkedin.com/in/jenil-prajapati-4560702a6/)

## License

[MIT](LICENSE)
