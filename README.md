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

Batch evaluation:

```python
from rag_eval_lite import evaluate_batch
report = evaluate_batch(cases)  # [{"question":..., "answer":..., "contexts":[...]}]
print(report["means"])
```

## CLI (CI-friendly)

```bash
rag-eval-lite examples/cases.json --min-overall 0.3
# prints a JSON report; exits 1 if mean overall < threshold
```

To save a standalone HTML report that you can open in a browser:

```bash
rag-eval-lite examples/cases.json --format html > report.html
```

The report includes the mean and per-case scores. JSON remains the default,
and `--min-overall` uses the same exit status with either format.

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
- [ ] Per-sentence faithfulness breakdown
- [x] HTML report export
- [ ] Markdown report export
- [ ] LangChain callback integration

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues are labelled — contributions welcome!

## Author

Jenil Prajapati — AI Engineer · [GitHub](https://github.com/Jenilprajapati01) · [LinkedIn](https://www.linkedin.com/in/jenil-prajapati-4560702a6/)

## License

[MIT](LICENSE)
