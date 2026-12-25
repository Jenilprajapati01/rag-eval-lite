# Using rag-eval-lite in CI

Add a quality gate to your RAG project's workflow:

```yaml
- run: pip install git+https://github.com/Jenilprajapati01/rag-eval-lite.git
- run: rag-eval-lite eval/cases.json --min-overall 0.4
```

Keep `eval/cases.json` as a small golden set of questions with expected
grounded answers and the contexts your retriever should return. If a
chunking, embedding, or prompt change drops groundedness, CI fails.
