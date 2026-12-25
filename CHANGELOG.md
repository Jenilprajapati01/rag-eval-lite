# Changelog

## v0.3.0
- Standalone HTML CLI reports via `--format html` (PR #5 by @dokoo73, closes #3)

## v0.2.0
- Per-sentence faithfulness breakdown: `sentence_breakdown()` / `split_sentences()`, included in `EvalResult.sentences`, CLI `--breakdown` flag (closes #2)
- Batch means now computed over numeric metrics only

## v0.1.0
- Initial release: faithfulness, context relevance, answer relevance, citation coverage
- Batch evaluation and CI-friendly CLI with `--min-overall` gate
- Tests, examples, and GitHub Actions CI
