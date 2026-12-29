# Changelog

## v0.7.0
- JSONL/NDJSON eval sets: CLI now loads `.jsonl` / `.ndjson` files (one case per line, the format real eval datasets use) as well as JSON lists, via `load_cases()`
- Case validation with clear errors: a malformed case exits 2 naming the line/case and field, instead of a traceback inside the metrics

## v0.6.0
- Worst-case reporting: `evaluate_batch()` now returns per-metric `mins` alongside `means` — one hallucinated answer no longer hides inside a healthy average
- `worst_cases(report, n=3)` lists the lowest-scoring cases, worst first
- CLI `--min-faithfulness 0.5` per-case gate: exits 1 if ANY case falls below it; Markdown reports show worst scores + worst cases

## v0.5.0
- Regression gate: `compare_reports(baseline, current, max_drop=0.05)` flags any metric whose mean drops past tolerance
- CLI `--baseline report.json --max-drop 0.05` exits 1 on regression (combine with `--format markdown` for PR comments)

## v0.4.0
- Markdown CLI reports via `--format markdown` — paste into a PR comment or append to `$GITHUB_STEP_SUMMARY`; flags the lowest-overall case for review
- Fix stale `__version__` (was 0.2.0)

## v0.3.0
- Standalone HTML CLI reports via `--format html` (PR #5 by @dokoo73, closes #3)

## v0.2.0
- Per-sentence faithfulness breakdown: `sentence_breakdown()` / `split_sentences()`, included in `EvalResult.sentences`, CLI `--breakdown` flag (closes #2)
- Batch means now computed over numeric metrics only

## v0.1.0
- Initial release: faithfulness, context relevance, answer relevance, citation coverage
- Batch evaluation and CI-friendly CLI with `--min-overall` gate
- Tests, examples, and GitHub Actions CI
