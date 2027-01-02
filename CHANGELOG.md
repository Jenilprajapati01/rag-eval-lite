# Changelog

## v0.11.0
- False-refusal detection: `is_refusal(answer)` flags abstentions ("I don't know", "not enough information", empty answers) and `is_false_refusal(question, answer, contexts)` flags the costly kind — refusing despite relevant retrieved context. Included in `EvalResult` / batch rows (kept out of numeric means)
- CLI `--strict-refusals` gate exits 1 on any false refusal; Markdown reports get a "False refusals" section

## v0.10.0
- Unused-context detection: `unused_contexts(answer, contexts)` lists retrieved chunks the answer never touches and `context_utilization(answer, contexts)` gives the share actually used — retrieval noise you paid context tokens for, signalling top-k too high or ranking off. Included in `EvalResult` / batch rows and means
- CLI `--min-utilization 0.5` gate exits 1 when any case uses less than that share of its chunks; Markdown reports get an "Unused contexts" section

## v0.9.0
- Duplicate-context detection: `duplicate_contexts(contexts)` lists near-duplicate retrieved chunk pairs (cosine >= 0.8, 1-based indices) and `context_redundancy(contexts)` gives the share of chunks that echo an earlier one — tokens spent buying no new evidence. Included in `EvalResult` / batch rows and means
- CLI `--max-redundancy 0.3` gate exits 1 when any case exceeds it; Markdown reports get a "Duplicate contexts" section

## v0.8.0
- Unsupported-number detection: `unsupported_numbers(answer, contexts)` lists figures (prices, dates, percentages) in the answer that appear in no retrieved context — the hallucination users notice first, which token overlap barely penalises. Included in `EvalResult` / batch rows
- CLI `--strict-numbers` gate exits 1 on any invented figure; Markdown reports get an "Unsupported numbers" section. Formatting is normalised (1,299 == 1299.0, 50% == 50)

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
