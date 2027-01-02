"""CLI: python -m rag_eval_lite cases.json [--min-overall 0.3] [--format json|html|markdown]"""
from __future__ import annotations
import argparse, json, sys
from html import escape
from . import compare_reports, evaluate_batch, worst_cases

def render_html(report: dict) -> str:
    """Render the batch report as a standalone HTML document (contributed in PR #5 by @dokoo73)."""
    means = report["means"]
    metrics = [m for m in means]
    parts = ['<!doctype html>','<html lang="en"><head><meta charset="utf-8">','<meta name="viewport" content="width=device-width, initial-scale=1">','<title>RAG evaluation report</title>','<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#17212b}table{border-collapse:collapse;width:100%;margin-bottom:2rem}th,td{padding:.5rem;border:1px solid #bbb;text-align:left}thead{background:#e8eef4}.table-wrap{overflow-x:auto}</style></head><body>','<h1>RAG evaluation report</h1>',f'<p>Cases evaluated: {report["count"]}</p>']
    if not metrics:
        parts.append('<p>No cases to display.</p>')
    else:
        headings=''.join(f'<th scope="col">{escape(m)}</th>' for m in metrics)
        mean_cells=''.join(f'<td>{means[m]:.4f}</td>' for m in metrics)
        parts.extend(['<h2>Mean scores</h2><div class="table-wrap"><table>',f'<thead><tr>{headings}</tr></thead><tbody><tr>{mean_cells}</tr></tbody></table></div>','<h2>Per-case scores</h2><div class="table-wrap"><table>',f'<thead><tr><th scope="col">Case</th>{headings}</tr></thead><tbody>'])
        for n,row in enumerate(report["rows"],1):
            cells=''.join(f'<td>{row[m]:.4f}</td>' for m in metrics)
            parts.append(f'<tr class="case"><th scope="row">{n}</th>{cells}</tr>')
        parts.append('</tbody></table></div>')
    parts.append('</body></html>')
    return '\n'.join(parts)

def render_markdown(report: dict) -> str:
    """Render the batch report as Markdown, ready to paste into a PR comment
    or append to $GITHUB_STEP_SUMMARY in CI."""
    means = report["means"]
    lines = ["## RAG evaluation report", "", f"Cases evaluated: {report['count']}", ""]
    if not means:
        lines.append("No cases to display.")
        return "\n".join(lines)
    metrics = list(means)
    lines += ["### Mean scores", "",
              "| " + " | ".join(metrics) + " |",
              "| " + " | ".join("---:" for _ in metrics) + " |",
              "| " + " | ".join(f"{means[m]:.4f}" for m in metrics) + " |",
              "", "### Per-case scores", "",
              "| Case | " + " | ".join(metrics) + " |",
              "| ---: | " + " | ".join("---:" for _ in metrics) + " |"]
    for n, row in enumerate(report["rows"], 1):
        lines.append(f"| {n} | " + " | ".join(f"{row[m]:.4f}" for m in metrics) + " |")
    comp = report.get("comparison")
    if comp:
        lines += ["", "### vs baseline", "",
                  "| Metric | Delta |", "| --- | ---: |"] + \
                 [f"| {k} | {v:+.4f} |" for k, v in comp["deltas"].items()]
        lines += ["", (f"> ⚠️ Regressed beyond {comp['max_drop']}: " + ", ".join(comp["regressions"]))
                  if comp["regressed"] else "> ✅ No regression vs baseline."]
    dupes = [(i + 1, r["duplicate_contexts"]) for i, r in enumerate(report["rows"])
             if r.get("duplicate_contexts")]
    if dupes:
        lines += ["", "### Duplicate contexts (retrieved chunks echoing each other)", ""] + \
                 [f"- case {i}: " + ", ".join(
                     f"contexts {d['contexts'][0]} & {d['contexts'][1]} ({d['similarity']:.2f} similar)"
                     for d in pairs) for i, pairs in dupes]
    unused = [(i + 1, r["unused_contexts"]) for i, r in enumerate(report["rows"])
              if r.get("unused_contexts")]
    if unused:
        lines += ["", "### Unused contexts (retrieved, never touched by the answer)", ""] + \
                 [f"- case {i}: contexts " + ", ".join(str(n) for n in nums) for i, nums in unused]
    false_refusals = [i + 1 for i, r in enumerate(report["rows"]) if r.get("is_false_refusal")]
    if false_refusals:
        lines += ["", "### False refusals (said 'I don't know' despite relevant context)", ""] + \
                 [f"- case {i}" for i in false_refusals]
    flagged = [(i + 1, r["unsupported_numbers"]) for i, r in enumerate(report["rows"])
               if r.get("unsupported_numbers")]
    if flagged:
        lines += ["", "### ⚠️ Unsupported numbers (in the answer, in no context)", ""] + \
                 [f"- case {i}: " + ", ".join(nums) for i, nums in flagged]
    if report.get("mins"):
        lines += ["", "### Worst score per metric (means hide failures)", "",
                  "| " + " | ".join(metrics) + " |",
                  "| " + " | ".join("---:" for _ in metrics) + " |",
                  "| " + " | ".join(f"{report['mins'][m]:.4f}" for m in metrics) + " |"]
        worst = worst_cases(report, n=3)
        if worst:
            lines += ["", "Worst cases by overall: " +
                      ", ".join(f"case {w['case']} ({w['overall']:.4f})" for w in worst) + "."]
    # Flag the weakest case so reviewers know where to look first.
    if report["rows"] and "overall" in means:
        worst = min(range(len(report["rows"])), key=lambda i: report["rows"][i]["overall"])
        lines += ["", f"> Lowest overall: case {worst + 1} ({report['rows'][worst]['overall']:.4f}) — start review there."]
    return "\n".join(lines)


def load_cases(path: str) -> list:
    """Load eval cases from a JSON list file or a JSONL/NDJSON file.

    Real eval sets are usually one JSON object per line, so ``.jsonl`` /
    ``.ndjson`` files (and JSONL content in a ``.json`` file) just work.
    Each case must be {"question": str, "answer": str, "contexts": [str]}.
    Raises ValueError naming the offending line/case instead of a traceback
    deep inside the metrics.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    stripped = text.strip()
    if path.endswith((".jsonl", ".ndjson")) or (stripped and not stripped.startswith("[")):
        cases = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
    else:
        cases = json.loads(text) if stripped else []
        if not isinstance(cases, list):
            raise ValueError(f"{path}: expected a JSON list of cases or JSONL, got {type(cases).__name__}")
    for i, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            raise ValueError(f"case {i}: expected an object, got {type(case).__name__}")
        for field in ("question", "answer"):
            if not isinstance(case.get(field), str):
                raise ValueError(f"case {i}: {field!r} must be a string")
        contexts = case.get("contexts", [])
        if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            raise ValueError(f"case {i}: 'contexts' must be a list of strings")
    return cases


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag-eval-lite", description="Evaluate RAG answers from a JSON file.")
    p.add_argument("file", help="JSON list or JSONL file of {question, answer, contexts}")
    p.add_argument("--breakdown", action="store_true", help="Include per-sentence faithfulness breakdown")
    p.add_argument("--format", choices=("json","html","markdown"), default="json", help="Output format (default: json)")
    p.add_argument("--baseline", help="Saved JSON report to compare against; exit 1 on regression")
    p.add_argument("--max-drop", type=float, default=0.05, help="Allowed mean drop vs baseline (default: 0.05)")
    p.add_argument("--min-overall", type=float, default=0.0, help="Exit 1 if mean overall is below this")
    p.add_argument("--min-faithfulness", type=float, default=0.0,
                   help="Exit 1 if ANY case's faithfulness is below this (per-case gate, not the mean)")
    p.add_argument("--max-redundancy", type=float, default=1.0,
                   help="Exit 1 if any case's duplicate-context share exceeds this (0-1)")
    p.add_argument("--min-utilization", type=float, default=0.0,
                   help="Exit 1 if any case uses less than this share of its retrieved chunks (0-1)")
    p.add_argument("--strict-refusals", action="store_true",
                   help="Exit 1 if any answer refuses despite relevant retrieved context")
    p.add_argument("--strict-numbers", action="store_true",
                   help="Exit 1 if any answer contains a number found in no context (invented price/date/%%)")
    args = p.parse_args(argv)
    try:
        cases = load_cases(args.file)
    except (OSError, ValueError) as exc:
        print(f"rag-eval-lite: {exc}", file=sys.stderr)
        return 2
    report = evaluate_batch(cases)
    if not args.breakdown:
        for row in report["rows"]:
            row.pop("sentences", None)
    if args.baseline:
        with open(args.baseline, encoding="utf-8") as fh:
            report["comparison"] = compare_reports(json.load(fh), report, args.max_drop)
    print(render_html(report) if args.format == "html" else render_markdown(report) if args.format == "markdown" else json.dumps(report, indent=2))
    regressed = report.get("comparison", {}).get("regressed", False)
    unfaithful = report.get("mins", {}).get("faithfulness", 0) < args.min_faithfulness
    invented = args.strict_numbers and any(r.get("unsupported_numbers") for r in report["rows"])
    redundant = any(r.get("context_redundancy", 0) > args.max_redundancy for r in report["rows"])
    wasteful = any(r.get("context_utilization", 0) < args.min_utilization for r in report["rows"])
    refused = args.strict_refusals and any(r.get("is_false_refusal") for r in report["rows"])
    return 1 if regressed or unfaithful or invented or redundant or wasteful or refused or report["means"].get("overall", 0) < args.min_overall else 0

if __name__ == "__main__":
    sys.exit(main())
