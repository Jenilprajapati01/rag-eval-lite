"""CLI: python -m rag_eval_lite cases.json [--min-overall 0.3] [--format json|html|markdown]"""
from __future__ import annotations
import argparse, json, sys
from html import escape
from . import evaluate_batch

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
    # Flag the weakest case so reviewers know where to look first.
    if report["rows"] and "overall" in means:
        worst = min(range(len(report["rows"])), key=lambda i: report["rows"][i]["overall"])
        lines += ["", f"> Lowest overall: case {worst + 1} ({report['rows'][worst]['overall']:.4f}) — start review there."]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag-eval-lite", description="Evaluate RAG answers from a JSON file.")
    p.add_argument("file", help="JSON list of {question, answer, contexts}")
    p.add_argument("--breakdown", action="store_true", help="Include per-sentence faithfulness breakdown")
    p.add_argument("--format", choices=("json","html","markdown"), default="json", help="Output format (default: json)")
    p.add_argument("--min-overall", type=float, default=0.0, help="Exit 1 if mean overall is below this")
    args = p.parse_args(argv)
    with open(args.file, encoding="utf-8") as fh:
        cases = json.load(fh)
    report = evaluate_batch(cases)
    if not args.breakdown:
        for row in report["rows"]:
            row.pop("sentences", None)
    print(render_html(report) if args.format == "html" else render_markdown(report) if args.format == "markdown" else json.dumps(report, indent=2))
    return 1 if report["means"].get("overall", 0) < args.min_overall else 0

if __name__ == "__main__":
    sys.exit(main())
