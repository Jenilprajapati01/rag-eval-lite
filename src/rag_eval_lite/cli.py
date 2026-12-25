"""CLI: python -m rag_eval_lite cases.json [--min-overall 0.3]"""
from __future__ import annotations
import argparse, json, sys
from . import evaluate_batch

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag-eval-lite", description="Evaluate RAG answers from a JSON file.")
    p.add_argument("file", help="JSON list of {question, answer, contexts}")
    p.add_argument("--min-overall", type=float, default=0.0, help="Exit 1 if mean overall is below this")
    p.add_argument("--sentence-breakdown", action="store_true",
                   help="Include each sentence and its faithfulness score in the report")
    args = p.parse_args(argv)
    with open(args.file, encoding="utf-8") as fh:
        cases = json.load(fh)
    report = evaluate_batch(cases, sentence_breakdown=args.sentence_breakdown)
    print(json.dumps(report, indent=2))
    return 1 if report["means"].get("overall", 0) < args.min_overall else 0

if __name__ == "__main__":
    sys.exit(main())
