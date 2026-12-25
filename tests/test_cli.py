import json
from pathlib import Path

from rag_eval_lite.cli import main

CASES = Path(__file__).parent.parent / "examples" / "cases.json"


def test_default_cli_still_outputs_json(capsys):
    assert main([str(CASES)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 2
    assert len(report["rows"]) == 2


def test_html_report_contains_summary_and_scores(capsys):
    assert main([str(CASES), "--format", "html"]) == 0
    html = capsys.readouterr().out
    assert html.startswith("<!doctype html>")
    assert "Cases evaluated: 2" in html
    assert "Mean scores" in html
    assert "faithfulness" in html
    assert "overall" in html
    assert html.count('<tr class="case">') == 2
    assert "</html>" in html


def test_html_report_preserves_threshold_exit_status(capsys):
    assert main([str(CASES), "--format", "html", "--min-overall", "1.1"]) == 1
    assert "</html>" in capsys.readouterr().out


def test_empty_html_report(tmp_path, capsys):
    cases = tmp_path / "empty.json"
    cases.write_text("[]", encoding="utf-8")
    assert main([str(cases), "--format", "html"]) == 0
    html = capsys.readouterr().out
    assert "Cases evaluated: 0" in html
    assert "No cases to display." in html
    assert '<tr class="case">' not in html
