import json
from pathlib import Path
from rag_eval_lite.cli import main
CASES = Path(__file__).parent.parent / "examples" / "cases.json"
def test_default_cli_still_outputs_json(capsys):
    assert main([str(CASES)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 2
def test_html_report(capsys):
    assert main([str(CASES), "--format", "html"]) == 0
    html = capsys.readouterr().out
    assert html.startswith("<!doctype html>") and "Mean scores" in html and html.count('<tr class="case">') == 2
def test_html_threshold(capsys):
    assert main([str(CASES), "--format", "html", "--min-overall", "1.1"]) == 1
def test_empty_html(tmp_path, capsys):
    f = tmp_path/"empty.json"; f.write_text("[]")
    assert main([str(f), "--format", "html"]) == 0
    assert "No cases to display." in capsys.readouterr().out

def test_markdown_report(capsys):
    assert main([str(CASES), "--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## RAG evaluation report") and "### Mean scores" in md
    assert "| Case |" in md and "Lowest overall: case" in md
def test_markdown_threshold(capsys):
    assert main([str(CASES), "--format", "markdown", "--min-overall", "1.1"]) == 1
def test_empty_markdown(tmp_path, capsys):
    f = tmp_path/"empty.json"; f.write_text("[]")
    assert main([str(f), "--format", "markdown"]) == 0
    assert "No cases to display." in capsys.readouterr().out
