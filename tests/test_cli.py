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

def test_baseline_no_regression(tmp_path, capsys):
    assert main([str(CASES)]) == 0
    base = tmp_path/"base.json"; base.write_text(capsys.readouterr().out)
    assert main([str(CASES), "--baseline", str(base)]) == 0
    assert json.loads(capsys.readouterr().out)["comparison"]["regressed"] is False
def test_baseline_regression_fails(tmp_path, capsys):
    base = tmp_path/"base.json"
    base.write_text(json.dumps({"count":2,"means":{"overall":1.0,"faithfulness":1.0},"rows":[]}))
    assert main([str(CASES), "--baseline", str(base), "--format", "markdown"]) == 1
    assert "Regressed beyond" in capsys.readouterr().out

def test_min_faithfulness_per_case_gate(tmp_path, capsys):
    f = tmp_path/"cases.json"
    f.write_text(json.dumps([
        {"question": "Where is the Eiffel Tower?", "answer": "The Eiffel Tower is in Paris, France.", "contexts": ["The Eiffel Tower is located in Paris, France."]},
        {"question": "Where is the Eiffel Tower?", "answer": "It stands in Tokyo near the ocean.", "contexts": ["The Eiffel Tower is located in Paris, France."]},
    ]))
    # Mean overall passes easily; the per-case faithfulness gate must still fail.
    assert main([str(f), "--min-faithfulness", "0.5"]) == 1
    capsys.readouterr()
    assert main([str(f), "--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert "Worst score per metric" in md and "Worst cases by overall: case 2" in md

def test_jsonl_cases(tmp_path, capsys):
    f = tmp_path/"cases.jsonl"
    f.write_text('{"question": "Where is the Eiffel Tower?", "answer": "In Paris, France.", "contexts": ["The Eiffel Tower is in Paris, France."]}\n\n{"question": "When?", "answer": "In 1889.", "contexts": ["Completed in 1889."]}\n')
    assert main([str(f)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 2

def test_jsonl_bad_line_names_line(tmp_path, capsys):
    f = tmp_path/"bad.jsonl"; f.write_text('{"question": "q", "answer": "a"}\nnot json\n')
    assert main([str(f)]) == 2
    assert ":2:" in capsys.readouterr().err

def test_case_validation_names_field(tmp_path, capsys):
    f = tmp_path/"bad.json"; f.write_text(json.dumps([{"question": "q", "contexts": "nope"}]))
    assert main([str(f)]) == 2
    assert "case 1" in capsys.readouterr().err

def test_strict_numbers_gate(tmp_path, capsys):
    f = tmp_path/"cases.json"
    f.write_text(json.dumps([{"question": "Price?", "answer": "It costs 499 dollars.",
                              "contexts": ["The product is available in blue."]}]))
    assert main([str(f)]) == 0
    capsys.readouterr()
    assert main([str(f), "--strict-numbers"]) == 1
    capsys.readouterr()
    assert main([str(f), "--format", "markdown"]) == 0
    assert "Unsupported numbers" in capsys.readouterr().out

def test_max_redundancy_gate(tmp_path, capsys):
    f = tmp_path/"cases.json"
    f.write_text(json.dumps([{"question": "Where?", "answer": "In Paris.",
        "contexts": ["Paris is in France.", "Paris is in France.", "Paris is in France."]}]))
    assert main([str(f)]) == 0
    capsys.readouterr()
    assert main([str(f), "--max-redundancy", "0.3"]) == 1
    capsys.readouterr()
    assert main([str(f), "--format", "markdown"]) == 0
    assert "Duplicate contexts" in capsys.readouterr().out
def test_min_utilization_gate(tmp_path, capsys):
    f = tmp_path/"cases.json"
    f.write_text(json.dumps([{"question": "Where?", "answer": "Paris is in France.",
        "contexts": ["Paris is in France.", "Bananas are yellow fruit.", "Ocean waves are salty."]}]))
    assert main([str(f)]) == 0
    capsys.readouterr()
    assert main([str(f), "--min-utilization", "0.5"]) == 1
    capsys.readouterr()
    assert main([str(f), "--format", "markdown"]) == 0
    assert "Unused contexts" in capsys.readouterr().out

def test_strict_refusals_gate(tmp_path, capsys):
    f = tmp_path/"cases.json"
    f.write_text(json.dumps([{"question": "Where is the Eiffel Tower in Paris France?",
        "answer": "I don't know.", "contexts": ["The Eiffel Tower is in Paris, France."]}]))
    assert main([str(f)]) == 0
    capsys.readouterr()
    assert main([str(f), "--strict-refusals"]) == 1
    capsys.readouterr()
    assert main([str(f), "--format", "markdown"]) == 0
    assert "False refusals" in capsys.readouterr().out
