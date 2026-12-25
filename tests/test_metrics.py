from rag_eval_lite import evaluate, evaluate_batch, faithfulness

CTX = ["The Eiffel Tower is located in Paris, France. It was completed in 1889."]

def test_grounded_answer_scores_high():
    r = evaluate("Where is the Eiffel Tower?", "The Eiffel Tower is located in Paris, France.", CTX)
    assert r.faithfulness > 0.7
    assert r.overall > 0.4

def test_hallucinated_answer_scores_low():
    r = evaluate("Where is the Eiffel Tower?", "It stands in Tokyo near Mount Fuji and the ocean.", CTX)
    assert r.faithfulness < 0.4

def test_empty_context():
    assert faithfulness("anything here", []) == 0.0

def test_batch_means():
    out = evaluate_batch([
        {"question": "Where is the Eiffel Tower?", "answer": "In Paris, France.", "contexts": CTX},
        {"question": "When was it completed?", "answer": "It was completed in 1889.", "contexts": CTX},
    ])
    assert out["count"] == 2
    assert 0 <= out["means"]["overall"] <= 1

def test_scores_bounded():
    r = evaluate("q words here", "a words here", ["a words here context"])
    for v in r.to_dict().values():
        assert 0.0 <= v <= 1.0

def test_sentence_breakdown_preserves_means_and_default_rows():
    cases = [{"question": "Where?", "answer": "Paris, France! Tokyo Paris? ... Japan", "contexts": CTX}]
    default = evaluate_batch(cases)
    detailed = evaluate_batch(cases, sentence_breakdown=True)
    assert detailed["rows"][0].pop("sentence_faithfulness") == [
        {"sentence": "Paris, France", "faithfulness": 1.0},
        {"sentence": "Tokyo Paris", "faithfulness": 0.5},
        {"sentence": "Japan", "faithfulness": 0.0},
    ]
    assert detailed == default


def test_sentence_breakdown_cli(tmp_path, capsys):
    import json
    from rag_eval_lite.cli import main

    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"question": "", "answer": a} for a in ["...", "Paris."]]))
    assert main([str(path), "--sentence-breakdown", "--min-overall", "0.5"]) == 1
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert rows[0]["sentence_faithfulness"] == []
    assert rows[1]["sentence_faithfulness"] == [{"sentence": "Paris", "faithfulness": 0.0}]
