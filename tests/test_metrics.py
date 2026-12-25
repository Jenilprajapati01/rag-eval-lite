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
