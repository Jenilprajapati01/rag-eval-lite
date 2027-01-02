from rag_eval_lite import evaluate, evaluate_batch, faithfulness, sentence_breakdown, split_sentences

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
        if not isinstance(v,(int,float)): continue
        assert 0.0 <= v <= 1.0

def test_sentence_breakdown_grounded_and_hallucinated():
    rows = sentence_breakdown(
        "The Eiffel Tower is located in Paris. It stands beside the ocean in Tokyo.", CTX)
    assert len(rows) == 2
    assert rows[0]["supported"] is True and rows[0]["faithfulness"] > 0.7
    assert rows[1]["supported"] is False
    assert "tokyo" in rows[1]["unsupported_tokens"]
    assert "paris" in rows[0]["supported_tokens"]

def test_sentence_breakdown_empty_and_no_context():
    assert sentence_breakdown("", CTX) == []
    rows = sentence_breakdown("Paris is in France.", [])
    assert rows[0]["faithfulness"] == 0.0 and rows[0]["supported"] is False

def test_evaluate_includes_sentences_and_batch_means_numeric():
    r = evaluate("Where is the Eiffel Tower?", "The Eiffel Tower is in Paris.", CTX)
    assert r.sentences and r.sentences[0]["sentence"].endswith("Paris.")
    out = evaluate_batch([{"question": "Where?", "answer": "In Paris.", "contexts": CTX}])
    assert "sentences" not in out["means"] and out["rows"][0]["sentences"]

def test_split_sentences():
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]

from rag_eval_lite import worst_cases
def test_batch_mins_and_worst_cases():
    out = evaluate_batch([
        {"question": "Where is the Eiffel Tower?", "answer": "In Paris, France.", "contexts": CTX},
        {"question": "Where is the Eiffel Tower?", "answer": "In Tokyo near the ocean.", "contexts": CTX},
    ])
    assert out["mins"]["faithfulness"] == min(r["faithfulness"] for r in out["rows"])
    assert out["mins"]["overall"] < out["means"]["overall"]
    assert worst_cases(out, n=1)[0]["case"] == 2
    assert worst_cases({"rows": []}) == []

from rag_eval_lite import unsupported_numbers
def test_unsupported_numbers_flags_invented_figures():
    assert unsupported_numbers("It is 330 metres tall, completed in 1889.", CTX) == ["330"]
    assert unsupported_numbers("Completed in 1889.", CTX) == []
    assert unsupported_numbers("No numbers here.", CTX) == []
def test_unsupported_numbers_normalises_formatting():
    assert unsupported_numbers("Costs 1,299 dollars, 50% off.", ["Price: 1299 dollars, 50 percent off."]) == []
    assert unsupported_numbers("Costs 1299.0 dollars.", ["1299 dollars"]) == []
def test_evaluate_reports_unsupported_numbers():
    r = evaluate("How tall?", "The Eiffel Tower is 330 metres tall.", CTX)
    assert r.unsupported_numbers == ["330"]
    out = evaluate_batch([{"question": "How tall?", "answer": "330 metres.", "contexts": CTX}])
    assert "unsupported_numbers" not in out["means"]

from rag_eval_lite import context_redundancy, duplicate_contexts
def test_duplicate_contexts_flags_echoes_not_distinct_chunks():
    ctx = ["Paris is the capital of France.", "Paris is the capital of France!",
           "The tower was completed in 1889."]
    pairs = duplicate_contexts(ctx)
    assert len(pairs) == 1 and pairs[0]["contexts"] == [1, 2] and pairs[0]["similarity"] >= 0.8
    assert duplicate_contexts(ctx[:1]) == [] and duplicate_contexts([]) == []
def test_context_redundancy_share():
    ctx = ["alpha beta gamma", "alpha beta gamma", "delta epsilon zeta", "alpha beta gamma"]
    assert context_redundancy(ctx) == 0.5
    assert context_redundancy(["only one chunk"]) == 0.0
def test_evaluate_reports_redundancy():
    r = evaluate("Where?", "In Paris.", ["Paris is in France.", "Paris is in France."])
    assert r.context_redundancy == 0.5 and r.duplicate_contexts[0]["contexts"] == [1, 2]
    out = evaluate_batch([{"question": "Where?", "answer": "In Paris.",
                           "contexts": ["Paris is in France.", "Paris is in France."]}])
    assert out["means"]["context_redundancy"] == 0.5
    assert "duplicate_contexts" not in out["means"]

from rag_eval_lite import context_utilization, unused_contexts
def test_unused_contexts_flags_untouched_chunks():
    ctx = ["Paris is the capital of France.", "Bananas grow in tropical climates.",
           "The tower was completed in 1889."]
    assert unused_contexts("Paris is in France.", ctx) == [2, 3]
    assert unused_contexts("Paris France tower completed 1889.", ctx) == [2]
    assert unused_contexts("anything", []) == []
def test_context_utilization_share():
    ctx = ["Paris France capital", "banana tropical fruit", "ocean waves tide", "mountain snow peak"]
    assert context_utilization("Paris is in France.", ctx) == 0.25
    assert context_utilization("Paris France.", []) == 0.0
def test_evaluate_reports_utilization():
    r = evaluate("Where?", "Paris is in France.", ["Paris is in France.", "Bananas are yellow fruit."])
    assert r.context_utilization == 0.5 and r.unused_contexts == [2]
    out = evaluate_batch([{"question": "Where?", "answer": "Paris is in France.",
                           "contexts": ["Paris is in France.", "Bananas are yellow fruit."]}])
    assert out["means"]["context_utilization"] == 0.5 and "unused_contexts" not in out["means"]

from rag_eval_lite import is_false_refusal, is_refusal
def test_is_refusal_detects_abstentions():
    assert is_refusal("I don't know based on the provided context.")
    assert is_refusal("There is not enough information to answer.")
    assert is_refusal("")
    assert not is_refusal("The Eiffel Tower is in Paris, France.")
def test_false_refusal_needs_relevant_context():
    q = "Where is the Eiffel Tower in Paris France?"
    assert is_false_refusal(q, "I don't know.", CTX)
    assert not is_false_refusal(q, "I don't know.", ["Bananas grow in tropical climates."])
    assert not is_false_refusal(q, "In Paris, France.", CTX)
def test_evaluate_reports_refusal_flags():
    r = evaluate("Where is the Eiffel Tower in Paris France?", "I don't know.", CTX)
    assert r.is_refusal and r.is_false_refusal
    out = evaluate_batch([{"question": "Where is the Eiffel Tower in Paris France?",
                           "answer": "I don't know.", "contexts": CTX}])
    assert out["rows"][0]["is_false_refusal"] is True
    assert "is_refusal" not in out["means"]
