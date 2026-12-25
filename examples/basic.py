from rag_eval_lite import evaluate

contexts = ["The Eiffel Tower is located in Paris, France. It was completed in 1889."]
grounded = evaluate("Where is the Eiffel Tower?", "The Eiffel Tower is located in Paris, France.", contexts)
hallucinated = evaluate("Where is the Eiffel Tower?", "It stands in Tokyo near Mount Fuji.", contexts)
print("grounded    ", grounded)
print("hallucinated", hallucinated)
