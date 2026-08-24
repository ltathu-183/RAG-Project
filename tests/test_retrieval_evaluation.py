from evaluation.evaluate_retrieval import evaluate


def test_metrics_support_multiple_relevant_chunks():
    corpus = [{"chunk_id": "a", "text": "alpha control"}, {"chunk_id": "b", "text": "alpha backup"}]
    examples = [{"id": "q", "query": "alpha backup", "relevant_chunk_ids": ["a", "b"], "answerable": True}]
    metrics = evaluate(corpus, examples, threshold=0)
    assert metrics["recall@1"] == 1 and metrics["mrr"] == 1
