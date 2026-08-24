"""Dependency-free, reproducible lexical retrieval baseline and metric calculator."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def tokens(text):
    return TOKEN.findall(text.lower())


def build_index(corpus):
    docs = [Counter(tokens(row["text"])) for row in corpus]
    df = Counter(term for doc in docs for term in doc)
    size = len(docs)
    idf = {term: math.log((size + 1) / (freq + 1)) + 1 for term, freq in df.items()}
    vectors = []
    for doc in docs:
        vector = {term: freq * idf[term] for term, freq in doc.items()}
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1
        vectors.append(({term: value / norm for term, value in vector.items()}))
    return idf, vectors


def rank(query, corpus, idf, vectors):
    counts = Counter(tokens(query))
    q = {term: freq * idf.get(term, 0) for term, freq in counts.items()}
    norm = math.sqrt(sum(value * value for value in q.values())) or 1
    q = {term: value / norm for term, value in q.items()}
    scored = [(sum(value * vector.get(term, 0) for term, value in q.items()), row["chunk_id"])
              for row, vector in zip(corpus, vectors)]
    return sorted(scored, reverse=True)


def evaluate(corpus, examples, threshold=0.05):
    idf, vectors = build_index(corpus)
    hits, reciprocal, answerable, abstained = defaultdict(int), 0.0, 0, 0
    false_answers, unanswerable = 0, 0
    predictions = []
    for example in examples:
        ranked = [(score, cid) for score, cid in rank(example["query"], corpus, idf, vectors) if score >= threshold]
        relevant = set(example["relevant_chunk_ids"])
        ids = [cid for _, cid in ranked]
        if example["answerable"]:
            answerable += 1
            for k in (1, 3, 5):
                hits[k] += bool(relevant & set(ids[:k]))
            ranks = [position for position, cid in enumerate(ids, 1) if cid in relevant]
            reciprocal += 1 / min(ranks) if ranks else 0
            abstained += not ids
        else:
            unanswerable += 1
            false_answers += bool(ids)
        predictions.append({"id": example["id"], "retrieved": ids[:5], "scores": [round(s, 6) for s, _ in ranked[:5]]})
    return {
        "backend": "stdlib_tfidf_cosine_baseline", "threshold": threshold,
        "sample_count": len(examples), "answerable_count": answerable, "unanswerable_count": unanswerable,
        "recall@1": hits[1] / answerable, "recall@3": hits[3] / answerable,
        "recall@5": hits[5] / answerable, "mrr": reciprocal / answerable,
        "answerable_abstention_rate": abstained / answerable,
        "unanswerable_false_answer_rate": false_answers / unanswerable if unanswerable else None,
        "unanswerable_correct_abstention_rate": 1 - false_answers / unanswerable if unanswerable else None,
        "created_at": datetime.now(timezone.utc).isoformat(), "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="evaluation/corpus.jsonl")
    parser.add_argument("--dataset", default="evaluation/dataset.jsonl")
    parser.add_argument("--output", default="artifacts/evaluation/retrieval_metrics.json")
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    result = evaluate(load_jsonl(args.corpus), load_jsonl(args.dataset), args.threshold)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
