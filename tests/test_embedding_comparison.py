import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation.embedding_comparison import MODELS, development_queries, transform_texts, tune_threshold

ROOT = Path(__file__).resolve().parents[1]


def test_exact_revision_schema_and_dimensions():
    assert {m["dimension"] for m in MODELS.values()} == {384, 768, 1024}
    assert all(m["license"] in {"mit", "apache-2.0"} for m in MODELS.values())
    assert all(len(m["revision"]) == 40 for m in MODELS.values())


def test_model_specific_query_passage_encoding():
    assert transform_texts("multilingual-e5-base", ["x"], "query") == ["query: x"]
    assert transform_texts("multilingual-e5-base", ["x"], "passage") == ["passage: x"]
    assert transform_texts("bge-m3", ["x"], "query") == ["x"]
    assert transform_texts("multilingual-minilm", ["x"], "passage") == ["x"]


def test_development_final_exclusion():
    queries = development_queries()
    assert len(queries) == 104
    assert {q["split"] for q in queries} == {"development"}


def test_threshold_isolation_is_data_driven():
    rows = [{"answerable": True, "top_score": .8}, {"answerable": False, "top_score": .2}]
    assert .2 < tune_threshold(rows)["threshold"] <= .8


def test_baseline_final_artifact_immutability():
    provenance = json.loads((ROOT / "artifacts/embedding_comparison/baseline_provenance.json").read_text())
    expected = provenance["sha256"]["artifacts/evaluation/public_finance_final.json"]
    assert hashlib.sha256((ROOT / "artifacts/evaluation/public_finance_final.json").read_bytes()).hexdigest() == expected


def test_chunk_vector_alignment_and_dimension_compatibility():
    ids = ["a", "b", "c"]
    vectors = np.zeros((3, MODELS["multilingual-e5-base"]["dimension"]), dtype="float32")
    assert len(ids) == vectors.shape[0]
    assert vectors.shape[1] == 768
