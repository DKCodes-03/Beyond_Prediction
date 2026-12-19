import json
from pathlib import Path

import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import EncoderVocabulary
from src.evaluation.pipeline_benchmark import benchmark_pipeline
from src.pipeline import SELRInference
from src.training.trainer import SELRAnswerModel


def test_measurement_scopes_cover_only_executed_stages():
    fixture = Path(__file__).parent / "fixtures" / "heterogeneous_ingestion"
    questions = json.loads((fixture / "questions.json").read_text(encoding="utf-8"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(112)
        encoder = GraphQuestionEncoder(EncoderVocabulary((), (), ()), 4, dropout=0).eval()
        model = SELRAnswerModel(4, 3, 2)
        model.enable_explanation_decoder(vocab_size=4, max_decode_steps=2, pad_token_id=0)
        model.eval()
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "test": 3}
    report = benchmark_pipeline(
        fixture / "ingestion.json", questions, SELRInference(encoder, model, {}, 8, vocab),
        warmups=1, repetitions=2,
    )

    assert report["workload"]["sources"] == 5
    assert report["workload"]["queries"] == 2
    assert report["workload"]["answered_queries"] == 1
    stages = report["stages"]
    assert {name: row["calls_per_run"] for name, row in stages.items()} == {
        "extraction": [1, 1], "graph_construction": [1, 1],
        "retrieval": [2, 2], "reasoning": [1, 1], "explanation": [1, 1],
    }
    for row in stages.values():
        assert len(row["samples_ms"]) == 2
        assert 0 <= row["median_ms"] <= row["p95_ms"]
        assert row["python_heap_peak_increment_bytes"] >= 0
    assert len(report["overall_latency"]["samples_ms"]) == 2
    assert report["cache_statistics"]["available"] is False
    assert report["cache_statistics"]["enabled"] is False
