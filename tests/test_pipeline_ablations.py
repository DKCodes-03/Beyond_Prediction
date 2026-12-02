import json
from pathlib import Path

import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import EncoderVocabulary
from src.evaluation.pipeline_ablations import run_pipeline_ablations
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.pipeline import SELRInference
from src.training.trainer import SELRAnswerModel


def test_ablation_changes_one_component_at_a_time():
    fixture = Path(__file__).parent / "fixtures" / "heterogeneous_ingestion"
    records = run_ingestion_config(fixture / "ingestion.json")["extraction_records"]
    questions = json.loads((fixture / "noise_questions.json").read_text(encoding="utf-8"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        encoder = GraphQuestionEncoder(EncoderVocabulary((), (), ()), 4, dropout=0).eval()
        model = SELRAnswerModel(4, 3, 2)
        model.enable_explanation_decoder(vocab_size=4, max_decode_steps=2, pad_token_id=0)
        model.eval()
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "test": 3}
    runtime = SELRInference(encoder, model, {"max_edges": 8}, 8, vocab)
    calls = []
    hook = model.reasoner.register_forward_hook(lambda *_: calls.append(True))
    try:
        result = run_pipeline_ablations(records, questions, runtime)
    finally:
        hook.remove()

    conditions = result["conditions"]
    assert len(calls) == 17  # Baseline 5, extraction 3, retrieval 4, bypass 0, disabled decoding 5.
    assert [conditions[name]["answers"]["exact_match_accuracy"] for name in (
        "baseline", "extraction", "retrieval", "selr", "explanation",
    )] == [1, 0.6, 0.8, 1, 1]
    assert conditions["extraction"]["graph_fact_count"] == 3
    assert conditions["retrieval"]["graph_fact_count"] == 4
    assert conditions["explanation"]["generation_status_counts"] == {"disabled": 5}
    assert conditions["explanation"]["max_shared_candidate_probability_change"] == 0
    for baseline, selr, explanation in zip(
        conditions["baseline"]["predictions"],
        conditions["selr"]["predictions"],
        conditions["explanation"]["predictions"],
        strict=True,
    ):
        assert baseline["retrieval"] == selr["retrieval"] == explanation["retrieval"]
        assert baseline["prediction"] == explanation["prediction"]
    assert runtime.retrieval_settings["max_edges"] == 8
