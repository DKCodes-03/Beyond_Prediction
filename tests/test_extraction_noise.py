import json
from pathlib import Path

import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import EncoderVocabulary
from src.evaluation.extraction_noise import run_extraction_noise
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.pipeline import SELRInference
from src.training.trainer import SELRAnswerModel


def test_noise_levels_move_or_remove_duplicate_evidence_together():
    fixture = Path(__file__).parent / "fixtures" / "heterogeneous_ingestion"
    records = run_ingestion_config(fixture / "ingestion.json")["extraction_records"]
    originals = json.dumps(records, sort_keys=True)
    questions = json.loads((fixture / "noise_questions.json").read_text(encoding="utf-8"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(111)
        encoder = GraphQuestionEncoder(EncoderVocabulary((), (), ()), 4, dropout=0).eval()
        model = SELRAnswerModel(4, 3, 2).eval()
    report = run_extraction_noise(
        records, questions, SELRInference(encoder, model, {}, 8),
        levels=(0.25, 0.5, 0.75, 1.0), seed=111,
    )

    dropped = report["conditions"]["drop_fact"]
    delayed = report["conditions"]["delay_date"]
    assert [row["graph_fact_count"] for row in dropped] == [4, 3, 2, 1, 0]
    assert [row["graph_fact_count"] for row in delayed] == [4] * 5
    assert [row["affected_extraction_records"] for row in delayed] == [0, 1, 2, 3, 5]
    for drop, delay in zip(dropped, delayed, strict=True):
        assert drop["affected_clean_fact_ids"] == delay["affected_clean_fact_ids"]
        assert len(delay["shifted_dates"]) == len(delay["affected_clean_fact_ids"])
    assert [row["selr"]["answers"]["exact_match_accuracy"] for row in delayed] == [
        1.0, 0.8, 0.6, 0.2, 0.0,
    ]
    assert [row["graph_path_control"]["explanations_on_clean_graph"]["supporting_path_validity"]
            for row in delayed] == [1.0, 0.8, 0.6, 0.2, 0.0]
    assert json.dumps(records, sort_keys=True) == originals
