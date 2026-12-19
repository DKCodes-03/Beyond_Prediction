import copy
import json
from pathlib import Path

import pytest
import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import EncoderVocabulary
from src.pipeline import SELRInference, run_source_qa_pipeline
from src.pipeline_provenance import (
    build_provenance_drilldown,
    validate_answer_provenance,
)
from src.training.trainer import SELRAnswerModel


_FIXTURE = Path(__file__).parent / "fixtures" / "heterogeneous_ingestion"


def test_raw_source_qa_uses_unlabeled_queries_and_preserves_temporal_evidence(monkeypatch):
    questions = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))
    text = "Evidence path: northport -[met]-> riverdale (2024-06-12); riverdale -[visited]-> cedar (2024-06-13)."
    vocab = {
        token: index for index, token in enumerate(
            ["<pad>", "<bos>", "<eos>", *sorted(set(text.split()))]
        )
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(109)
        model = SELRAnswerModel(4, 3, 2)
        model.enable_explanation_decoder(
            vocab_size=len(vocab), max_decode_steps=11, pad_token_id=0,
        )
        model.eval()
        encoder = GraphQuestionEncoder(
            EncoderVocabulary((), (), ()), embedding_dim=4, dropout=0.0,
        ).eval()
    generated = [1, *(vocab[token] for token in text.split()), 2]
    monkeypatch.setattr(
        model.explanation_decoder, "generate",
        lambda states, *_: torch.tensor([generated], device=states.device),
    )
    runtime = SELRInference(encoder, model, {}, 8, vocab)
    result = run_source_qa_pipeline(_FIXTURE / "ingestion.json", questions, runtime, explain=True)

    assert result["status"] == "complete"
    assert result["ingestion"]["fact_count"] == 4
    assert result["execution"]["statistics"] == {
        "source_count": 5,
        "accepted_extraction_records": 5,
        "fact_count": 4,
        "node_count": 5,
        "edge_count": 4,
        "query_count": 2,
        "answered_query_count": 1,
        "retrieval_miss_count": 1,
    }
    at, before = result["queries"]
    assert at["prediction"]["predicted_answer_ids"] == ["cedar"]
    assert at["explanation"]["status"] == "valid_generated_path"
    assert at["explanation"]["evaluation"]["supported_edge_count"] == 2
    assert at["execution_trace"]["retrieval"]["fact_count"] == 2
    assert at["execution_trace"]["encoder"]["status"] == "complete"
    assert at["execution_trace"]["selr"]["status"] == "complete"
    assert at["execution_trace"]["encoder"]["node_embeddings_shape"][0] >= 1
    assert at["execution_trace"]["selr"]["latent_states_shape"][-1] == model.latent_dim
    assert at["execution_trace"]["answer"]["status"] == "ok"
    assert at["execution_trace"]["answer"]["duration_ms"] >= 0
    assert at["execution_trace"]["explanation"]["status"] == "valid_generated_path"
    evidence = result["ingestion"]["evidence_by_fact_id"]
    assert len(at["retrieval"]["retrieved_fact_ids"]) == 2
    assert all(fact_id in evidence for fact_id in at["retrieval"]["retrieved_fact_ids"])
    assert before["prediction"]["status"] == "retrieval_miss"
    assert before["explanation"]["status"] == "skipped_no_answer"
    assert len(before["retrieval"]["retrieved_fact_ids"]) == 1
    assert before["execution_trace"]["encoder"]["status"] == "skipped"
    assert before["execution_trace"]["selr"]["status"] == "skipped"
    assert before["execution_trace"]["answer"]["duration_ms"] is None
    assert before["execution_trace"]["explanation"]["status"] == "skipped_no_answer"
    assert {
        "extraction",
        "graph_construction",
        "retrieval",
        "reasoning",
        "explanation",
        "encoder",
        "selr",
        "answer",
    }.issubset(result["execution"]["stage_timings_ms"])

    saved = json.loads(json.dumps(result))
    assert validate_answer_provenance(saved, ingestion_config=_FIXTURE / "ingestion.json") == {
        "queries": 2,
        "answer_witnesses": 1,
        "graph_facts": 4,
        "extraction_records": 5,
        "source_documents": 5,
    }
    provenance = saved["provenance"]
    answer, = provenance["query_links"]["at_cutoff"]["answer_witnesses"]
    assert answer["supporting_fact_ids"] == at["retrieval"]["retrieved_fact_ids"]
    assert provenance["query_links"]["before_cutoff"]["answer_witnesses"] == []
    edges = provenance["query_links"]["at_cutoff"]["explanation_claim_links"]
    assert [edge["matched_fact_id"] for edge in edges] == answer["supporting_fact_ids"]
    visit_id = answer["supporting_fact_ids"][1]
    original_ids = {
        provenance["source_documents"][
            provenance["extraction_links"][index]["source_document_id"]
        ]["original_source_id"]
        for index in provenance["fact_extraction_indices"][visit_id]
    }
    assert original_ids == {"example:regional-news-2024-06-14", "example:report-pdf"}
    drilldown = build_provenance_drilldown(saved, qa_id="at_cutoff")
    assert saved["provenance_drilldown"]["queries"][0]["qa_id"] == "at_cutoff"
    assert saved["provenance_drilldown"]["queries"][0]["answers"][0]["answer_id"] == "cedar"
    assert drilldown["queries"][0]["predicted_answer_ids"] == ["cedar"]
    drilldown_facts = [
        fact
        for fact in drilldown["queries"][0]["answers"][0]["supporting_path"]
        if fact["fact_id"] == visit_id
    ]
    assert len(drilldown_facts) == 1
    drilldown_fact = drilldown_facts[0]
    assert len(drilldown_fact["extraction_chains"]) == 2

    bad = copy.deepcopy(saved)
    bad["provenance"]["fact_extraction_indices"][visit_id] = [0]
    with pytest.raises(ValueError, match="stored provenance"):
        validate_answer_provenance(bad)
    bad = copy.deepcopy(saved)
    bad["provenance"]["extraction_links"][0]["source_document_id"] = "source:missing"
    with pytest.raises(ValueError, match="stored provenance"):
        validate_answer_provenance(bad)
    bad = copy.deepcopy(saved)
    bad["provenance"]["query_links"]["at_cutoff"]["answer_witnesses"][0]["supporting_fact_ids"].reverse()
    with pytest.raises(ValueError, match="stored provenance"):
        validate_answer_provenance(bad)
    bad = copy.deepcopy(saved)
    bad["queries"][1]["retrieval"]["retrieved_fact_ids"].append(visit_id)
    with pytest.raises(ValueError, match="stored retrieval"):
        validate_answer_provenance(bad)
    bad = copy.deepcopy(saved)
    bad["ingestion"]["evidence_by_fact_id"][visit_id][0]["provenance"]["source_id"] = "unknown"
    with pytest.raises(ValueError, match="extraction evidence"):
        validate_answer_provenance(bad)

    disabled = run_source_qa_pipeline(_FIXTURE / "ingestion.json", questions, runtime)
    assert disabled["queries"][0]["prediction"] == at["prediction"]
    assert disabled["queries"][0]["explanation"]["status"] == "disabled"
