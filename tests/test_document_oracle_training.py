import pytest

from src.evaluation.oracle_candidate_experiment import evaluate_oracle_candidates
from src.training.train_document_oracle import (
    load_document_oracle,
    train_document_oracle,
)


def _qa(qa_id, doc_id, subject, answer):
    return {
        "qa_id": qa_id, "document_id": doc_id, "collection": "training",
        "plain_text": {"question": "Who?"},
        "srq": {"seed_entity": subject, "relation_path": ["knows"], "answer": [answer]},
        "reference_graph_facts": [{
            "subject": subject, "predicate": "knows", "object": answer,
            "timestamp": "2020-01-01",
        }],
    }


def _configs():
    model = {
        "encoder": {"embedding_dim": 8, "dropout": 0.0},
        "selr": {"latent_dim": 8, "max_steps": 2},
        "answer_head": {"max_candidates": 10},
    }
    training = {
        "seed": 17, "deterministic": True, "num_threads": 1, "device": "cpu",
        "max_epochs": 2, "batch_size": 2, "max_steps": 20,
        "max_runtime_seconds": 60,
        "optimizer": {"name": "adamw", "learning_rate": 0.001, "weight_decay": 0.0},
        "validation": {"every_epochs": 1, "early_stopping_patience": 2},
    }
    return model, training


def test_training_split_and_checkpoint_round_trip(tmp_path):
    documents = [
        {"document_id": "train_a", "partition": "training"},
        {"document_id": "train_b", "partition": "training"},
    ]
    questions = [
        _qa("a", "train_a", "Alice", "Bob"),
        _qa("b", "train_b", "Carol", "Dave"),
    ]
    model, training = _configs()
    path, metadata = train_document_oracle(
        documents, questions, model_config=model, training_config=training, output_dir=tmp_path,
    )
    runtime = load_document_oracle(path)
    assert metadata["fit_document_ids"] == ["train_a"]
    assert metadata["validation_document_ids"] == ["train_b"]
    assert "Alice" in runtime.encoder.embeddings.entity_index
    assert "Carol" not in runtime.encoder.embeddings.entity_index
    first, _ = evaluate_oracle_candidates([questions[1]], runtime)
    second, _ = evaluate_oracle_candidates([questions[1]], load_document_oracle(path))
    assert first["model_metrics"] == second["model_metrics"]
    assert first["model_invocation_count"] == 1


def test_training_rejects_non_training_documents_and_questions(tmp_path):
    model, training = _configs()
    documents = [
        {"document_id": "train_a", "partition": "training"},
        {"document_id": "dev_b", "partition": "development"},
    ]
    questions = [_qa("a", "train_a", "Alice", "Bob")]
    with pytest.raises(ValueError, match="only training-partition"):
        train_document_oracle(
            documents, questions, model_config=model, training_config=training, output_dir=tmp_path,
        )
    documents[1]["partition"] = "training"
    questions.append(_qa("b", "other", "Carol", "Dave"))
    with pytest.raises(ValueError, match="belong to"):
        train_document_oracle(
            documents, questions, model_config=model, training_config=training, output_dir=tmp_path,
        )
