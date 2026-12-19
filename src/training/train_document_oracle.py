"""Train a document-domain SELR checkpoint for the direct-evidence experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import EncoderVocabulary, build_encoder_vocabulary
from src.evaluation.oracle_candidate_experiment import (
    build_oracle_evidence,
    evaluate_oracle_candidates,
)
from src.graph.graph_builder import build_temporal_graph
from src.pipeline import SELRInference
from src.training.train_selr import collate_encoded_examples
from src.training.trainer import SELRAnswerModel, train_selr
from src.utils.seed import set_seed


def _encoded_examples(
    records: Sequence[Mapping[str, Any]],
    encoder: GraphQuestionEncoder,
    max_candidates: int,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with torch.no_grad():
        for record in records:
            evidence, answers = build_oracle_evidence(record)
            candidates = evidence["candidate_answer_ids"]
            if len(candidates) > max_candidates:
                raise ValueError(f"{record['qa_id']} exceeds the candidate limit")
            missing = set(answers) - set(candidates)
            if missing:
                raise ValueError(f"{record['qa_id']} has answers absent from its facts: {sorted(missing)}")
            encoded = encoder(evidence)
            memory = torch.cat((
                encoded.context_embedding.unsqueeze(0),
                encoded.node_embeddings,
                encoded.edge_embeddings,
            ))
            types = torch.cat((
                torch.zeros(1, dtype=torch.int64),
                torch.ones(encoded.node_embeddings.shape[0], dtype=torch.int64),
                torch.full((encoded.edge_embeddings.shape[0],), 2, dtype=torch.int64),
            ))
            examples.append({
                "qa_id": record["qa_id"],
                "candidate_ids": encoded.candidate_ids,
                "encoder_memory": memory,
                "encoder_memory_type_ids": types,
                "context_embeddings": encoded.context_embedding,
                "candidate_embeddings": encoded.candidate_embeddings,
                "answer_targets": torch.tensor(
                    [float(candidate in answers) for candidate in encoded.candidate_ids],
                    dtype=encoded.candidate_embeddings.dtype,
                ),
            })
    return examples


def train_document_oracle(
    documents: list[dict[str, Any]],
    qa_records: list[dict[str, Any]],
    *,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Train on all but the last training document; select on that document."""
    if not documents or not qa_records:
        raise ValueError("training documents and questions must not be empty")
    if any(doc.get("partition") != "training" for doc in documents):
        raise ValueError("only training-partition documents are allowed")
    ids = [doc.get("document_id") for doc in documents]
    if any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("each training document needs a document_id")
    if len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("at least two distinct training documents are required")
    if any(qa.get("collection") != "training" or qa.get("document_id") not in ids for qa in qa_records):
        raise ValueError("questions must belong to the supplied training documents")
    qa_ids = [qa.get("qa_id") for qa in qa_records]
    if len(set(qa_ids)) != len(qa_ids):
        raise ValueError("training QA IDs must be unique")
    validation_id = sorted(ids)[-1]
    fit = [qa for qa in qa_records if qa["document_id"] != validation_id]
    validation = [qa for qa in qa_records if qa["document_id"] == validation_id]
    if not fit or not validation:
        raise ValueError("both training and training-document validation must contain questions")

    seed = training_config["seed"]
    set_seed(seed, deterministic=training_config["deterministic"], num_threads=training_config["num_threads"])
    fit_evidence = [build_oracle_evidence(qa)[0] for qa in fit]
    graph = build_temporal_graph(
        fact for evidence in fit_evidence for fact in evidence["facts"]
    )
    vocabulary = build_encoder_vocabulary(graph, [
        {"split": "train", "question": evidence["query_context"]["question"]}
        for evidence in fit_evidence
    ])
    encoder_cfg = model_config["encoder"]
    selr_cfg = model_config["selr"]
    max_candidates = int(model_config["answer_head"]["max_candidates"])
    encoder = GraphQuestionEncoder(
        vocabulary, embedding_dim=int(encoder_cfg["embedding_dim"]),
        dropout=float(encoder_cfg["dropout"]),
    ).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    train_examples = _encoded_examples(fit, encoder, max_candidates)
    validation_examples = _encoded_examples(validation, encoder, max_candidates)
    train_loader = DataLoader(
        train_examples, batch_size=training_config["batch_size"], shuffle=True,
        collate_fn=collate_encoded_examples,
    )
    validation_loader = DataLoader(
        validation_examples, batch_size=training_config["batch_size"], shuffle=False,
        collate_fn=collate_encoded_examples,
    )
    model = SELRAnswerModel(
        int(encoder_cfg["embedding_dim"]), int(selr_cfg["latent_dim"]),
        int(selr_cfg["max_steps"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(training_config)
    config.update(model_variant="selr", objective="answer_only",
                  checkpoint_dir=str(output_dir / "training_checkpoints"))
    result = train_selr(model, train_loader, validation_loader, config=config, seed=seed)
    # This file was created by this training run; it includes optimizer and RNG state.
    best = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state_dict"], strict=True)
    bundle_path = output_dir / "document_oracle.pt"
    torch.save({
        "format_version": 1,
        "encoder_state_dict": encoder.state_dict(),
        "model_state_dict": model.state_dict(),
        "vocabulary": asdict(vocabulary),
        "encoder_config": dict(encoder_cfg),
        "selr_config": dict(selr_cfg),
        "max_candidates": max_candidates,
        "seed": seed,
        "selected_epoch": best["epoch"],
        "fit_document_ids": sorted(set(ids) - {validation_id}),
        "validation_document_ids": [validation_id],
    }, bundle_path)
    metadata = {
        "seed": seed,
        "fit_document_ids": sorted(set(ids) - {validation_id}),
        "validation_document_ids": [validation_id],
        "fit_question_count": len(fit),
        "validation_question_count": len(validation),
        "encoder_policy": "frozen_random_initialized_from_seed",
        "selected_epoch": best["epoch"],
        "training": asdict(result),
        "checkpoint_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
    }
    return bundle_path, metadata


def load_document_oracle(path: Path) -> SELRInference:
    """Restore the saved encoder, vocabulary and answer model."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != 1:
        raise ValueError("unsupported document oracle checkpoint")
    vocab = bundle["vocabulary"]
    vocabulary = EncoderVocabulary(
        entity_ids=tuple(vocab["entity_ids"]), relation_ids=tuple(vocab["relation_ids"]),
        question_tokens=tuple(vocab["question_tokens"]),
    )
    encoder_cfg, selr_cfg = bundle["encoder_config"], bundle["selr_config"]
    encoder = GraphQuestionEncoder(
        vocabulary, embedding_dim=int(encoder_cfg["embedding_dim"]),
        dropout=float(encoder_cfg["dropout"]),
    )
    model = SELRAnswerModel(
        int(encoder_cfg["embedding_dim"]), int(selr_cfg["latent_dim"]),
        int(selr_cfg["max_steps"]),
    )
    encoder.load_state_dict(bundle["encoder_state_dict"], strict=True)
    model.load_state_dict(bundle["model_state_dict"], strict=True)
    encoder.eval()
    model.eval()
    return SELRInference(
        encoder=encoder, model=model, retrieval_settings={},
        max_candidates=bundle["max_candidates"],
        provenance={
            "checkpoint_id": "document_oracle",
            "checkpoint_path": str(path),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": bundle["seed"], "selected_epoch": bundle["selected_epoch"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    destination = (args.output_dir or root / "outputs" / "experiments" / "document_oracle").resolve()
    collection = root / "data" / "raw" / "data_collection"
    train_docs_path = collection / "training" / "training_collection.json"
    train_qa_path = collection / "training" / "training_qa.json"
    dev_docs_path = collection / "development" / "development_collection.json"
    dev_qa_path = collection / "development" / "development_qa.json"
    def read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    documents, qa_records = read_json(train_docs_path), read_json(train_qa_path)
    dev_documents = read_json(dev_docs_path)
    for field in ("document_id", "source_uri", "sha256_raw_text"):
        train_values = {doc[field] for doc in documents}
        dev_values = {doc[field] for doc in dev_documents}
        if train_values & dev_values:
            raise ValueError(f"training and development documents overlap by {field}")
    model_path, config_path = root / "configs" / "model_config.yaml", root / "configs" / "training_config.yaml"
    model_config = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    training_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint, metadata = train_document_oracle(
        documents, qa_records, model_config=model_config,
        training_config=training_config, output_dir=destination,
    )
    metadata["input_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("training_documents", train_docs_path), ("training_qa", train_qa_path),
                           ("model_config", model_path), ("training_config", config_path))
    }
    (destination / "training_report.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    runtime = load_document_oracle(checkpoint)
    dev_qa = read_json(dev_qa_path)
    dev_ids = {doc["document_id"] for doc in dev_documents}
    if not isinstance(dev_qa, list) or not dev_qa or any(
        qa.get("collection") != "development" or qa.get("document_id") not in dev_ids
        for qa in dev_qa
    ):
        raise ValueError("evaluation questions must belong to development documents")
    report, predictions = evaluate_oracle_candidates(dev_qa, runtime)
    report["qa_sha256"] = hashlib.sha256(dev_qa_path.read_bytes()).hexdigest()
    report["training"] = metadata
    for name, payload in (("report.json", report), ("predictions.json", predictions)):
        (destination / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    print(json.dumps({
        "question_count": report["question_count"],
        "candidate_answer_recall": report["candidate_answer_recall"],
        "answer_f1": report["answer_f1"],
        "output_dir": str(destination),
    }, indent=2))


if __name__ == "__main__":
    main()
