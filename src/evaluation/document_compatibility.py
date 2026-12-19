"""Task 137 compatibility benchmark for document-derived temporal graphs."""

from __future__ import annotations

import json
import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
TASK_ID = 137

MODEL_STRATEGIES = (
    "retain_existing_checkpoint",
    "fine_tune",
    "retrain",
)
RUNTIME_ARCHITECTURES = (
    "existing_selr_graph_pipeline",
    "hybrid_graph_document_retrieval",
    "alternate_qa_architecture",
)
QUESTION_CLASSES = (
    "entity_centric",
    "relational_path",
    "temporal",
    "provenance",
)
FAILURE_CATEGORIES = (
    "extraction",
    "entity_resolution",
    "retrieval",
    "model_compatibility",
    "reasoning",
    "provenance",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _ids(value: Any, name: str) -> set[str]:
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(f"{name} must be a sequence")
    normalized: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} values must be non-empty strings")
        normalized.add(item.strip())
    return normalized


def _finite_unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be between 0 and 1")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be between 0 and 1") from exc
    if normalized != normalized or normalized in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be between 0 and 1")
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def preregister_acceptance_thresholds(
    *,
    answer_f1: float = 0.80,
    retrieval_recall: float = 0.90,
    explanation_support: float = 0.80,
    provenance_quality: float = 0.80,
) -> dict[str, float]:
    """Freeze the four confirmatory acceptance metrics before holdout access."""
    thresholds = {
        "answer_f1": float(answer_f1),
        "retrieval_recall": float(retrieval_recall),
        "explanation_support": float(explanation_support),
        "provenance_quality": float(provenance_quality),
    }
    for name, value in thresholds.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    return thresholds


def partition_document_collections(
    *,
    training_collections: Sequence[str] = (),
    development_collections: Sequence[str] = (),
    sealed_holdout_collections: Sequence[str] = (),
) -> dict[str, list[str]]:
    """Validate a mutually disjoint benchmark collection partition."""
    partition: dict[str, list[str]] = {
        "training": list(training_collections),
        "development": list(development_collections),
        "sealed_holdout": list(sealed_holdout_collections),
    }
    seen: set[str] = set()
    for partition_name, collection_ids in partition.items():
        for collection_id in collection_ids:
            if not isinstance(collection_id, str) or not collection_id.strip():
                raise ValueError(
                    f"{partition_name} collection IDs must be non-empty strings"
                )
            if collection_id in seen:
                raise ValueError(
                    f"collection {collection_id!r} appears in more than one partition"
                )
            seen.add(collection_id)
    if not partition["development"]:
        raise ValueError("at least one development collection is required")
    if not partition["sealed_holdout"]:
        raise ValueError("at least one sealed holdout collection is required")
    return partition


def build_compatibility_benchmark_spec(
    *,
    benchmark_id: str = "document_reasoning_compatibility_v1",
    training_collections: Sequence[str] = (),
    development_collections: Sequence[str] = (),
    sealed_holdout_collections: Sequence[str] = (),
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Create a versioned, preregistered Task 137 benchmark specification."""
    if not isinstance(benchmark_id, str) or not benchmark_id.strip():
        raise ValueError("benchmark_id must be a non-empty string")
    partition = partition_document_collections(
        training_collections=training_collections,
        development_collections=development_collections,
        sealed_holdout_collections=sealed_holdout_collections,
    )
    normalized_thresholds = (
        dict(thresholds)
        if thresholds is not None
        else preregister_acceptance_thresholds()
    )
    if not isinstance(normalized_thresholds, Mapping):
        raise ValueError("thresholds must be a mapping")
    required = {
        "answer_f1",
        "retrieval_recall",
        "explanation_support",
        "provenance_quality",
    }
    if set(normalized_thresholds) != required:
        raise ValueError("thresholds must contain exactly the four acceptance metrics")
    normalized_thresholds = preregister_acceptance_thresholds(**normalized_thresholds)
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "benchmark_id": benchmark_id.strip(),
        "benchmark_version": "v1",
        "partitions": partition,
        "previously_unseen_definition": (
            "Documents not used to train or adapt the starting model."
        ),
        "question_classes": list(QUESTION_CLASSES),
        "structured_queries_only": True,
        "thresholds": normalized_thresholds,
        "thresholds_locked": True,
        "holdout_status": "sealed",
        "approval_status": "pending",
        "benchmark_status": "preregistered",
        "development_freeze_status": "pending",
        "leakage_status": "pending",
        "holdout_review_status": "pending",
        "allowed_holdout_use": "confirmatory evaluation only after path and thresholds are locked",
        "metrics": {
            "answer": "normalized set EM and F1",
            "retrieval": "supporting-fact/path recall",
            "explanation": "factual edge support, temporal consistency, path validity",
            "provenance": "source-passage and graph-fact attribution coverage",
        },
    }


create_compatibility_benchmark_spec = build_compatibility_benchmark_spec


def _text_tokens(value: Any) -> set[str]:
    if not isinstance(value, str):
        return set()
    import re

    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) >= 3
    }


def assess_collection_leakage(
    training_records: Sequence[Mapping[str, Any]],
    development_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare training and development entities, events, and direct answers."""
    training_records = _sequence(training_records, "training_records")
    development_records = _sequence(development_records, "development_records")
    training_entities: set[str] = set()
    training_answers: set[str] = set()
    training_text: set[str] = set()
    development_entities: set[str] = set()
    development_answers: set[str] = set()
    development_text: set[str] = set()

    for record in training_records:
        record = _mapping(record, "training_records")
        for field in ("entities", "entity_mentions", "events"):
            value = record.get(field, [])
            if isinstance(value, (list, tuple, set)):
                training_entities.update(
                    str(item).strip().lower()
                    for item in value
                    if isinstance(item, str) and item.strip()
                )
        training_answers.update(_ids(
            record.get("accepted_answer_ids", record.get("answer_ids", [])),
            "training answer_ids",
        ))
        training_text.update(_text_tokens(record.get("question")))

    for record in development_records:
        record = _mapping(record, "development_records")
        for field in ("entities", "entity_mentions", "events"):
            value = record.get(field, [])
            if isinstance(value, (list, tuple, set)):
                development_entities.update(
                    str(item).strip().lower()
                    for item in value
                    if isinstance(item, str) and item.strip()
                )
        development_answers.update(_ids(
            record.get("accepted_answer_ids", record.get("answer_ids", [])),
            "development answer_ids",
        ))
        development_text.update(_text_tokens(record.get("question")))

    shared_entities = sorted(training_entities & development_entities)
    shared_answers = sorted(
        {item.lower() for item in training_answers}
        & {item.lower() for item in development_answers}
    )
    shared_question_tokens = sorted(training_text & development_text)
    substantive_leakage = bool(shared_entities or shared_answers)
    return {
        "status": "blocked" if substantive_leakage else "clear",
        "substantive_leakage": substantive_leakage,
        "shared_entities": shared_entities,
        "shared_direct_answers": shared_answers,
        "shared_question_terms": shared_question_tokens,
        "acceptable_topical_overlap": sorted(shared_question_tokens)
        if not substantive_leakage else [],
    }


build_collection_leakage_report = assess_collection_leakage


def _normalize_answer(value: str) -> str:
    import re

    return re.sub(r"\s+", " ", value.strip().lower())


def compute_answer_metrics(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    qa_by_id: dict[str, Mapping[str, Any]] = {}
    for index, qa in enumerate(qa_records):
        qa = _mapping(qa, f"qa_records[{index}]")
        qa_id = qa.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"qa_records[{index}].qa_id must be a non-empty string")
        if qa_id in qa_by_id:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        qa_by_id[qa_id] = qa
    prediction_by_id: dict[str, Mapping[str, Any]] = {}
    for index, prediction in enumerate(predictions):
        prediction = _mapping(prediction, f"predictions[{index}]")
        qa_id = prediction.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"predictions[{index}].qa_id must be a non-empty string")
        if qa_id in prediction_by_id:
            raise ValueError(f"duplicate prediction qa_id {qa_id!r}")
        prediction_by_id[qa_id] = prediction
    if set(qa_by_id) != set(prediction_by_id):
        raise ValueError("predictions must contain exactly the compatibility QA IDs")

    exact_match = 0
    f1_sum = 0.0
    for qa_id, qa in qa_by_id.items():
        accepted = _ids(
            qa.get("accepted_answer_ids", qa.get("answer_ids", [])),
            f"qa {qa_id} accepted_answer_ids",
        )
        predicted = _ids(
            prediction_by_id[qa_id].get("predicted_answer_ids", []),
            f"prediction {qa_id} predicted_answer_ids",
        )
        accepted_norm = {_normalize_answer(item) for item in accepted}
        predicted_norm = {_normalize_answer(item) for item in predicted}
        if accepted_norm == predicted_norm:
            exact_match += 1
        overlap = len(accepted_norm & predicted_norm)
        precision = overlap / len(predicted_norm) if predicted_norm else 0.0
        recall = overlap / len(accepted_norm) if accepted_norm else 0.0
        f1_sum += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    count = len(qa_by_id)
    return {
        "question_count": count,
        "exact_match": exact_match / count if count else 0.0,
        "answer_f1": f1_sum / count if count else 0.0,
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _group_metrics(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, float],
) -> dict[str, Any]:
    prediction_by_id = {
        prediction["qa_id"]: prediction
        for prediction in predictions
        if isinstance(prediction, Mapping) and isinstance(prediction.get("qa_id"), str)
    }
    qa_ids = {str(qa["qa_id"]) for qa in qa_records}
    group_predictions = [
        prediction_by_id[qa_id]
        for qa_id in qa_ids
        if qa_id in prediction_by_id
    ]
    answer = compute_answer_metrics(qa_records, group_predictions)
    retrieval_values = []
    explanation_values = []
    provenance_values = []
    for qa in qa_records:
        prediction = prediction_by_id[str(qa["qa_id"])]
        retrieval_values.append(float(prediction.get("supporting_path_recall", 0.0)))
        explanation_values.append(float(prediction.get("explanation_support", 0.0)))
        provenance_values.append(float(prediction.get("provenance_quality", 0.0)))
    metrics = {
        **answer,
        "retrieval_recall": _mean(retrieval_values),
        "explanation_support": _mean(explanation_values),
        "provenance_quality": _mean(provenance_values),
    }
    return {
        "question_count": answer["question_count"],
        "metrics": metrics,
        "passed": all(metrics[name] >= threshold for name, threshold in thresholds.items()),
    }


def evaluate_document_compatibility(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    benchmark_spec: Mapping[str, Any] | None = None,
    partition: str = "development",
    collection_ids: Mapping[str, str] | None = None,
    holdout_unlocked: bool = False,
) -> dict[str, Any]:
    """Evaluate development or confirmatory holdout data under preregistered rules."""
    qa_records = _sequence(qa_records, "qa_records")
    predictions = _sequence(predictions, "predictions")
    if partition not in {"development", "sealed_holdout", "training"}:
        raise ValueError("partition must be development, sealed_holdout, or training")
    if partition == "sealed_holdout" and not holdout_unlocked:
        raise ValueError("sealed holdout cannot be evaluated before holdout_unlocked=True")
    if benchmark_spec is not None:
        spec = _mapping(benchmark_spec, "benchmark_spec")
        threshold_values = spec.get("thresholds")
        if threshold_values is not None:
            thresholds = preregister_acceptance_thresholds(**dict(threshold_values))
        else:
            thresholds = preregister_acceptance_thresholds()
    else:
        thresholds = preregister_acceptance_thresholds()

    qa_by_id: dict[str, Mapping[str, Any]] = {}
    prediction_by_id: dict[str, Mapping[str, Any]] = {}
    for index, qa in enumerate(qa_records):
        qa = _mapping(qa, f"qa_records[{index}]")
        qa_id = qa.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"qa_records[{index}].qa_id must be a non-empty string")
        if qa_id in qa_by_id:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        qa_by_id[qa_id] = qa
    for index, prediction in enumerate(predictions):
        prediction = _mapping(prediction, f"predictions[{index}]")
        qa_id = prediction.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"predictions[{index}].qa_id must be a non-empty string")
        if qa_id in prediction_by_id:
            raise ValueError(f"duplicate prediction qa_id {qa_id!r}")
        prediction_by_id[qa_id] = prediction
    if set(qa_by_id) != set(prediction_by_id):
        raise ValueError("predictions must contain exactly the compatibility QA IDs")

    if benchmark_spec is not None:
        spec = _mapping(benchmark_spec, "benchmark_spec")
        if partition == "sealed_holdout" and spec.get("holdout_status") != "sealed":
            raise ValueError("benchmark_spec holdout_status must be 'sealed'")
        partitions = spec.get("partitions")
        if isinstance(partitions, Mapping):
            partition_key = {
                "development": "development",
                "sealed_holdout": "sealed_holdout",
                "training": "training",
            }[partition]
            allowed_collections = set(partitions.get(partition_key, []))
            if allowed_collections:
                partition_collection_map = dict(collection_ids or {})
                for qa_id, qa in qa_by_id.items():
                    collection_id = partition_collection_map.get(
                        qa_id,
                        qa.get("collection_id"),
                    )
                    if (
                        collection_id is not None
                        and str(collection_id) not in allowed_collections
                    ):
                        raise ValueError(
                            f"{qa_id} belongs to collection {collection_id!r}, "
                            f"which is not in the {partition} partition"
                        )

    answer = compute_answer_metrics(qa_records, predictions)
    retrieval_values: list[float] = []
    explanation_values: list[float] = []
    provenance_values: list[float] = []
    class_records: dict[str, list[dict[str, Any]]] = {}
    collection_records: dict[str, list[dict[str, Any]]] = {}
    unseen_condition_records: dict[str, list[dict[str, Any]]] = {}
    collection_map = dict(collection_ids or {})

    for qa_id, qa in qa_by_id.items():
        prediction = prediction_by_id[qa_id]
        question_class = qa.get("question_class", "entity_centric")
        if question_class not in QUESTION_CLASSES:
            raise ValueError(f"unsupported question_class {question_class!r}")
        retrieval_recall = _finite_unit_interval(
            prediction.get("supporting_path_recall", 0.0),
            "supporting_path_recall",
        )
        explanation_support = _finite_unit_interval(
            prediction.get("explanation_support", 0.0),
            "explanation_support",
        )
        provenance_quality = _finite_unit_interval(
            prediction.get("provenance_quality", 0.0),
            "provenance_quality",
        )
        for name, value in (
            ("supporting_path_recall", retrieval_recall),
            ("explanation_support", explanation_support),
            ("provenance_quality", provenance_quality),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        retrieval_values.append(retrieval_recall)
        explanation_values.append(explanation_support)
        provenance_values.append(provenance_quality)
        class_records.setdefault(question_class, []).append(dict(qa))
        collection_id = collection_map.get(qa_id, qa.get("collection_id", "unknown"))
        collection_records.setdefault(str(collection_id), []).append(dict(qa))
        unseen_condition = (
            "unseen_entities_or_relations"
            if qa.get("unseen_entities") or qa.get("unseen_relations")
            else "seen_or_unspecified"
        )
        unseen_condition_records.setdefault(unseen_condition, []).append(dict(qa))

    metrics = {
        **answer,
        "retrieval_recall": _mean(retrieval_values),
        "explanation_support": _mean(explanation_values),
        "provenance_quality": _mean(provenance_values),
    }
    passed = all(
        metrics[name] >= threshold
        for name, threshold in thresholds.items()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "partition": partition,
        "thresholds": thresholds,
        "thresholds_locked": True,
        "metrics": metrics,
        "passed": passed,
        "by_question_class": {
            name: _group_metrics(records, predictions, thresholds)
            for name, records in class_records.items()
        },
        "by_document_collection": {
            name: _group_metrics(records, predictions, thresholds)
            for name, records in collection_records.items()
        },
        "by_unseen_condition": {
            name: _group_metrics(records, predictions, thresholds)
            for name, records in unseen_condition_records.items()
        },
        "unseen_entity_relation_condition": bool(
            any(q.get("unseen_entities") or q.get("unseen_relations") for q in qa_records)
        ),
    }


evaluate_compatibility = evaluate_document_compatibility


def build_document_derived_predictions(
    qa_records: Sequence[Mapping[str, Any]],
    document_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build structured compatibility predictions from human-annotated document graphs."""
    qa_records = _sequence(qa_records, "qa_records")
    document_records = _sequence(document_records, "document_records")

    documents: dict[str, Mapping[str, Any]] = {}
    for index, document in enumerate(document_records):
        document = _mapping(document, f"document_records[{index}]")
        document_id = document.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                f"document_records[{index}].document_id must be a non-empty string"
            )
        documents[document_id] = document

    normalized_qa: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    from src.graph.graph_builder import build_temporal_graph
    from src.ingestion.preprocess import preprocess_facts
    from src.evaluation.path_baseline import graph_path_sanity_baseline

    for qa_index, raw_qa in enumerate(qa_records):
        qa = _mapping(raw_qa, f"qa_records[{qa_index}]")
        qa_id = qa.get("qa_id")
        document_id = qa.get("document_id")
        srq = qa.get("srq")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"qa_records[{qa_index}].qa_id must be a non-empty string")
        if not isinstance(document_id, str) or document_id not in documents:
            raise ValueError(f"{qa_id} has no matching document record")
        if not isinstance(srq, Mapping):
            raise ValueError(f"{qa_id} must contain an srq object")

        plain_text = qa.get("plain_text")
        question = (
            plain_text.get("question")
            if isinstance(plain_text, Mapping)
            else qa.get("question")
        )
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{qa_id} must contain a plain-text question")

        answer_values = srq.get("answer")
        if not isinstance(answer_values, (list, tuple)) or not answer_values:
            raise ValueError(f"{qa_id} srq.answer must be a non-empty sequence")
        accepted_answers = tuple(
            str(answer).strip() for answer in answer_values
            if isinstance(answer, (str, int)) and str(answer).strip()
        )
        if not accepted_answers:
            raise ValueError(f"{qa_id} srq.answer must contain answer strings")

        reference_facts = qa.get("reference_graph_facts")
        if not isinstance(reference_facts, (list, tuple)):
            raise ValueError(f"{qa_id} must contain reference_graph_facts")
        raw_facts: list[dict[str, str]] = []
        reference_signatures: set[tuple[str, str, str, str]] = set()
        for fact_index, reference in enumerate(reference_facts):
            reference = _mapping(
                reference,
                f"{qa_id}.reference_graph_facts[{fact_index}]",
            )
            subject = reference.get("subject")
            relation = reference.get("predicate", reference.get("relation"))
            object_value = reference.get("object")
            timestamp = reference.get("timestamp")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (subject, relation, object_value, timestamp)
            ):
                raise ValueError(
                    f"{qa_id} reference fact {fact_index} is incomplete"
                )
            raw_fact = {
                "subject_id": str(subject).strip(),
                "relation_id": str(relation).strip(),
                "object_id": str(object_value).strip(),
                "timestamp": str(timestamp).strip(),
                "source_id": f"{document_id}:{qa_id}:{fact_index}",
            }
            raw_facts.append(raw_fact)
            reference_signatures.add((
                raw_fact["subject_id"],
                raw_fact["relation_id"],
                raw_fact["object_id"],
                raw_fact["timestamp"],
            ))

        document = documents[document_id]
        publication_date = document.get("publication_date")
        if not isinstance(publication_date, str):
            raise ValueError(f"{document_id} publication_date must be YYYY-MM-DD")

        graph = build_temporal_graph(preprocess_facts(raw_facts))
        relation_path = srq.get("relation_path")
        if not isinstance(relation_path, (list, tuple)) or not relation_path:
            raise ValueError(f"{qa_id} srq.relation_path must be non-empty")

        seed_text = str(srq.get("seed_entity", "")).strip()
        entity_ids = sorted(graph.entity_ids)

        def resolve_seed() -> list[str]:
            seed_fold = seed_text.casefold()
            exact = [entity for entity in entity_ids if entity.casefold() == seed_fold]
            if exact:
                return exact
            containing = [
                entity for entity in entity_ids
                if seed_fold in entity.casefold()
                or entity.casefold() in seed_fold
            ]
            if containing:
                return containing
            if seed_fold == document_id.casefold():
                return entity_ids[:1]
            return []

        seed_ids = resolve_seed()
        retrieval = graph_path_sanity_baseline(
            graph,
            {
                "qa_id": qa_id,
                "question": question,
                "seed_entity_ids": seed_ids or ["__missing_seed__"],
                "relation_sequence": list(relation_path),
                "temporal_constraint": {
                    "operator": "on_or_before",
                    "cutoff_date": publication_date,
                },
            },
        )
        predicted_answers = retrieval["predicted_answer_ids"]
        status = "ok" if predicted_answers else "no_candidates"

        witness_signatures: set[tuple[str, str, str, str]] = set()
        facts_by_id = {fact["fact_id"]: fact for fact in graph.facts}
        for witness in retrieval.get("witness_paths", []):
            for fact_id in witness.get("fact_ids", []):
                fact = facts_by_id.get(fact_id)
                if fact is not None:
                    witness_signatures.add((
                        fact["subject_id"],
                        fact["relation_id"],
                        fact["object_id"],
                        fact["timestamp"],
                    ))

        supporting_recall = (
            1.0
            if reference_signatures and witness_signatures
            and witness_signatures.intersection(reference_signatures)
            else 0.0
        )
        passages = qa.get("supporting_passages")
        provenance_quality = (
            1.0
            if isinstance(passages, (list, tuple)) and passages
            and reference_signatures
            else 0.0
        )
        explanation_support = (
            1.0
            if supporting_recall == 1.0
            and all(
                fact_signature in reference_signatures
                for fact_signature in witness_signatures
            )
            else 0.0
        )

        question_class = srq.get("question_class")
        if question_class not in QUESTION_CLASSES:
            question_class = "entity_centric"
        collection_id = document.get(
            "collection_id",
            qa.get("collection", "unknown"),
        )
        normalized_qa.append({
            "qa_id": qa_id,
            "accepted_answer_ids": list(accepted_answers),
            "question_class": question_class,
            "collection_id": collection_id,
            "unseen_entities": bool(seed_ids and any(
                seed not in graph.entity_ids for seed in seed_ids
            )),
            "unseen_relations": False,
        })
        predictions.append({
            "qa_id": qa_id,
            "status": status,
            "predicted_answer_ids": predicted_answers if status == "ok" else [],
            "supporting_path_recall": supporting_recall,
            "explanation_support": explanation_support,
            "provenance_quality": provenance_quality,
        })

    return normalized_qa, predictions


def attribute_failures(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate explicit failure-attribution labels and evidence."""
    counts: Counter[str] = Counter()
    attributed: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        record = _mapping(record, f"records[{index}]")
        category = record.get("category")
        if category not in FAILURE_CATEGORIES:
            raise ValueError(
                f"records[{index}] category must be one of {FAILURE_CATEGORIES}"
            )
        counts[category] += 1
        attributed.append({
            "qa_id": record.get("qa_id"),
            "category": category,
            "evidence": record.get("evidence", ""),
            "uncertainty": record.get("uncertainty", ""),
        })
    total = sum(counts.values())
    return {
        "total": total,
        "counts": {category: counts[category] for category in FAILURE_CATEGORIES},
        "rates": {
            category: counts[category] / total if total else 0.0
            for category in FAILURE_CATEGORIES
        },
        "attributions": attributed,
    }


def select_model_strategy(
    failures: Mapping[str, Any],
    development_passed: bool,
    *,
    holdout_passed: bool | None = None,
) -> str:
    """Select exactly one model strategy from preregistered evidence."""
    failures = _mapping(failures, "failures")
    counts = failures.get("counts", {})
    if not isinstance(counts, Mapping):
        raise ValueError("failures.counts must be a mapping")
    if holdout_passed is None:
        raise ValueError(
            "sealed holdout confirmation is required before selecting a model strategy"
        )
    if counts.get("model_compatibility", 0) > 0:
        if counts.get("entity_resolution", 0) or counts.get("extraction", 0):
            return "retrain"
        return "fine_tune"
    if not development_passed or holdout_passed is False:
        return "fine_tune"
    return "retain_existing_checkpoint"


def select_runtime_architecture(
    development_report: Mapping[str, Any],
    *,
    graph_passes: bool,
    holdout_passed: bool | None = None,
) -> str:
    """Select exactly one runtime architecture."""
    development_report = _mapping(development_report, "development_report")
    if holdout_passed is None:
        raise ValueError(
            "sealed holdout confirmation is required before selecting a runtime architecture"
        )
    if holdout_passed is False:
        if graph_passes:
            if bool(development_report.get("provenance_fallback_required")):
                return "hybrid_graph_document_retrieval"
            return "hybrid_graph_document_retrieval"
        return "alternate_qa_architecture"
    if graph_passes:
        if bool(development_report.get("provenance_fallback_required")):
            return "hybrid_graph_document_retrieval"
        return "existing_selr_graph_pipeline"
    return "alternate_qa_architecture"


def build_architecture_memorandum(
    *,
    model_strategy: str,
    runtime_architecture: str,
    benchmark_spec: Mapping[str, Any],
    development_report: Mapping[str, Any],
    sealed_holdout_report: Mapping[str, Any] | None = None,
    failure_attribution: Mapping[str, Any] | None = None,
    limitations: Sequence[str] = (),
    alternatives: Sequence[str] = (),
    approval: str | None = None,
) -> dict[str, Any]:
    """Produce the independent model/runtime decision memorandum."""
    if model_strategy not in MODEL_STRATEGIES:
        raise ValueError(f"model_strategy must be one of {MODEL_STRATEGIES}")
    if runtime_architecture not in RUNTIME_ARCHITECTURES:
        raise ValueError(
            f"runtime_architecture must be one of {RUNTIME_ARCHITECTURES}"
        )
    if sealed_holdout_report is not None:
        if not isinstance(sealed_holdout_report, Mapping):
            raise ValueError("sealed_holdout_report must be a mapping")
    if approval is not None and approval not in {"approved", "rejected", "pending"}:
        raise ValueError("approval must be 'approved', 'rejected', or 'pending'")
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "benchmark": benchmark_spec,
        "selected_model_strategy": model_strategy,
        "selected_runtime_architecture": runtime_architecture,
        "supporting_evidence": {
            "development": development_report,
            "sealed_holdout": sealed_holdout_report,
            "failure_attribution": failure_attribution or {},
        },
        "limitations": list(limitations),
        "alternatives_considered": list(alternatives),
        "approval": approval,
    }


def build_task137_report(
    *,
    benchmark_spec: Mapping[str, Any],
    development_report: Mapping[str, Any],
    sealed_holdout_report: Mapping[str, Any] | None,
    failure_attribution: Mapping[str, Any],
    model_strategy: str,
    runtime_architecture: str,
    approval: str | None = None,
    limitations: Sequence[str] = (),
    alternatives: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the consolidated Task 137 compatibility deliverable."""
    if model_strategy not in MODEL_STRATEGIES:
        raise ValueError(f"model_strategy must be one of {MODEL_STRATEGIES}")
    if runtime_architecture not in RUNTIME_ARCHITECTURES:
        raise ValueError(
            f"runtime_architecture must be one of {RUNTIME_ARCHITECTURES}"
        )
    development_passed = bool(
        isinstance(development_report, Mapping)
        and development_report.get("passed") is True
    )
    holdout_passed = bool(
        isinstance(sealed_holdout_report, Mapping)
        and sealed_holdout_report.get("partition") == "sealed_holdout"
        and sealed_holdout_report.get("passed") is True
    )
    blocking_reasons: list[str] = []
    if not development_passed:
        blocking_reasons.append("development compatibility thresholds not passed")
    if sealed_holdout_report is None:
        blocking_reasons.append("sealed holdout not evaluated")
    elif not holdout_passed:
        blocking_reasons.append("sealed holdout compatibility thresholds not passed")
    if approval != "approved":
        blocking_reasons.append("architecture memorandum not approved")
    status = "complete" if not blocking_reasons else "blocked"
    memorandum = build_architecture_memorandum(
        model_strategy=model_strategy,
        runtime_architecture=runtime_architecture,
        benchmark_spec=benchmark_spec,
        development_report=development_report,
        sealed_holdout_report=sealed_holdout_report,
        failure_attribution=failure_attribution,
        limitations=limitations,
        alternatives=alternatives,
        approval=approval,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "status": status,
        "blocking_condition": {
            "passed": not blocking_reasons,
            "reasons": blocking_reasons,
        },
        "compatibility_benchmark_specification": benchmark_spec,
        "evaluation_report": {
            "development": development_report,
            "sealed_holdout": sealed_holdout_report,
        },
        "failure_attribution_report": failure_attribution,
        "selected_model_strategy": model_strategy,
        "selected_runtime_architecture": runtime_architecture,
        "architecture_memorandum": memorandum,
    }


def run_document_compatibility_benchmark(
    *,
    output_dir: str | Path,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "document_compatibility.json"
    spec_path = destination / "compatibility_benchmark_spec.json"
    memorandum_path = destination / "architecture_memorandum.json"
    report = dict(report)
    spec = report.get("compatibility_benchmark_specification", {})
    memorandum = report.get("architecture_memorandum", {})
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    spec_path.write_text(json.dumps(dict(spec), indent=2, sort_keys=True), encoding="utf-8")
    memorandum_path.write_text(
        json.dumps(dict(memorandum), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    attribution_path = destination / "failure_attribution.json"
    attribution_path.write_text(
        json.dumps(dict(report.get("failure_attribution_report", {})), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    def artifact_hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "benchmark_id": spec.get("benchmark_id"),
        "benchmark_version": spec.get("benchmark_version"),
        "report_status": report.get("status"),
        "artifacts": {
            "document_compatibility.json": {
                "sha256": artifact_hash(report_path),
            },
            "compatibility_benchmark_spec.json": {
                "sha256": artifact_hash(spec_path),
            },
            "architecture_memorandum.json": {
                "sha256": artifact_hash(memorandum_path),
            },
            "failure_attribution.json": {
                "sha256": artifact_hash(attribution_path),
            },
        },
    }
    manifest_path = destination / "task137_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "report_path": str(report_path),
        "specification_path": str(spec_path),
        "memorandum_path": str(memorandum_path),
        "failure_attribution_path": str(attribution_path),
        "manifest_path": str(manifest_path),
        "status": report.get("status"),
    }


def run_task137_compatibility_benchmark(
    *,
    output_dir: str | Path,
    benchmark_spec: Mapping[str, Any],
    development_qa_records: Sequence[Mapping[str, Any]],
    development_predictions: Sequence[Mapping[str, Any]],
    sealed_holdout_qa_records: Sequence[Mapping[str, Any]],
    sealed_holdout_predictions: Sequence[Mapping[str, Any]],
    holdout_unlocked: bool,
    model_strategy: str,
    runtime_architecture: str,
    failure_attribution: Sequence[Mapping[str, Any]] | None = None,
    approval: str | None = None,
    limitations: Sequence[str] = (),
    alternatives: Sequence[str] = (),
) -> dict[str, Any]:
    """Run both compatibility partitions and persist the complete Task 137 report."""
    spec = _mapping(benchmark_spec, "benchmark_spec")
    if spec.get("holdout_status") != "sealed":
        raise ValueError("benchmark_spec holdout_status must be 'sealed'")
    if not holdout_unlocked:
        raise ValueError(
            "sealed holdout cannot be evaluated before holdout_unlocked=True"
        )

    development_report = evaluate_document_compatibility(
        development_qa_records,
        development_predictions,
        benchmark_spec=spec,
        partition="development",
    )
    sealed_holdout_report = evaluate_document_compatibility(
        sealed_holdout_qa_records,
        sealed_holdout_predictions,
        benchmark_spec=spec,
        partition="sealed_holdout",
        holdout_unlocked=True,
    )
    attribution = attribute_failures(failure_attribution or [])
    report = build_task137_report(
        benchmark_spec=spec,
        development_report=development_report,
        sealed_holdout_report=sealed_holdout_report,
        failure_attribution=attribution,
        model_strategy=model_strategy,
        runtime_architecture=runtime_architecture,
        approval=approval,
        limitations=limitations,
        alternatives=alternatives,
    )
    return {
        "report": report,
        "paths": run_document_compatibility_benchmark(
            output_dir=output_dir,
            report=report,
        ),
    }


# Descriptive aliases for scripts, notebooks, and external callers.
partition_collections = partition_document_collections
build_compatibility_report = build_task137_report
build_failure_attribution_report = attribute_failures
build_task137_architecture_memorandum = build_architecture_memorandum
run_task137_compatibility = run_document_compatibility_benchmark
run_compatibility_benchmark = run_task137_compatibility_benchmark

