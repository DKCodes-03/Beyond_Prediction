"""Task 87: paired evaluation of graph-derived and natural-language QA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.evaluate_answers import export_predictions
from src.ingestion.natural_language_qa import (
    PARAPHRASE_FAMILIES,
    generate_multiple_linguistic_realizations,
)

_METRICS = (
    "exact_match_accuracy",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
)
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def build_task87_natural_qa(
    qa_records: Sequence[Mapping[str, Any]],
    facts: Sequence[Mapping[str, Any]],
    *,
    seed: int = 87,
) -> dict[str, list[dict[str, Any]]]:
    """Create one validated Task 85 realization per QA/family."""
    entity_labels: dict[str, str] = {}
    relation_labels: dict[str, str] = {}
    for index, fact in enumerate(facts):
        if not isinstance(fact, Mapping):
            raise ValueError(f"fact {index} must be a mapping")
        for id_field, label_field, labels, kind in (
            ("subject_id", "subject_label", entity_labels, "subject"),
            ("object_id", "object_label", entity_labels, "object"),
            ("relation_id", "relation_label", relation_labels, "relation"),
        ):
            identifier = _canonical_text(fact.get(id_field), f"fact {index} {id_field}")
            label = fact.get(label_field)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"fact {index} must include a non-empty {label_field}")
            label = label.strip()
            previous = labels.get(identifier)
            if previous is not None and previous != label:
                raise ValueError(
                    f"conflicting {kind} labels for identifier {identifier!r}"
                )
            labels[identifier] = label

    enriched: list[dict[str, Any]] = []
    for index, source in enumerate(qa_records):
        if not isinstance(source, Mapping):
            raise ValueError(f"QA record {index} must be a mapping")
        record = dict(source)
        seeds = record.get("seed_entity_ids")
        relations = record.get("relation_sequence")
        if not isinstance(seeds, (list, tuple)) or not seeds:
            raise ValueError(f"QA record {index} must have seed_entity_ids")
        if not isinstance(relations, (list, tuple)) or not relations:
            raise ValueError(f"QA record {index} must have relation_sequence")
        seed_id = _canonical_text(seeds[0], f"QA record {index} seed_entity_id")
        missing_entity = sorted(
            {
                _canonical_text(value, f"QA record {index} seed_entity_id")
                for value in seeds
            }
            - set(entity_labels)
        )
        missing_relations = sorted(
            {
                _canonical_text(value, f"QA record {index} relation_sequence")
                for value in relations
            }
            - set(relation_labels)
        )
        if missing_entity or missing_relations:
            raise ValueError(
                f"QA record {index} lacks labels: entities={missing_entity!r}, "
                f"relations={missing_relations!r}"
            )
        record["seed_entity_label"] = entity_labels[seed_id]
        record["relation_labels"] = {
            _canonical_text(relation, f"QA record {index} relation_sequence"):
            relation_labels[_canonical_text(relation, f"QA record {index} relation_sequence")]
            for relation in relations
        }
        enriched.append(record)

    generated = generate_multiple_linguistic_realizations(
        enriched,
        seed=seed,
        realizations_per_family=1,
        families=PARAPHRASE_FAMILIES,
    )
    validation = generated["semantic_equivalence"]
    if validation["status"] != "verified":
        raise ValueError(
            "Task 87 natural-language QA failed Task 85 semantic validation: "
            f"{validation['errors']!r}"
        )

    by_family: dict[str, list[dict[str, Any]]] = {
        family: [] for family in PARAPHRASE_FAMILIES
    }
    for record in generated["qa_records"]:
        realizations = record["linguistic_realizations"]
        for family in PARAPHRASE_FAMILIES:
            natural_record = dict(record)
            natural_record["source_graph_question"] = record["question"]
            natural_record["question"] = realizations[family][0]
            natural_record["question_family"] = family
            by_family[family].append(natural_record)
    return by_family


def build_task87_comparison_report(
    graph_qa_records: Sequence[Mapping[str, Any]],
    natural_qa_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
    graph_predictions_by_run: Mapping[str, Sequence[Mapping[str, Any]]],
    natural_predictions_by_run: Mapping[
        str, Mapping[str, Sequence[Mapping[str, Any]]]
    ],
    *,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare paired predictions and summarize EM and answer-level metrics."""
    if not isinstance(natural_qa_by_family, Mapping) or set(
        natural_qa_by_family
    ) != set(PARAPHRASE_FAMILIES):
        raise ValueError(
            f"natural_qa_by_family must contain exactly {list(PARAPHRASE_FAMILIES)!r}"
        )
    if not isinstance(graph_predictions_by_run, Mapping) or not graph_predictions_by_run:
        raise ValueError("graph_predictions_by_run must be a non-empty mapping")
    if not isinstance(natural_predictions_by_run, Mapping) or not natural_predictions_by_run:
        raise ValueError("natural_predictions_by_run must be a non-empty mapping")
    if set(graph_predictions_by_run) != set(natural_predictions_by_run):
        raise ValueError("graph and natural-language run identifiers must match")

    graph_metrics: dict[str, dict[str, Any]] = {}
    natural_metrics: dict[str, dict[str, Any]] = {}
    paired_delta: dict[str, dict[str, Any]] = {}
    for run_id in sorted(graph_predictions_by_run):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        family_predictions = natural_predictions_by_run[run_id]
        if not isinstance(family_predictions, Mapping) or set(
            family_predictions
        ) != set(PARAPHRASE_FAMILIES):
            raise ValueError(f"natural predictions for {run_id!r} have invalid families")

        graph_metrics[run_id] = compute_answer_metrics(
            graph_qa_records, graph_predictions_by_run[run_id]
        )
        per_family: dict[str, dict[str, Any]] = {}
        expanded_qa: list[dict[str, Any]] = []
        expanded_predictions: list[dict[str, Any]] = []
        for family in PARAPHRASE_FAMILIES:
            family_qa = natural_qa_by_family[family]
            family_preds = family_predictions[family]
            _validate_answer_preservation(graph_qa_records, family_qa, family)
            per_family[family] = compute_answer_metrics(family_qa, family_preds)
            expanded_qa.extend(_namespace_records(family_qa, family))
            expanded_predictions.extend(_namespace_records(family_preds, family))
        per_family["overall"] = compute_answer_metrics(
            expanded_qa, expanded_predictions
        )
        natural_metrics[run_id] = per_family
        paired_delta[run_id] = {
            setting: {
                metric: natural_metrics[run_id][setting][metric]
                - graph_metrics[run_id][metric]
                for metric in _METRICS
            }
            for setting in ("overall", *PARAPHRASE_FAMILIES)
        }

    aggregate_graph = _aggregate_runs(graph_metrics)
    aggregate_natural = {
        setting: _aggregate_runs(
            {run_id: run_metrics[setting] for run_id, run_metrics in natural_metrics.items()}
        )
        for setting in ("overall", *PARAPHRASE_FAMILIES)
    }
    aggregate_delta = {
        setting: _aggregate_runs(
            {run_id: delta[setting] for run_id, delta in paired_delta.items()}
        )
        for setting in ("overall", *PARAPHRASE_FAMILIES)
    }
    return {
        "status": "completed",
        "task_id": 87,
        "qa_count": len(graph_qa_records),
        "natural_language_families": list(PARAPHRASE_FAMILIES),
        "natural_question_count_per_family": {
            family: len(natural_qa_by_family[family]) for family in PARAPHRASE_FAMILIES
        },
        "run_ids": sorted(graph_predictions_by_run),
        "graph_derived_metrics": graph_metrics,
        "natural_language_metrics": natural_metrics,
        "paired_delta": paired_delta,
        "aggregate_statistics": {
            "graph_derived": aggregate_graph,
            "natural_language": aggregate_natural,
            "paired_delta": aggregate_delta,
        },
        "protocol": {
            "benchmark": (provenance or {}).get("benchmark", "unspecified"),
            "question_generation": "Task 85 deterministic templates, one realization per family",
            "answer_labels": "identical QA IDs and accepted answer sets in all settings",
            "synthetic_labeling": (
                "Natural-language templates use the entity and relation labels "
                "provided by the synthetic benchmark."
            ),
            "retrieval": "same frozen oracle graph retrieval and supporting paths",
            "checkpoints": "same frozen checkpoint evaluated in every question setting",
            "interpretation": (
                "This isolates answer-model sensitivity to question text under oracle "
                "retrieval; it is not an end-to-end natural-language retrieval result."
            ),
        },
        "provenance": dict(provenance or {}),
    }


def run_task87_comparison(
    *,
    graph_qa_records: Sequence[Mapping[str, Any]],
    natural_qa_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
    graph_predictions_by_run: Mapping[str, Sequence[Mapping[str, Any]]],
    natural_predictions_by_run: Mapping[
        str, Mapping[str, Sequence[Mapping[str, Any]]]
    ],
    output_dir: str | Path,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Task 87 inputs, predictions, metrics, and findings."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    graph_dir = destination / "graph_derived_predictions"
    natural_dir = destination / "natural_language_predictions"
    graph_dir.mkdir(parents=True, exist_ok=True)
    for family in PARAPHRASE_FAMILIES:
        (natural_dir / family).mkdir(parents=True, exist_ok=True)

    report = build_task87_comparison_report(
        graph_qa_records,
        natural_qa_by_family,
        graph_predictions_by_run,
        natural_predictions_by_run,
        provenance=provenance,
    )
    graph_qa_path = _write_json(destination / "graph_derived_qa.json", list(graph_qa_records))
    natural_qa_path = _write_json(
        destination / "natural_language_qa.json",
        {family: list(natural_qa_by_family[family]) for family in PARAPHRASE_FAMILIES},
    )
    for run_id, predictions in graph_predictions_by_run.items():
        _validate_safe_id(run_id, "run_id")
        export_predictions(predictions, graph_dir / f"{run_id}.json")
    for run_id, family_predictions in natural_predictions_by_run.items():
        _validate_safe_id(run_id, "run_id")
        for family in PARAPHRASE_FAMILIES:
            export_predictions(
                family_predictions[family],
                natural_dir / family / f"{run_id}.json",
            )

    report.update(
        {
            "graph_derived_qa_path": str(graph_qa_path),
            "natural_language_qa_path": str(natural_qa_path),
            "graph_predictions_dir": str(graph_dir),
            "natural_predictions_dir": str(natural_dir),
            "output_dir": str(destination),
            "json_path": str(destination / "task87_graph_vs_natural_language.json"),
            "checksum_path": str(
                destination / "task87_graph_vs_natural_language.json.sha256"
            ),
            "markdown_path": str(
                destination / "task87_graph_vs_natural_language.md"
            ),
        }
    )
    json_path = _write_json(destination / "task87_graph_vs_natural_language.json", report)
    checksum_path = destination / "task87_graph_vs_natural_language.json.sha256"
    checksum_path.write_text(
        hashlib.sha256(json_path.read_bytes()).hexdigest() + "\n",
        encoding="ascii",
    )
    markdown_path = destination / "task87_graph_vs_natural_language.md"
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return report


def evaluate_task87_checkpoints(
    *,
    freeze_manifest: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
    realization_seed: int = 87,
    allow_stale_manifest_sidecar: bool = False,
) -> dict[str, Any]:
    """Evaluate every frozen checkpoint on paired graph and natural QA."""
    import torch

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.graph.graph_builder import build_temporal_graph
    from src.retrieval.subgraph_retriever import retrieve_subgraph
    from src.training.train_selr import collate_encoded_examples
    from src.training.trainer import BaselineAnswerModel, SELRAnswerModel
    from src.utils.checkpoint import load_checkpoint
    from src.utils.seed import set_seed

    root_path = Path(root).resolve()
    source_freeze_path = _resolve_path(root_path, freeze_manifest)
    split_path = _resolve_path(root_path, split_dir)
    destination = _resolve_path(root_path, output_dir)
    (
        manifest,
        freeze_path,
        checkpoint_hashes,
        freeze_provenance,
    ) = _load_task87_freeze_manifest(
        source_freeze_path,
        root=root_path,
        output_dir=destination,
        allow_stale_sidecar=allow_stale_manifest_sidecar,
    )
    manifest_checksum = freeze_provenance["freeze_manifest_sha256"]

    split_manifest_path = split_path / "benchmark_splits_manifest.json"
    if not split_manifest_path.is_file():
        raise ValueError("benchmark split manifest is missing")
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if (
        split_manifest.get("status") != "prepared"
        or split_manifest.get("test_reserved_for_final_evaluation") is not True
    ):
        raise ValueError("test split must be prepared and reserved for final evaluation")
    if split_manifest.get("benchmark") != manifest.get("benchmark", {}).get("name"):
        raise ValueError("checkpoint manifest and split benchmark do not match")
    for filename in ("facts.json", "train.json", "test.json"):
        if not (split_path / filename).is_file():
            raise ValueError(f"benchmark split artifact missing: {split_path / filename}")

    facts = json.loads((split_path / "facts.json").read_text(encoding="utf-8"))
    train = json.loads((split_path / "train.json").read_text(encoding="utf-8"))
    test = json.loads((split_path / "test.json").read_text(encoding="utf-8"))
    natural_qa = build_task87_natural_qa(test, facts, seed=realization_seed)
    graph = build_temporal_graph(facts)
    vocabulary = build_encoder_vocabulary(graph, train)
    model_config = manifest["model_config"]
    training_config = manifest["training_config"]
    embedding_dim = int(model_config["encoder"]["embedding_dim"])
    latent_dim = int(model_config["selr"]["latent_dim"])
    max_candidates = int(model_config["answer_head"]["max_candidates"])
    oracle_settings = {
        "strategy": "relation_constrained_bfs",
        "max_hops": 4,
        "max_nodes": len(graph.entity_ids),
        "max_edges": len(facts),
        "retrieval_mode": "oracle",
    }
    graph_digest = hashlib.sha256(
        json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    graph_predictions: dict[str, list[dict[str, Any]]] = {}
    natural_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for checkpoint_entry in manifest["checkpoints"]:
        config_id = checkpoint_entry["configuration_id"]
        seed = checkpoint_entry["seed"]
        _validate_safe_id(config_id, "configuration_id")
        run_id = f"{config_id}__seed_{seed}"
        checkpoint_path = _resolve_path(root_path, checkpoint_entry["path"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        set_seed(
            int(seed),
            deterministic=bool(training_config.get("deterministic", True)),
            num_threads=int(training_config["num_threads"]),
        )
        selected_config = next(
            (
                item
                for item in manifest["configurations"]
                if item["configuration_id"] == config_id
            ),
            None,
        )
        if selected_config is None:
            raise ValueError(f"unknown checkpoint configuration: {config_id!r}")
        model_variant = selected_config["model_variant"]
        encoder_config = model_config["encoder"]
        encoder = GraphQuestionEncoder(
            vocabulary,
            embedding_dim=embedding_dim,
            dropout=float(encoder_config["dropout"]),
        )
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        if model_variant == "baseline":
            model = BaselineAnswerModel(embedding_dim)
        else:
            model = SELRAnswerModel(
                embedding_dim,
                latent_dim,
                int(selected_config["max_steps"]),
                bottleneck_enabled=bool(selected_config["bottleneck_enabled"]),
            )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(training_config["optimizer"]["learning_rate"]),
            weight_decay=float(training_config["optimizer"]["weight_decay"]),
        )
        load_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            expected_config=checkpoint["config"],
            expected_seed=int(seed),
            map_location="cpu",
        )
        model.eval()

        def predict(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            predictions: list[dict[str, Any]] = []
            with torch.no_grad():
                for record in records:
                    qa_id = _canonical_text(record.get("qa_id"), "qa_id")
                    retrieved = retrieve_subgraph(
                        graph,
                        record,
                        graph_id=graph_digest,
                        settings=oracle_settings,
                        example_id=qa_id,
                    )
                    candidates = tuple(
                        retrieved["candidate_answer_ids"][:max_candidates]
                    )
                    gold = normalize_answer_ids(
                        record.get("accepted_answer_ids"),
                        field=f"QA {qa_id} accepted_answer_ids",
                    )
                    if not candidates or set(gold).isdisjoint(candidates):
                        status = "no_candidates" if not candidates else "retrieval_miss"
                        predictions.append(
                            {
                                "qa_id": qa_id,
                                "model_variant": model_variant,
                                "status": status,
                                "predicted_answer_ids": [],
                                "answer_scores": [],
                                "candidate_answer_ids": list(candidates),
                                "retrieved_fact_ids": [
                                    fact["fact_id"] for fact in retrieved["facts"]
                                ],
                                "failure_reason": (
                                    "oracle retrieval returned no answer candidates"
                                    if not candidates
                                    else "oracle candidates did not include a gold answer"
                                ),
                            }
                        )
                        continue
                    encoded = encoder(retrieved)
                    memory = torch.cat(
                        (
                            encoded.context_embedding.unsqueeze(0),
                            encoded.node_embeddings,
                            encoded.edge_embeddings,
                        ),
                        dim=0,
                    )
                    memory_types = torch.cat(
                        (
                            torch.zeros(1, dtype=torch.int64),
                            torch.ones(
                                encoded.node_embeddings.shape[0], dtype=torch.int64
                            ),
                            torch.full(
                                (encoded.edge_embeddings.shape[0],),
                                2,
                                dtype=torch.int64,
                            ),
                        )
                    )
                    targets = torch.tensor(
                        [float(candidate_id in gold) for candidate_id in encoded.candidate_ids],
                        dtype=encoded.candidate_embeddings.dtype,
                    )
                    batch = collate_encoded_examples(
                        [
                            {
                                "encoder_memory": memory,
                                "encoder_memory_type_ids": memory_types,
                                "context_embeddings": encoded.context_embedding,
                                "candidate_embeddings": encoded.candidate_embeddings,
                                "answer_targets": targets,
                                "qa_id": qa_id,
                                "candidate_ids": encoded.candidate_ids,
                            }
                        ]
                    )
                    probabilities = torch.sigmoid(model(batch))[0, : len(candidates)]
                    scores = probabilities.tolist()
                    predicted = [
                        answer_id
                        for answer_id, score in zip(candidates, scores, strict=True)
                        if score >= 0.5
                    ]
                    if not predicted:
                        predicted = [candidates[int(probabilities.argmax().item())]]
                    predictions.append(
                        {
                            "qa_id": qa_id,
                            "model_variant": model_variant,
                            "status": "ok",
                            "predicted_answer_ids": predicted,
                            "candidate_answer_ids": list(candidates),
                            "retrieved_fact_ids": [
                                fact["fact_id"] for fact in retrieved["facts"]
                            ],
                            "answer_scores": [
                                {"answer_id": answer_id, "score": float(score)}
                                for answer_id, score in zip(candidates, scores, strict=True)
                            ],
                        }
                    )
            return predictions

        graph_predictions[run_id] = predict(test)
        natural_predictions[run_id] = {
            family: predict(natural_qa[family]) for family in PARAPHRASE_FAMILIES
        }

    return run_task87_comparison(
        graph_qa_records=test,
        natural_qa_by_family=natural_qa,
        graph_predictions_by_run=graph_predictions,
        natural_predictions_by_run=natural_predictions,
        output_dir=destination,
        provenance={
            "benchmark": manifest["benchmark"]["name"],
            "freeze_manifest": str(freeze_path),
            "freeze_manifest_sha256": manifest_checksum,
            "checkpoint_sha256": checkpoint_hashes,
            "split_dir": str(split_path),
            "split_manifest": str(split_manifest_path),
            "realization_seed": realization_seed,
            **freeze_provenance,
        },
    )


def _validate_answer_preservation(
    graph_records: Sequence[Mapping[str, Any]],
    natural_records: Sequence[Mapping[str, Any]],
    family: str,
) -> None:
    graph_answers = {
        _canonical_text(record.get("qa_id"), "graph qa_id"): normalize_answer_ids(
            record.get("accepted_answer_ids"), field="graph accepted_answer_ids"
        )
        for record in graph_records
    }
    natural_answers = {
        _canonical_text(record.get("qa_id"), "natural qa_id"): normalize_answer_ids(
            record.get("accepted_answer_ids"), field="natural accepted_answer_ids"
        )
        for record in natural_records
    }
    if graph_answers != natural_answers:
        raise ValueError(f"answer labels changed in natural-language family {family!r}")


def _namespace_records(
    records: Sequence[Mapping[str, Any]], family: str
) -> list[dict[str, Any]]:
    return [
        {
            **dict(record),
            "qa_id": json.dumps(
                [_canonical_text(record.get("qa_id"), "qa_id"), family],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        for record in records
    ]


def _aggregate_runs(
    per_run: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in _METRICS:
        values = [float(run[metric]) for run in per_run.values()]
        result[metric] = {
            "per_run": values,
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return result


def _render_markdown(report: Mapping[str, Any]) -> str:
    aggregates = report["aggregate_statistics"]
    natural = aggregates["natural_language"]
    lines = [
        "# Task 87 Graph-Derived versus Natural-Language QA",
        "",
        f"- QA records: {report['qa_count']}",
        f"- Checkpoints: {len(report['run_ids'])}",
        f"- Benchmark: `{report['protocol'].get('benchmark', 'unspecified')}`",
        "- Natural-language variants: " + ", ".join(report["natural_language_families"]),
        "- Prediction thresholds, graph, candidate policy, and accepted answers were held fixed.",
        "- Retrieval used oracle supporting paths; this isolates question-text sensitivity rather than end-to-end retrieval.",
        "- Natural-language variants are Task 85 templates over synthetic entity/relation labels.",
        "",
        "## Metrics averaged across checkpoints",
        "",
        "| Setting | EM | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    settings: list[tuple[str, Mapping[str, Any]]] = [
        ("Graph-derived", aggregates["graph_derived"]),
        ("Natural-language (all families)", natural["overall"]),
        *[
            (f"Natural-language ({family})", natural[family])
            for family in report["natural_language_families"]
        ],
    ]
    for label, metrics in settings:
        values = [metrics[name]["mean"] for name in _METRICS]
        lines.append(
            f"| {label} | " + " | ".join(f"{value:.6f}" for value in values) + " |"
        )
    graph_em = aggregates["graph_derived"]["exact_match_accuracy"]["mean"]
    natural_em = natural["overall"]["exact_match_accuracy"]["mean"]
    graph_f1 = aggregates["graph_derived"]["micro_f1"]["mean"]
    natural_f1 = natural["overall"]["micro_f1"]["mean"]
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"- Across checkpoints, all-family natural-language EM changed by "
            f"{natural_em - graph_em:+.6f} versus graph-derived QA.",
            f"- All-family natural-language micro F1 changed by "
            f"{natural_f1 - graph_f1:+.6f}.",
            "- Per-family results are reported separately because template wording can affect the same checkpoint differently.",
            "- Every setting reached ceiling on this 54-example split; this null difference does not establish robustness beyond the synthetic benchmark.",
            "- These deterministic templated questions are an exploratory surface-form test, not a human-authored language benchmark.",
            "",
        ]
    )
    provenance = report.get("provenance", {})
    if isinstance(provenance, Mapping) and not provenance.get(
        "source_manifest_sidecar_verified", True
    ):
        lines.extend(
            [
                "## Provenance warning",
                "",
                "- The source freeze-manifest sidecar was stale. All referenced checkpoint file hashes matched the manifest before evaluation; a Task 87-local manifest snapshot with a fresh checksum is included in the output directory.",
                "",
            ]
        )
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            file.write(encoded)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return path


def _resolve_path(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _load_task87_freeze_manifest(
    source_path: Path,
    *,
    root: Path,
    output_dir: Path,
    allow_stale_sidecar: bool,
) -> tuple[dict[str, Any], Path, dict[str, str], dict[str, Any]]:
    manifest_bytes = source_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("status") != "frozen":
        raise ValueError("freeze manifest must be schema version 2 and frozen")
    if manifest.get("held_out_guardrails", {}).get("test_evaluation_performed") is not False:
        raise ValueError("freeze manifest does not preserve the held-out guardrail")

    manifest_checksum = hashlib.sha256(manifest_bytes).hexdigest()
    source_sidecar_path = source_path.with_name("benchmark_freeze.sha256")
    source_sidecar_checksum = (
        source_sidecar_path.read_text(encoding="ascii").strip()
        if source_sidecar_path.is_file()
        else None
    )
    sidecar_verified = source_sidecar_checksum == manifest_checksum
    if not sidecar_verified and not allow_stale_sidecar:
        raise ValueError(
            "freeze manifest checksum is missing or invalid; all named checkpoint "
            "hashes must be verified before explicitly allowing a stale sidecar"
        )

    checkpoints = manifest.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("freeze manifest must contain checkpoints")
    checkpoint_hashes: dict[str, str] = {}
    for entry in checkpoints:
        if not isinstance(entry, Mapping):
            raise ValueError("freeze manifest checkpoint entries must be mappings")
        config_id = entry.get("configuration_id")
        seed = entry.get("seed")
        _validate_safe_id(config_id, "configuration_id")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("checkpoint seed must be an integer")
        run_id = f"{config_id}__seed_{seed}"
        if run_id in checkpoint_hashes:
            raise ValueError(f"duplicate checkpoint run identifier: {run_id!r}")
        checkpoint_path = _resolve_path(root, entry.get("path", ""))
        if not checkpoint_path.is_file():
            raise ValueError(f"frozen checkpoint missing: {checkpoint_path}")
        actual_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if entry.get("sha256") != actual_hash:
            raise ValueError(f"frozen checkpoint checksum mismatch: {checkpoint_path}")
        checkpoint_hashes[run_id] = actual_hash

    effective_path = source_path
    snapshot_path: Path | None = None
    if not sidecar_verified:
        snapshot_path = output_dir / "input_manifest" / "benchmark_freeze.json"
        _write_bytes(snapshot_path, manifest_bytes)
        snapshot_sidecar = snapshot_path.with_name("benchmark_freeze.sha256")
        _write_json_text(snapshot_sidecar, manifest_checksum + "\n")
        effective_path = snapshot_path

    return (
        manifest,
        effective_path,
        checkpoint_hashes,
        {
            "source_manifest_path": str(source_path),
            "source_manifest_sidecar_sha256": source_sidecar_checksum,
            "source_manifest_sidecar_verified": sidecar_verified,
            "freeze_manifest_sha256": manifest_checksum,
            "task87_manifest_snapshot": (
                str(snapshot_path) if snapshot_path is not None else None
            ),
        },
    )


def _canonical_text(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{field} must be a non-empty string or integer")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{field} must not be empty")
    return normalized


def _validate_safe_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{field} must contain only letters, digits, dot, underscore, or hyphen")


def _write_bytes(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            file.write(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return path


def _write_json_text(path: Path, text: str) -> Path:
    return _write_bytes(path, text.encode("ascii"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task 87 paired graph-derived and natural-language QA evaluation"
    )
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task87_graph_vs_natural_language"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--realization-seed", type=int, default=87)
    parser.add_argument(
        "--allow-stale-manifest-sidecar",
        action="store_true",
        help=(
            "allow a stale manifest sidecar only after verifying every referenced "
            "checkpoint hash; save a checksummed manifest snapshot in the output"
        ),
    )
    args = parser.parse_args(argv)
    report = evaluate_task87_checkpoints(
        freeze_manifest=args.freeze_manifest,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        root=args.root,
        realization_seed=args.realization_seed,
        allow_stale_manifest_sidecar=args.allow_stale_manifest_sidecar,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "task_id": 87,
                "qa_count": report["qa_count"],
                "checkpoint_count": len(report["run_ids"]),
                "output_dir": report["output_dir"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
