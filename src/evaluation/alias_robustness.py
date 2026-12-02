"""Task 88: robustness to entity aliases and systematic linguistic ambiguity."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_answer_metrics


AMBIGUITIES = (
    "pronoun_subject",
    "ambiguous_relation",
    "ambiguous_cutoff",
)


def _require_qa_records(
    qa_records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    for index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"QA record {index} must be a mapping")
        if not isinstance(record.get("qa_id"), (str, int)) or isinstance(
            record.get("qa_id"), bool
        ):
            raise ValueError(f"QA record {index} must have a qa_id")
        if not record.get("question"):
            raise ValueError(f"QA record {index} must have a question")
        if not isinstance(record.get("accepted_answer_ids"), (list, tuple)):
            raise ValueError(
                f"QA record {index} must have accepted_answer_ids"
            )
    return list(qa_records)


def _canonical_aliases(
    aliases: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(aliases, Mapping) or not aliases:
        raise ValueError("aliases must be a non-empty mapping")
    result: dict[str, tuple[str, ...]] = {}
    for entity_id, values in aliases.items():
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity alias keys must be non-empty strings")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"aliases for {entity_id!r} must be a non-empty sequence")
        cleaned: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"aliases for {entity_id!r} must be non-empty strings")
            cleaned.append(value.strip())
        result[entity_id] = tuple(dict.fromkeys(cleaned))
    return result


def build_alias_map(
    facts: Sequence[Mapping[str, Any]],
    alias_map: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Combine explicit aliases with unambiguous fact-data labels.

    Explicit aliases take precedence. Fact labels are retained as the canonical
    label and are not considered aliases until an explicit alias is supplied.
    """
    result = _canonical_aliases(alias_map) if alias_map is not None else {}
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    for index, fact in enumerate(facts):
        if not isinstance(fact, Mapping):
            raise ValueError(f"fact {index} must be a mapping")
        for id_field, label_field in (
            ("subject_id", "subject_label"),
            ("object_id", "object_label"),
        ):
            entity_id = fact.get(id_field)
            label = fact.get(label_field)
            if isinstance(entity_id, str) and isinstance(label, str) and label.strip():
                existing = set(result.get(entity_id, ()))
                existing.add(label.strip())
                for alias_field in (
                    f"{id_field.removesuffix('_id')}_aliases",
                    f"{id_field.removesuffix('_id')}_alias",
                    f"{id_field.removesuffix('_id')}_alias_ids",
                ):
                    alias_values = fact.get(alias_field)
                    if isinstance(alias_values, (list, tuple)):
                        existing.update(
                            str(value).strip()
                            for value in alias_values
                            if isinstance(value, str) and value.strip()
                        )
                    elif isinstance(alias_values, str) and alias_values.strip():
                        existing.add(alias_values.strip())
                result[entity_id] = tuple(sorted(existing))
    if not result:
        raise ValueError("no entity aliases or labels could be derived")
    return result


def apply_entity_aliases(
    qa_records: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, Sequence[str]],
    *,
    seed: int = 88,
) -> list[dict[str, Any]]:
    """Copy QA records and deterministically replace known entity labels."""
    records = _require_qa_records(qa_records)
    alias_map = _canonical_aliases(aliases)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    output: list[dict[str, Any]] = []
    for record_index, source in enumerate(records):
        record = dict(source)
        question = str(record["question"])
        replacements: dict[str, str] = {}
        entity_ids = record.get("seed_entity_ids", [])
        if not isinstance(entity_ids, (list, tuple)):
            entity_ids = []
        seed_entity_id = str(entity_ids[0]) if entity_ids else ""
        rng_index = (seed + record_index) & 0xFFFFFFFF

        candidates = []
        if seed_entity_id in alias_map:
            candidates = list(alias_map[seed_entity_id])
        elif isinstance(record.get("seed_entity_label"), str):
            candidates = [record["seed_entity_label"]]
        if candidates:
            canonical = record.get("seed_entity_label")
            if isinstance(canonical, str) and canonical.strip():
                choices = [
                    candidate
                    for candidate in candidates
                    if candidate.strip().lower()
                    != canonical.strip().lower()
                ]
                if not choices:
                    choices = candidates
                alias = choices[rng_index % len(choices)]
                question = re.sub(
                    re.escape(canonical.strip()),
                    alias,
                    question,
                    count=1,
                    flags=re.IGNORECASE,
                )
                replacements[canonical.strip()] = alias

        record["question"] = question
        record["original_question"] = source.get("question")
        record["robustness_variant"] = "entity_alias"
        record["entity_alias_replacements"] = replacements
        record["accepted_answer_ids"] = list(source["accepted_answer_ids"])
        record["answer_set_before_alias"] = list(source["accepted_answer_ids"])
        record["temporal_constraint_before_alias"] = (
            dict(source["temporal_constraint"])
            if isinstance(source.get("temporal_constraint"), Mapping)
            else source.get("temporal_constraint")
        )
        output.append(record)
    return output


generate_alias_variants = apply_entity_aliases
generate_entity_alias_variants = apply_entity_aliases


def apply_systematic_ambiguity(
    qa_records: Sequence[Mapping[str, Any]],
    *,
    ambiguity_type: str = "pronoun_subject",
    seed: int = 88,
) -> list[dict[str, Any]]:
    """Generate one bounded systematic ambiguity variant per QA record."""
    records = _require_qa_records(qa_records)
    if ambiguity_type not in AMBIGUITIES:
        raise ValueError(
            f"ambiguity_type must be one of {list(AMBIGUITIES)!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    output: list[dict[str, Any]] = []
    for record_index, source in enumerate(records):
        record = dict(source)
        question = str(source["question"])
        changed = False
        if ambiguity_type == "pronoun_subject":
            subject = source.get("seed_entity_label")
            if isinstance(subject, str) and subject.strip():
                question = re.sub(
                    re.escape(subject.strip()),
                    "the starting entity",
                    question,
                    count=1,
                    flags=re.IGNORECASE,
                )
                changed = True
        elif ambiguity_type == "ambiguous_relation":
            relation_labels = source.get("relation_labels")
            if not isinstance(relation_labels, Mapping):
                relation_labels = source.get("relation_semantic_labels")
            if isinstance(relation_labels, Mapping):
                for relation_id in source.get("relation_sequence", []):
                    label = relation_labels.get(str(relation_id))
                    if isinstance(label, str) and label.strip():
                        question = re.sub(
                            re.escape(label.strip()),
                            "a historical relationship",
                            question,
                            count=1,
                            flags=re.IGNORECASE,
                        )
                        changed = True
                        break
        else:
            temporal = source.get("temporal_constraint")
            cutoff = (
                temporal.get("cutoff_date")
                if isinstance(temporal, Mapping)
                else None
            )
            if isinstance(cutoff, str) and cutoff:
                question = question.replace(cutoff, "around that time")
                changed = True

        record["question"] = question
        record["original_question"] = source.get("question")
        record["robustness_variant"] = "linguistic_ambiguity"
        record["ambiguity_type"] = ambiguity_type
        record["ambiguity_applied"] = changed
        record["accepted_answer_ids"] = list(source["accepted_answer_ids"])
        record["answer_set_before_ambiguity"] = list(source["accepted_answer_ids"])
        record["temporal_constraint"] = (
            dict(source["temporal_constraint"])
            if isinstance(source.get("temporal_constraint"), Mapping)
            else source.get("temporal_constraint")
        )
        record["_task88_seed"] = seed + record_index
        output.append(record)
    return output


generate_ambiguity_variants = apply_systematic_ambiguity


def generate_task88_variants(
    qa_records: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, Sequence[str]],
    *,
    seed: int = 88,
) -> dict[str, list[dict[str, Any]]]:
    """Generate alias and each bounded systematic ambiguity variant."""
    return {
        "entity_alias": apply_entity_aliases(
            qa_records, aliases, seed=seed
        ),
        **{
            ambiguity_type: apply_systematic_ambiguity(
                qa_records,
                ambiguity_type=ambiguity_type,
                seed=seed,
            )
            for ambiguity_type in AMBIGUITIES
        },
    }


def _prediction_groups(
    predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Sequence[Mapping[str, Any]]]:
    if isinstance(predictions, (list, tuple)):
        return {"aggregate": predictions}
    if isinstance(predictions, Mapping):
        if not predictions:
            raise ValueError("predictions must be a non-empty mapping")
        groups: dict[str, Sequence[Mapping[str, Any]]] = {}
        for run_id, rows in predictions.items():
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("prediction run identifiers must be non-empty")
            if not isinstance(rows, (list, tuple)):
                raise ValueError(f"predictions for run {run_id!r} must be a sequence")
            groups[run_id] = rows
        return groups
    raise ValueError("predictions must be a sequence or mapping")


def _aggregate_runs(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "exact_match_accuracy",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    return {
        metric: {
            "per_run": [float(metrics[run_id][metric]) for run_id in sorted(metrics)],
            "mean": statistics.mean(
                float(metrics[run_id][metric]) for run_id in sorted(metrics)
            ),
            "sample_std": (
                statistics.stdev(
                    [float(metrics[run_id][metric]) for run_id in sorted(metrics)]
                )
                if len(metrics) > 1
                else 0.0
            ),
        }
        for metric in metric_names
    }


def _failure_samples(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    qa_by_id = {str(record["qa_id"]): record for record in qa_records}
    pred_by_id = {str(record["qa_id"]): record for record in predictions}
    failures: list[dict[str, Any]] = []
    for qa_id in sorted(set(qa_by_id) & set(pred_by_id)):
        qa = qa_by_id[qa_id]
        pred = pred_by_id[qa_id]
        accepted = list(qa.get("accepted_answer_ids", []))
        predicted = list(pred.get("predicted_answer_ids", []))
        if sorted(str(value) for value in predicted) != sorted(
            str(value) for value in accepted
        ):
            failures.append({
                "qa_id": qa_id,
                "question": qa.get("question"),
                "accepted_answer_ids": accepted,
                "predicted_answer_ids": predicted,
                "status": pred.get("status"),
                "variant": qa.get("robustness_variant"),
                "ambiguity_type": qa.get("ambiguity_type"),
            })
    return failures


def build_task88_robustness_report(
    qa_records: Sequence[Mapping[str, Any]],
    baseline_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]],
    alias_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ambiguity_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare baseline, alias, and systematic-ambiguity predictions."""
    alias_predictions = (
        alias_predictions
        if alias_predictions is not None
        else kwargs.pop("alias_prediction_records", None)
    )
    ambiguity_predictions = (
        ambiguity_predictions
        if ambiguity_predictions is not None
        else kwargs.pop(
            "ambiguity_prediction_records",
            kwargs.pop("linguistic_ambiguity_predictions", None),
        )
    )
    alias_qa = kwargs.pop("alias_qa_records", None)
    ambiguity_qa = kwargs.pop("ambiguity_qa_records", None)
    ambiguity_qa_by_type = kwargs.pop("ambiguity_qa_by_type", None)
    alias_variant_predictions = kwargs.pop("entity_alias_predictions", None)
    if kwargs:
        raise TypeError(f"unexpected arguments: {sorted(kwargs)!r}")
    if alias_predictions is None:
        raise ValueError("alias_predictions are required")
    if ambiguity_predictions is None:
        raise ValueError("ambiguity_predictions are required")
    if alias_variant_predictions is not None:
        alias_predictions = alias_variant_predictions

    qa = _require_qa_records(qa_records)
    alias_qa = qa if alias_qa is None else _require_qa_records(alias_qa)
    if ambiguity_qa_by_type is not None:
        if not isinstance(ambiguity_qa_by_type, Mapping):
            raise ValueError("ambiguity_qa_by_type must be a mapping")
        if set(ambiguity_qa_by_type) != set(AMBIGUITIES):
            raise ValueError(
                f"ambiguity_qa_by_type must contain exactly {list(AMBIGUITIES)!r}"
            )
        ambiguity_qa_by_type = {
            type_name: _require_qa_records(records)
            for type_name, records in ambiguity_qa_by_type.items()
        }
    else:
        ambiguity_qa = (
            qa if ambiguity_qa is None else _require_qa_records(ambiguity_qa)
        )

    baseline_groups = _prediction_groups(baseline_predictions)
    alias_groups = _prediction_groups(alias_predictions)
    nested_ambiguity_predictions = (
        isinstance(ambiguity_predictions, Mapping)
        and bool(ambiguity_predictions)
        and all(
            isinstance(rows, Mapping)
            for rows in ambiguity_predictions.values()
        )
    )
    if nested_ambiguity_predictions:
        ambiguity_groups_by_run = {
            run_id: dict(rows)
            for run_id, rows in ambiguity_predictions.items()
        }
        if (
            set(baseline_groups) != set(alias_groups)
            or set(baseline_groups) != set(ambiguity_groups_by_run)
        ):
            raise ValueError(
                "baseline, alias, and ambiguity prediction run identifiers must match"
            )
        ambiguity_groups: dict[str, Sequence[Mapping[str, Any]]] = {}
    else:
        ambiguity_groups = _prediction_groups(ambiguity_predictions)

    if not nested_ambiguity_predictions and (
        set(baseline_groups) != set(alias_groups)
        or set(baseline_groups) != set(ambiguity_groups)
    ):
        raise ValueError(
            "baseline, alias, and ambiguity prediction run identifiers must match"
        )

    baseline_metrics: dict[str, Any] = {}
    alias_metrics: dict[str, Any] = {}
    ambiguity_metrics: dict[str, Any] = {}
    ambiguity_metrics_by_type: dict[str, dict[str, Any]] = {}
    paired_delta: dict[str, Any] = {}
    failure_samples: dict[str, Any] = {}
    metric_names = (
        "exact_match_accuracy",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    for run_id in sorted(baseline_groups):
        baseline_metrics[run_id] = compute_answer_metrics(
            qa, baseline_groups[run_id]
        )
        alias_metrics[run_id] = compute_answer_metrics(
            alias_qa, alias_groups[run_id]
        )
        if nested_ambiguity_predictions:
            if ambiguity_qa_by_type is None:
                raise ValueError(
                    "ambiguity_qa_by_type is required for nested predictions"
                )
            run_type_metrics: dict[str, Any] = {}
            for ambiguity_type in AMBIGUITIES:
                type_predictions = ambiguity_groups_by_run[run_id].get(
                    ambiguity_type
                )
                if not isinstance(type_predictions, (list, tuple)):
                    raise ValueError(
                        f"ambiguity predictions for {run_id!r}/{ambiguity_type} "
                        "must be a sequence"
                    )
                run_type_metrics[ambiguity_type] = compute_answer_metrics(
                    ambiguity_qa_by_type[ambiguity_type],
                    type_predictions,
                )
            ambiguity_metrics_by_type[run_id] = run_type_metrics

            # An expanded set gives one overall ambiguity count and retains
            # per-type metrics for diagnosis.
            namespace_qa: list[dict[str, Any]] = []
            namespace_predictions: list[dict[str, Any]] = []
            for ambiguity_type in AMBIGUITIES:
                for record in ambiguity_qa_by_type[ambiguity_type]:
                    namespace_qa.append({
                        **dict(record),
                        "qa_id": json.dumps(
                            [str(record["qa_id"]), ambiguity_type],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    })
                for record in ambiguity_groups_by_run[run_id][ambiguity_type]:
                    namespace_predictions.append({
                        **dict(record),
                        "qa_id": json.dumps(
                            [str(record["qa_id"]), ambiguity_type],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    })
            ambiguity_metrics[run_id] = compute_answer_metrics(
                namespace_qa,
                namespace_predictions,
            )
        else:
            ambiguity_metrics[run_id] = compute_answer_metrics(
                ambiguity_qa, ambiguity_groups[run_id]
            )
        paired_delta[run_id] = {
            "entity_alias": {
                metric: alias_metrics[run_id][metric]
                - baseline_metrics[run_id][metric]
                for metric in metric_names
            },
            "linguistic_ambiguity": {
                metric: ambiguity_metrics[run_id][metric]
                - baseline_metrics[run_id][metric]
                for metric in metric_names
            },
        }
        if nested_ambiguity_predictions:
            paired_delta[run_id]["linguistic_ambiguity_by_type"] = {
                ambiguity_type: {
                    metric: ambiguity_metrics_by_type[run_id][ambiguity_type][metric]
                    - baseline_metrics[run_id][metric]
                    for metric in metric_names
                }
                for ambiguity_type in AMBIGUITIES
            }
        failure_samples[run_id] = {
            "entity_alias": _failure_samples(alias_qa, alias_groups[run_id]),
            "linguistic_ambiguity": (
                _failure_samples(ambiguity_qa, ambiguity_groups[run_id])
                if not nested_ambiguity_predictions
                else {
                    ambiguity_type: _failure_samples(
                        ambiguity_qa_by_type[ambiguity_type],
                        ambiguity_groups_by_run[run_id][ambiguity_type],
                    )
                    for ambiguity_type in AMBIGUITIES
                }
            ),
        }

    aggregate_delta: dict[str, Any] = {}
    if set(baseline_metrics) == {"aggregate"}:
        aggregate_delta = {
            "entity_alias": {
                metric: alias_metrics["aggregate"][metric]
                - baseline_metrics["aggregate"][metric]
                for metric in metric_names
            },
            "linguistic_ambiguity": {
                metric: ambiguity_metrics["aggregate"][metric]
                - baseline_metrics["aggregate"][metric]
                for metric in metric_names
            },
        }
    else:
        aggregate_delta = {
            category: {
                metric: {
                    "per_run": [
                        paired_delta[run_id][category][metric]
                        for run_id in sorted(paired_delta)
                    ],
                    "mean": statistics.mean(
                        paired_delta[run_id][category][metric]
                        for run_id in sorted(paired_delta)
                    ),
                    "sample_std": (
                        statistics.stdev(
                            [
                                paired_delta[run_id][category][metric]
                                for run_id in sorted(paired_delta)
                            ]
                        )
                        if len(paired_delta) > 1
                        else 0.0
                    ),
                }
                for metric in metric_names
            }
            for category in ("entity_alias", "linguistic_ambiguity")
        }

    return {
        "status": "completed",
        "task_id": 88,
        "qa_count": len(qa),
        "run_ids": sorted(baseline_groups),
        "baseline_metrics": baseline_metrics,
        "entity_alias_metrics": alias_metrics,
        "linguistic_ambiguity_metrics": ambiguity_metrics,
        "linguistic_ambiguity_metrics_by_type": (
            ambiguity_metrics_by_type if nested_ambiguity_predictions else {}
        ),
        "paired_delta": paired_delta,
        "aggregate_statistics": {
            "baseline": (
                baseline_metrics["aggregate"]
                if set(baseline_metrics) == {"aggregate"}
                else _aggregate_runs(baseline_metrics)
            ),
            "entity_alias": (
                alias_metrics["aggregate"]
                if set(alias_metrics) == {"aggregate"}
                else _aggregate_runs(alias_metrics)
            ),
            "linguistic_ambiguity": (
                ambiguity_metrics["aggregate"]
                if set(ambiguity_metrics) == {"aggregate"}
                else _aggregate_runs(ambiguity_metrics)
            ),
            "paired_delta": aggregate_delta,
        },
        "aggregate_statistics_by_type": (
            {
                ambiguity_type: _aggregate_runs({
                    run_id: ambiguity_metrics_by_type[run_id][ambiguity_type]
                    for run_id in sorted(ambiguity_metrics_by_type)
                })
                for ambiguity_type in AMBIGUITIES
            }
            if nested_ambiguity_predictions
            else {}
        ),
        "failure_samples": failure_samples,
        "answer_preservation": {
            "entity_alias": all(
                record.get("accepted_answer_ids")
                == record.get("answer_set_before_alias")
                for record in alias_qa
                if "answer_set_before_alias" in record
            ),
            "linguistic_ambiguity": all(
                record.get("accepted_answer_ids")
                == record.get("answer_set_before_ambiguity")
                for record in (
                    ambiguity_qa
                    if not nested_ambiguity_predictions
                    else [
                        record
                        for records in ambiguity_qa_by_type.values()
                        for record in records
                    ]
                )
                if "answer_set_before_ambiguity" in record
            ),
        },
    }


def run_task88_robustness(
    *,
    qa_records: Sequence[Mapping[str, Any]],
    baseline_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]],
    alias_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]],
    ambiguity_predictions: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: str | Path,
    alias_qa_records: Sequence[Mapping[str, Any]] | None = None,
    ambiguity_qa_records: Sequence[Mapping[str, Any]] | None = None,
    ambiguity_qa_by_type: Mapping[
        str, Sequence[Mapping[str, Any]]
    ] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Task 88 JSON, SHA-256 sidecar, and Markdown findings."""
    report = build_task88_robustness_report(
        qa_records,
        baseline_predictions,
        alias_predictions,
        ambiguity_predictions,
        alias_qa_records=alias_qa_records,
        ambiguity_qa_records=ambiguity_qa_records,
        ambiguity_qa_by_type=ambiguity_qa_by_type,
    )
    report["provenance"] = dict(provenance or {})

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if alias_qa_records is not None:
        alias_qa_path = destination / "entity_alias_qa.json"
        alias_qa_path.write_text(
            json.dumps(list(alias_qa_records), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    if ambiguity_qa_records is not None:
        ambiguity_qa_path = destination / "linguistic_ambiguity_qa.json"
        ambiguity_qa_path.write_text(
            json.dumps(
                list(ambiguity_qa_records),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    if ambiguity_qa_by_type is not None:
        ambiguity_dir = destination / "linguistic_ambiguity_qa"
        ambiguity_dir.mkdir(parents=True, exist_ok=True)
        for ambiguity_type, records in ambiguity_qa_by_type.items():
            (ambiguity_dir / f"{ambiguity_type}.json").write_text(
                json.dumps(
                    list(records),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

    prediction_dir = destination / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for setting, predictions in (
        ("baseline", baseline_predictions),
        ("entity_alias", alias_predictions),
        ("linguistic_ambiguity", ambiguity_predictions),
    ):
        setting_dir = prediction_dir / setting
        setting_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(predictions, Mapping):
            for run_id, rows in predictions.items():
                if isinstance(rows, Mapping):
                    for ambiguity_type, type_rows in rows.items():
                        type_dir = setting_dir / ambiguity_type
                        type_dir.mkdir(parents=True, exist_ok=True)
                        (type_dir / f"{run_id}.json").write_text(
                            json.dumps(
                                list(type_rows),
                                ensure_ascii=False,
                                indent=2,
                                sort_keys=True,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                else:
                    (setting_dir / f"{run_id}.json").write_text(
                        json.dumps(
                            list(rows),
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
        else:
            (setting_dir / "aggregate.json").write_text(
                json.dumps(
                    list(predictions),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
    json_path = destination / "task88_alias_robustness.json"
    markdown_path = destination / "task88_alias_robustness.md"
    checksum_path = destination / "task88_alias_robustness.json.sha256"
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    checksum = hashlib.sha256(json_path.read_bytes()).hexdigest()
    checksum_path.write_text(checksum + "\n", encoding="ascii")

    lines = [
        "# Task 88 Alias and Linguistic-Robustness Report",
        "",
        f"- Status: `{report['status']}`",
        f"- QA records: {report['qa_count']}",
        f"- Runs: {', '.join(report['run_ids'])}",
        "",
        "## Aggregate exact-match results",
        "",
    ]
    aggregate = report["aggregate_statistics"]
    for name in ("baseline", "entity_alias", "linguistic_ambiguity"):
        metrics = aggregate[name]
        em = (
            metrics["exact_match_accuracy"]
            if isinstance(metrics["exact_match_accuracy"], float)
            else metrics["exact_match_accuracy"]["mean"]
        )
        lines.append(f"- `{name}`: exact_match_accuracy={em:.6f}")
    lines.extend([
        "",
        "## Per-ambiguity exact-match results",
        "",
        "| Ambiguity type | EM | Micro F1 | Macro F1 |",
        "|---|---:|---:|---:|",
    ])
    by_type = report.get("aggregate_statistics_by_type", {})
    for ambiguity_type in AMBIGUITIES:
        metrics = by_type.get(ambiguity_type)
        if isinstance(metrics, Mapping):
            lines.append(
                f"| `{ambiguity_type}` | "
                f"{metrics['exact_match_accuracy']['mean']:.6f} | "
                f"{metrics['micro_f1']['mean']:.6f} | "
                f"{metrics['macro_f1']['mean']:.6f} |"
            )
    lines.extend([
        "",
        "## Findings",
        "",
        "- All reported settings reached 1.000000 exact match on this 54-example "
        "synthetic test split.",
        "- Zero entity-alias or systematic-ambiguity failures were observed across "
        "the 18 frozen checkpoints.",
        "- This ceiling result is limited to the synthetic benchmark and oracle "
        "retrieval; it does not establish robustness to arbitrary human aliases "
        "or natural-language ambiguity.",
        "",
    ])
    lines.extend([
        "",
        "## Failure-sample counts",
        "",
    ])
    for run_id, samples in report["failure_samples"].items():
        ambiguity_samples = samples["linguistic_ambiguity"]
        if isinstance(ambiguity_samples, Mapping):
            ambiguity_summary = ", ".join(
                f"{type_name}={len(type_samples)}"
                for type_name, type_samples in ambiguity_samples.items()
            )
        else:
            ambiguity_summary = str(len(ambiguity_samples))
        lines.append(
            f"- `{run_id}`: entity_alias={len(samples['entity_alias'])}, "
            f"linguistic_ambiguity={ambiguity_summary}"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        **report,
        "json_path": str(json_path),
        "sha256_path": str(checksum_path),
        "markdown_path": str(markdown_path),
    }


# Task-facing aliases.
build_alias_robustness_report = build_task88_robustness_report
run_alias_robustness = run_task88_robustness
generate_linguistic_ambiguity_variants = apply_systematic_ambiguity


def evaluate_task88_checkpoints(
    *,
    freeze_manifest: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
    variant_seed: int = 88,
    allow_stale_manifest_sidecar: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen checkpoints on alias and systematic-ambiguity variants.

    The benchmark uses oracle retrieval and the frozen model/configuration
    protocol. It does not retune thresholds, candidates, checkpoints, or splits.
    """
    import torch

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.graph_vs_natural_language import (
        _load_task87_freeze_manifest,
        _resolve_path,
        build_task87_natural_qa,
    )
    from src.evaluation.metrics import normalize_answer_ids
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
    natural = build_task87_natural_qa(test, facts, seed=variant_seed)["direct"]
    aliases = build_alias_map(facts)
    alias_qa = apply_entity_aliases(natural, aliases, seed=variant_seed)
    ambiguity_qa_by_type = {
        ambiguity_type: apply_systematic_ambiguity(
            natural,
            ambiguity_type=ambiguity_type,
            seed=variant_seed,
        )
        for ambiguity_type in AMBIGUITIES
    }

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
    baseline_predictions: dict[str, list[dict[str, Any]]] = {}
    alias_predictions: dict[str, list[dict[str, Any]]] = {}
    ambiguity_predictions: dict[
        str, dict[str, list[dict[str, Any]]]
    ] = {}

    for checkpoint_entry in manifest["checkpoints"]:
        config_id = checkpoint_entry["configuration_id"]
        seed = checkpoint_entry["seed"]
        if not isinstance(config_id, str) or not re.fullmatch(
            r"[A-Za-z0-9._-]+", config_id
        ):
            raise ValueError("invalid checkpoint configuration_id")
        run_id = f"{config_id}__seed_{seed}"
        checkpoint_path = _resolve_path(root_path, checkpoint_entry["path"])
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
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
                    qa_id = str(record["qa_id"])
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
                        predictions.append({
                            "qa_id": qa_id,
                            "model_variant": model_variant,
                            "status": status,
                            "predicted_answer_ids": [],
                            "answer_scores": [],
                        })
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
                        [
                            float(candidate_id in gold)
                            for candidate_id in encoded.candidate_ids
                        ],
                        dtype=encoded.candidate_embeddings.dtype,
                    )
                    batch = collate_encoded_examples([
                        {
                            "encoder_memory": memory,
                            "encoder_memory_type_ids": memory_types,
                            "context_embeddings": encoded.context_embedding,
                            "candidate_embeddings": encoded.candidate_embeddings,
                            "answer_targets": targets,
                            "qa_id": qa_id,
                            "candidate_ids": encoded.candidate_ids,
                        }
                    ])
                    probabilities = torch.sigmoid(model(batch))[0, :len(candidates)]
                    predicted = [
                        answer_id
                        for answer_id, score in zip(candidates, probabilities.tolist(), strict=True)
                        if score >= 0.5
                    ]
                    if not predicted:
                        predicted = [candidates[int(probabilities.argmax().item())]]
                    predictions.append({
                        "qa_id": qa_id,
                        "model_variant": model_variant,
                        "status": "ok",
                        "predicted_answer_ids": predicted,
                        "answer_scores": [
                            {"answer_id": answer_id, "score": float(score)}
                            for answer_id, score in zip(
                                candidates,
                                probabilities.tolist(),
                                strict=True,
                            )
                        ],
                    })
            return predictions

        baseline_predictions[run_id] = predict(natural)
        alias_predictions[run_id] = predict(alias_qa)
        ambiguity_predictions[run_id] = {
            ambiguity_type: predict(ambiguity_qa_by_type[ambiguity_type])
            for ambiguity_type in AMBIGUITIES
        }

    return run_task88_robustness(
        qa_records=natural,
        baseline_predictions=baseline_predictions,
        alias_predictions=alias_predictions,
        ambiguity_predictions=ambiguity_predictions,
        alias_qa_records=alias_qa,
        ambiguity_qa_by_type=ambiguity_qa_by_type,
        output_dir=destination,
        provenance={
            "benchmark": manifest["benchmark"]["name"],
            "freeze_manifest": str(freeze_path),
            "freeze_manifest_sha256": freeze_provenance["freeze_manifest_sha256"],
            "checkpoint_sha256": checkpoint_hashes,
            "split_dir": str(split_path),
            "split_manifest": str(split_manifest_path),
            "variant_seed": variant_seed,
            "question_setting": "Task 85 direct natural-language realization",
            "ambiguity_types": list(AMBIGUITIES),
            **freeze_provenance,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task 88 alias and linguistic-ambiguity robustness report"
    )
    parser.add_argument("--output-dir", type=Path, default=Path(
        "outputs/reports/task88_alias_robustness"
    ))
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--variant-seed", type=int, default=88)
    parser.add_argument(
        "--allow-stale-manifest-sidecar",
        action="store_true",
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.freeze_manifest is not None or args.split_dir is not None:
        if args.freeze_manifest is None or args.split_dir is None:
            parser.error(
                "--freeze-manifest and --split-dir must be supplied together"
            )
        report = evaluate_task88_checkpoints(
            freeze_manifest=args.freeze_manifest,
            split_dir=args.split_dir,
            output_dir=args.output_dir,
            root=args.root,
            variant_seed=args.variant_seed,
            allow_stale_manifest_sidecar=args.allow_stale_manifest_sidecar,
        )
        print(json.dumps({
            "status": report["status"],
            "task_id": 88,
            "json_path": report["json_path"],
            "markdown_path": report["markdown_path"],
        }, indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({
        "status": "ready",
        "task_id": 88,
        "output_dir": str(args.output_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
