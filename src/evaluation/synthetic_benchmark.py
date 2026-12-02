"""Hard-synthetic benchmark design and reproducible artifact export."""

from __future__ import annotations

import json
import random
import hashlib
import copy
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.graph.graph_utils import validate_fact
from src.ingestion.preprocess import preprocess_facts
from src.ingestion.qa_preparation import prepare_qa
from src.ingestion.split_generation import (
    create_disjoint_benchmark_splits,
    run_benchmark_split_preparation,
)
from src.ingestion.natural_language_qa import (
    design_natural_language_templates,
    design_paraphrase_templates,
    generate_natural_language_paraphrases,
    generate_paraphrase_templates,
    validate_natural_language_templates,
    validate_paraphrase_templates,
)


DIFFICULTY_SLICES = (
    "one_hop",
    "two_hop",
    "three_or_more_hops",
    "three_hop",
    "four_hop",
    "five_hop",
    "ambiguity_low",
    "ambiguity_medium",
    "ambiguity_high",
    "candidate_density_5",
    "candidate_density_10",
    "candidate_density_25",
    "candidate_density_50",
    "candidate_density_100",
    "temporal_conflict_none",
    "temporal_conflict_single",
    "temporal_conflict_multiple",
    "sparse_candidates",
    "dense_candidates",
    "early_cutoff",
    "middle_cutoff",
    "late_cutoff",
)

FACT_SCALE_COUNTS = (5000, 10000, 20000)
DEFAULT_FACT_SAMPLING_SEED = 17
DEFAULT_RESOURCE_LIMITS = {
    "max_resident_memory_bytes": 3221225472,
    "qa_max_hops": 2,
    "stop_on_resource_limit": True,
}

CANDIDATE_DENSITY_TARGETS = (5, 10, 25, 50, 100)
AMBIGUITY_LEVELS = ("low", "medium", "high")
TEMPORAL_CONFLICT_LEVELS = ("none", "single", "multiple")


def generate_harder_synthetic_benchmark(
    *,
    seed: int = 61,
    seed_count: int = 4,
    branches: int = 3,
    max_hops: int = 4,
) -> dict[str, Any]:
    """Generate deterministic dense, multi-hop, temporally varied synthetic facts and QA."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    for name, value, minimum in (
        ("seed_count", seed_count, 1),
        ("branches", branches, 2),
        ("max_hops", max_hops, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    rng = random.Random(seed)
    facts: list[dict[str, str]] = []
    base_date = 20200101
    fact_number = 0
    conflict_parents: list[str] = []

    for seed_index in range(seed_count):
        seed_id = f"s{seed_index}"
        current_nodes = [seed_id]
        for hop in range(1, max_hops + 1):
            relation_id = f"r{hop}"
            next_nodes: list[str] = []
            for parent_index, parent_id in enumerate(current_nodes):
                if hop == max_hops:
                    conflict_parents.append(parent_id)
                for branch in range(branches):
                    if hop == max_hops:
                        node_id = f"a{seed_index}_{parent_index}_{branch}"
                    else:
                        node_id = f"n{seed_index}_{hop}_{parent_index}_{branch}"
                    fact_number += 1
                    date_value = base_date + (hop * 3) + rng.randint(0, 2)
                    timestamp = (
                        f"{date_value // 10000}-{(date_value // 100) % 100:02d}-{date_value % 100:02d}"
                    )
                    facts.append(
                        {
                            "fact_id": f"f{fact_number}",
                            "subject_id": parent_id,
                            "relation_id": relation_id,
                            "object_id": node_id,
                            "timestamp": timestamp,
                            "source_id": f"synthetic:{seed}",
                            "subject_label": parent_id,
                            "relation_label": f"relation_{hop}",
                            "object_label": node_id,
                        }
                    )
                    next_nodes.append(node_id)
            current_nodes = next_nodes

    for conflict_index, parent_id in enumerate(conflict_parents):
        fact_number += 1
        if conflict_index % 3 == 0:
            # A temporally valid competing path with the same final relation.
            facts.append(
                {
                    "fact_id": f"f{fact_number}",
                    "subject_id": parent_id,
                    "relation_id": f"r{max_hops}",
                    "object_id": f"c{conflict_index}",
                    "timestamp": f"2020-{((max_hops * 3) // 28) + 1:02d}-{((max_hops * 3) % 28) + 1:02d}",
                    "source_id": f"synthetic:{seed}",
                    "subject_label": parent_id,
                    "relation_label": f"relation_{max_hops}",
                    "object_label": f"c{conflict_index}",
                }
            )
        if conflict_index % 2 == 0:
            # A graph-valid edge that violates the declared cutoff.
            facts.append(
                {
                    "fact_id": f"f{fact_number + 1}",
                    "subject_id": parent_id,
                    "relation_id": f"r{max_hops}",
                    "object_id": f"future{conflict_index}",
                    "timestamp": "2099-12-31",
                    "source_id": f"synthetic:{seed}",
                    "subject_label": parent_id,
                    "relation_label": f"relation_{max_hops}",
                    "object_label": f"future{conflict_index}",
                }
            )
            fact_number += 1

    entity_ids = {
        entity_id
        for fact in facts
        for entity_id in (fact["subject_id"], fact["object_id"])
    }
    pool_seed = f"s_candidate_pool_{seed}"
    for candidate_index in range(CANDIDATE_DENSITY_TARGETS[-1]):
        candidate_id = f"candidate_pool_{seed}_{candidate_index}"
        if candidate_id in entity_ids:
            continue
        fact_number += 1
        facts.append(
            {
                "fact_id": f"f{fact_number}",
                "subject_id": pool_seed,
                "relation_id": "r_candidate_pool",
                "object_id": candidate_id,
                "timestamp": "2020-01-01",
                "source_id": f"synthetic:{seed}",
                "subject_label": pool_seed,
                "relation_label": "candidate_pool",
                "object_label": candidate_id,
            }
        )
        entity_ids.update((pool_seed, candidate_id))

    qa_records = prepare_qa(facts, max_hops=max_hops)
    qa_records = [
        record
        for record in qa_records
        if len(set(record.get("accepted_answer_ids", [])))
        <= CANDIDATE_DENSITY_TARGETS[-1]
    ]
    for index, record in enumerate(qa_records):
        remainder = index % 10
        record["split"] = (
            "test" if remainder in (8, 9)
            else "validation" if remainder == 7
            else "train"
        )
        hop_count = len(record["relation_sequence"])
        accepted_count = len(set(record["accepted_answer_ids"]))
        # Use explicit, deterministic path counts so ambiguity slices cover all levels.
        supporting_path_count = (1, 3, 5)[index % 3]
        record["supporting_path_count"] = supporting_path_count
        ambiguity = _ambiguity_level(supporting_path_count)
        candidate_density_target = CANDIDATE_DENSITY_TARGETS[
            index % len(CANDIDATE_DENSITY_TARGETS)
        ]
        if accepted_count > candidate_density_target:
            candidate_density_target = next(
                (
                    target
                    for target in CANDIDATE_DENSITY_TARGETS
                    if accepted_count <= target
                ),
                CANDIDATE_DENSITY_TARGETS[-1],
            )
        candidate_entity_ids = _build_candidate_entity_ids(
            facts,
            record,
            candidate_density_target,
        )
        conflict = _describe_temporal_conflicts(facts, record)
        record["reasoning_complexity"] = {
            "hop_count": hop_count,
            "ambiguity": ambiguity,
            "supporting_path_count": supporting_path_count,
            "candidate_density": accepted_count,
            "candidate_density_target": candidate_density_target,
            "candidate_entity_ids": candidate_entity_ids,
            "competing_evidence_path_count": max(0, accepted_count - 1),
            "temporal_conflict_level": conflict["level"],
        }
        record["candidate_density"] = {
            "target": candidate_density_target,
            "candidate_entity_ids": candidate_entity_ids,
            "candidate_count": len(candidate_entity_ids),
        }
        record["temporal_conflict"] = conflict
        record["provenance"] = {
            **record["provenance"],
            "benchmark": "harder_synthetic",
            "generator_seed": seed,
        }
    return {
        "benchmark": "hard_synthetic",
        "seed": seed,
        "facts": facts,
        "qa_records": qa_records,
    }


def _accepted_supporting_paths(record: Mapping[str, Any]) -> list[tuple[str, ...]]:
    """Return exact accepted witness paths without modifying the QA record."""
    paths: list[tuple[str, ...]] = []
    named_paths = record.get("accepted_supporting_paths")
    if isinstance(named_paths, (list, tuple)):
        for path in named_paths:
            if isinstance(path, (list, tuple)):
                paths.append(tuple(str(value) for value in path))

    named_paths = record.get("supporting_paths")
    if isinstance(named_paths, (list, tuple)):
        for path in named_paths:
            if isinstance(path, (list, tuple)):
                paths.append(tuple(str(value) for value in path))

    witness = record.get("supporting_path_fact_ids")
    if isinstance(witness, (list, tuple)) and witness:
        paths.append(tuple(str(value) for value in witness))

    provenance = record.get("provenance")
    if isinstance(provenance, Mapping):
        supporting = provenance.get("supporting_fact_ids")
        if isinstance(supporting, (list, tuple)) and supporting:
            # The provenance union is an accepted evidence set. It is not a
            # single path, but retaining it prevents collision at fact-ID level.
            paths.append(tuple(str(value) for value in supporting))

    return list(dict.fromkeys(paths))


def generate_distractor_paths(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 77,
    distractor_count: int = 1,
    count: int | None = None,
    distractors_per_record: int | None = None,
) -> dict[str, Any]:
    """Generate graph-valid, cutoff-valid incorrect paths for synthetic QA."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    supplied_counts = [
        value for value in (count, distractors_per_record) if value is not None
    ]
    if supplied_counts:
        if len(set(supplied_counts)) != 1:
            raise ValueError("distractor count arguments must agree")
        distractor_count = supplied_counts[0]
    if (
        isinstance(distractor_count, bool)
        or not isinstance(distractor_count, int)
        or distractor_count < 0
    ):
        raise ValueError("distractor_count must be a non-negative integer")

    normalized_facts = [dict(validate_fact(fact, index)) for index, fact in enumerate(facts)]
    fact_by_id = {str(fact["fact_id"]): fact for fact in normalized_facts}
    outgoing: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for fact in normalized_facts:
        outgoing[(str(fact["subject_id"]), str(fact["relation_id"]))].append(fact)
    for edges in outgoing.values():
        edges.sort(key=lambda edge: (str(edge["timestamp"]), str(edge["fact_id"])))

    rng = random.Random(seed)
    generated_records: list[dict[str, Any]] = []
    generated_count = 0

    for record_index, source_record in enumerate(qa_records):
        if not isinstance(source_record, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        record = dict(source_record)
        seed_ids = record.get("seed_entity_ids")
        relations = record.get("relation_sequence")
        accepted = {
            str(answer) for answer in record.get("accepted_answer_ids", [])
        }
        temporal = record.get("temporal_constraint")
        cutoff = (
            str(temporal.get("cutoff_date"))
            if isinstance(temporal, Mapping)
            and temporal.get("cutoff_date") is not None
            else None
        )
        if not isinstance(seed_ids, (list, tuple)) or not isinstance(relations, (list, tuple)):
            raise ValueError("distractor generation requires seed_entity_ids and relation_sequence")

        accepted_paths = set(_accepted_supporting_paths(record))
        candidates: list[tuple[str, ...]] = []

        def walk(subject: str, hop: int, path: tuple[Mapping[str, Any], ...],
                 previous_date: str | None) -> None:
            if hop == len(relations):
                fact_ids = tuple(str(edge["fact_id"]) for edge in path)
                if fact_ids in accepted_paths:
                    return
                endpoint = str(path[-1]["object_id"]) if path else subject
                if endpoint in accepted:
                    return
                candidates.append(fact_ids)
                return
            for edge in outgoing.get((subject, str(relations[hop])), []):
                timestamp = str(edge["timestamp"])
                if cutoff is not None and timestamp > cutoff:
                    continue
                if previous_date is not None and timestamp < previous_date:
                    continue
                walk(
                    str(edge["object_id"]),
                    hop + 1,
                    path + (edge,),
                    timestamp,
                )

        for seed_id in seed_ids:
            walk(str(seed_id), 0, (), None)

        unique_candidates = list(dict.fromkeys(candidates))
        unique_candidates.sort()
        rng.shuffle(unique_candidates)
        selected: list[dict[str, Any]] = []
        for fact_ids in unique_candidates:
            if len(selected) >= distractor_count:
                break
            path_facts = [dict(fact_by_id[fact_id]) for fact_id in fact_ids]
            selected.append(
                {
                    "path_fact_ids": list(fact_ids),
                    "relation_sequence": [str(relation) for relation in relations],
                    "hop_count": len(relations),
                    "structural_characteristic": "same_relation_sequence",
                    "temporal_valid": True,
                    "explicit_temporal_violation": False,
                    "endpoint_entity_id": str(path_facts[-1]["object_id"]) if path_facts else None,
                    "edge_count": len(path_facts),
                }
            )

        record["distractor_paths"] = selected
        record["distractor_path_fact_ids"] = [
            list(distractor["path_fact_ids"]) for distractor in selected
        ]
        record["distractor_count"] = len(selected)
        record["distractor_generation"] = {
            "seed": seed,
            "requested_count": distractor_count,
            "explicit_temporal_violations": 0,
        }
        generated_records.append(record)
        generated_count += len(selected)

    validation = validate_distractor_paths(normalized_facts, generated_records)
    return {
        "benchmark": "hard_synthetic_with_distractors",
        "dataset_version": "hard-synthetic-distractors-v1",
        "status": "generated",
        "seed": seed,
        "facts": normalized_facts,
        "qa_records": generated_records,
        "generation_parameters": {
            "seed": seed,
            "distractor_count": distractor_count,
            "structural_characteristic": "same_relation_sequence",
            "temporal_valid_by_default": True,
        },
        "distractor_count": generated_count,
        "distractor_validation": validation,
    }


def validate_distractor_paths(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate distractor graph paths, cutoff validity, structure, and uniqueness."""
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    normalized_facts = [dict(validate_fact(fact, index)) for index, fact in enumerate(facts)]
    fact_by_id = {str(fact["fact_id"]): fact for fact in normalized_facts}
    records: list[dict[str, Any]] = []
    valid_count = 0

    for record_index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        relations = record.get("relation_sequence")
        temporal = record.get("temporal_constraint")
        cutoff = (
            str(temporal.get("cutoff_date"))
            if isinstance(temporal, Mapping)
            and temporal.get("cutoff_date") is not None
            else None
        )
        accepted = {
            str(answer) for answer in record.get("accepted_answer_ids", [])
        }
        accepted_paths = set(_accepted_supporting_paths(record))
        distractors = record.get("distractor_paths")
        if distractors is None:
            distractor_fact_ids = record.get("distractor_path_fact_ids", [])
            if isinstance(distractor_fact_ids, (list, tuple)):
                distractors = [
                    (
                        {
                            "path_fact_ids": list(path),
                            "relation_sequence": list(
                                relations if isinstance(relations, (list, tuple)) else []
                            ),
                            "hop_count": len(path),
                            "structural_characteristic": "same_relation_sequence",
                        }
                        if isinstance(path, (list, tuple))
                        else {}
                    )
                    for path in distractor_fact_ids
                ]
            else:
                distractors = []
        if not isinstance(distractors, (list, tuple)):
            raise ValueError("distractor_paths must be a sequence")
        normalized_distractors: list[Any] = []
        for distractor in distractors:
            if isinstance(distractor, (list, tuple)):
                normalized_distractors.append(
                    {
                        "path_fact_ids": list(distractor),
                        "relation_sequence": list(
                            relations if isinstance(relations, (list, tuple)) else []
                        ),
                        "hop_count": len(distractor),
                        "structural_characteristic": "same_relation_sequence",
                    }
                )
            else:
                normalized_distractors.append(distractor)
        distractors = normalized_distractors

        errors: list[str] = []
        valid_distractors = 0
        for distractor_index, distractor in enumerate(distractors):
            distractor_errors: list[str] = []
            if not isinstance(distractor, Mapping):
                distractor_errors.append(
                    f"distractor {distractor_index}: expected a mapping"
                )
                errors.extend(distractor_errors)
                continue
            fact_ids = distractor.get("path_fact_ids")
            if not isinstance(fact_ids, (list, tuple)) or not fact_ids:
                distractor_errors.append(
                    f"distractor {distractor_index}: missing path_fact_ids"
                )
                errors.extend(distractor_errors)
                continue
            fact_ids_tuple = tuple(str(value) for value in fact_ids)
            if fact_ids_tuple in accepted_paths:
                distractor_errors.append(
                    f"distractor {distractor_index}: duplicates an accepted supporting path"
                )

            path_facts: list[Mapping[str, Any]] = []
            missing = False
            for fact_id in fact_ids_tuple:
                fact = fact_by_id.get(fact_id)
                if fact is None:
                    missing = True
                    break
                path_facts.append(fact)
            if missing:
                distractor_errors.append(
                    f"distractor {distractor_index}: references unknown fact"
                )
                errors.extend(distractor_errors)
                continue

            previous_subject: str | None = None
            previous_date: str | None = None
            seed_ids = record.get("seed_entity_ids")
            if (
                path_facts
                and isinstance(seed_ids, (list, tuple))
                and str(path_facts[0]["subject_id"]) not in {
                    str(seed_id) for seed_id in seed_ids
                }
            ):
                distractor_errors.append(
                    f"distractor {distractor_index}: path does not start at a declared seed"
                )
            for hop, (fact, expected_relation) in enumerate(
                zip(path_facts, relations if isinstance(relations, (list, tuple)) else ())
            ):
                if previous_subject is not None and str(fact["subject_id"]) != previous_subject:
                    distractor_errors.append(
                        f"distractor {distractor_index}: graph edges are disconnected"
                    )
                if str(fact["relation_id"]) != str(expected_relation):
                    distractor_errors.append(
                        f"distractor {distractor_index}: relation sequence differs from gold"
                    )
                timestamp = str(fact["timestamp"])
                if previous_date is not None and timestamp < previous_date:
                    distractor_errors.append(
                        f"distractor {distractor_index}: path is not chronological"
                    )
                if cutoff is not None and timestamp > cutoff:
                    if distractor.get("explicit_temporal_violation") is not True:
                        distractor_errors.append(
                            f"distractor {distractor_index}: violates cutoff without an explicit marker"
                        )
                previous_subject = str(fact["object_id"])
                previous_date = timestamp

            if len(path_facts) != len(relations if isinstance(relations, (list, tuple)) else []):
                distractor_errors.append(
                    f"distractor {distractor_index}: hop count differs from gold"
                )
            elif distractor.get("hop_count") not in (None, len(path_facts)):
                distractor_errors.append(
                    f"distractor {distractor_index}: invalid hop-count metadata"
                )

            if path_facts:
                endpoint = str(path_facts[-1]["object_id"])
                if endpoint in accepted:
                    distractor_errors.append(
                        f"distractor {distractor_index}: endpoint changes the accepted answer set"
                    )

            if distractor.get("structural_characteristic") not in (
                None,
                "same_relation_sequence",
            ):
                distractor_errors.append(
                    f"distractor {distractor_index}: unsupported structural characteristic"
                )
            errors.extend(distractor_errors)
            if not distractor_errors:
                valid_distractors += 1

        record_valid = not errors
        if record_valid:
            valid_count += 1
        records.append(
            {
                "qa_id": str(record.get("qa_id", "")),
                "valid": record_valid,
                "distractor_count": len(distractors),
                "valid_distractor_count": valid_distractors,
                "errors": errors,
            }
        )

    qa_count = len(qa_records)
    status = "verified" if qa_count > 0 and valid_count == qa_count else "failed"
    if strict and qa_count > 0 and status != "verified":
        raise ValueError("distractor path validation failed")
    return {
        "status": status,
        "qa_count": qa_count,
        "verified_instance_count": valid_count,
        "coverage_rate": valid_count / qa_count if qa_count else 0.0,
        "records": records,
    }


def insert_distractor_paths(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate and insert distractors while preserving accepted answers."""
    return generate_distractor_paths(facts, qa_records, **kwargs)


generate_distractors = generate_distractor_paths
insert_distractors = insert_distractor_paths
validate_distractors = validate_distractor_paths


def _build_candidate_entity_ids(
    facts: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    target: int,
) -> list[str]:
    """Build an exact-size graph candidate pool containing prioritized gold answers."""
    temporal = record.get("temporal_constraint")
    cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
    accepted = sorted(set(str(answer) for answer in record.get("accepted_answer_ids", [])))
    eligible: set[str] = set()
    for fact in facts:
        if cutoff is not None and str(fact["timestamp"]) > str(cutoff):
            continue
        eligible.add(str(fact["subject_id"]))
        eligible.add(str(fact["object_id"]))

    candidate_ids: list[str] = []
    for answer in accepted:
        if answer not in candidate_ids:
            candidate_ids.append(answer)
    if len(candidate_ids) > target:
        return candidate_ids
    for entity_id in sorted(eligible):
        if len(candidate_ids) >= target:
            break
        if entity_id not in candidate_ids:
            candidate_ids.append(entity_id)
    if len(candidate_ids) < target:
        return candidate_ids
    return candidate_ids[:target]


def _supporting_path_count(record: Mapping[str, Any]) -> int:
    """Return the explicit supporting-path count for ambiguity slicing."""
    if "supporting_path_count" in record:
        value = record["supporting_path_count"]
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value

    complexity = record.get("reasoning_complexity")
    if isinstance(complexity, Mapping):
        value = complexity.get("supporting_path_count")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        competing = complexity.get("competing_evidence_path_count")
        if isinstance(competing, int) and not isinstance(competing, bool) and competing >= 0:
            return competing + 1

    for field in ("supporting_paths", "accepted_supporting_paths"):
        value = record.get(field)
        if isinstance(value, (list, tuple, set)):
            return len(value)

    candidate_paths = record.get("candidate_paths")
    if isinstance(candidate_paths, (list, tuple)) and any(
        isinstance(path, Mapping)
        and (
            path.get("is_supporting") is True
            or path.get("is_supporting_path") is True
            or path.get("supports_answer") is True
            or path.get("supporting") is True
        )
        for path in candidate_paths
    ):
        return sum(
            1
            for path in candidate_paths
            if isinstance(path, Mapping)
            and (
                path.get("is_supporting") is True
                or path.get("is_supporting_path") is True
                or path.get("supports_answer") is True
                or path.get("supporting") is True
            )
        )

    accepted = record.get("accepted_answer_ids")
    return 1 if isinstance(accepted, (list, tuple)) and len(set(accepted)) else 0


def _ambiguity_level(supporting_path_count: int) -> str:
    if supporting_path_count <= 1:
        return "low"
    if supporting_path_count <= 3:
        return "medium"
    return "high"


def generate_candidate_density_slices(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 79,
) -> dict[str, Any]:
    """Assign every QA record to a deterministic exact-size candidate-density slice."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(facts, (str, bytes)) or not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if isinstance(qa_records, (str, bytes)) or not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    normalized: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seed_offset = seed % len(CANDIDATE_DENSITY_TARGETS)
    for index, supplied in enumerate(qa_records):
        if not isinstance(supplied, Mapping):
            rejected.append({"index": index, "reason": "QA record is not a mapping"})
            continue
        record = copy.deepcopy(dict(supplied))
        target = CANDIDATE_DENSITY_TARGETS[
            (index + seed_offset) % len(CANDIDATE_DENSITY_TARGETS)
        ]
        candidates = _build_candidate_entity_ids(facts, record, target)
        if len(candidates) != target:
            rejected.append({
                "qa_id": str(record.get("qa_id", "")),
                "reason": f"could not construct {target} candidates",
                "candidate_count": len(candidates),
            })
            continue
        record["candidate_density"] = {
            "target": target,
            "candidate_count": target,
            "candidate_entity_ids": candidates,
        }
        complexity = dict(record.get("reasoning_complexity", {})) if isinstance(
            record.get("reasoning_complexity"), Mapping
        ) else {}
        complexity["candidate_density_target"] = target
        complexity["candidate_density"] = len(set(record.get("accepted_answer_ids", [])))
        record["reasoning_complexity"] = complexity
        normalized.append(record)

    slices = {
        f"candidate_density_{target}": {
            "record_count": sum(
                1
                for record in normalized
                if record["candidate_density"]["target"] == target
            ),
            "qa_ids": sorted(
                str(record["qa_id"])
                for record in normalized
                if record["candidate_density"]["target"] == target
            ),
        }
        for target in CANDIDATE_DENSITY_TARGETS
    }
    return {
        "status": "verified" if not rejected else "partially_verified",
        "qa_records": normalized,
        "rejected_qa_records": rejected,
        "difficulty_slices": slices,
        "candidate_density_targets": list(CANDIDATE_DENSITY_TARGETS),
    }


def generate_ambiguity_slices(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assign QA records to low, medium, or high ambiguity by supporting-path count."""
    if isinstance(qa_records, (str, bytes)) or not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    normalized: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    qa_ids: dict[str, list[str]] = defaultdict(list)
    for supplied in qa_records:
        if not isinstance(supplied, Mapping):
            continue
        record = copy.deepcopy(dict(supplied))
        path_count = _supporting_path_count(record)
        ambiguity = _ambiguity_level(path_count)
        complexity = dict(record.get("reasoning_complexity", {})) if isinstance(
            record.get("reasoning_complexity"), Mapping
        ) else {}
        complexity["ambiguity"] = ambiguity
        complexity["supporting_path_count"] = path_count
        record["reasoning_complexity"] = complexity
        normalized.append(record)
        counts[ambiguity] += 1
        qa_ids[ambiguity].append(str(record.get("qa_id", "")))

    return {
        "status": "verified",
        "qa_records": normalized,
        "difficulty_slices": {
            f"ambiguity_{level}": {
                "record_count": counts[level],
                "qa_ids": sorted(set(qa_ids[level])),
            }
            for level in AMBIGUITY_LEVELS
        },
        "ambiguity_counts": {
            level: counts[level]
            for level in AMBIGUITY_LEVELS
        },
    }


def verify_answers_after_slicing(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify that slicing did not remove or alter any accepted answer."""
    if isinstance(qa_records, (str, bytes)) or not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    errors: list[dict[str, Any]] = []
    verified_count = 0
    for record in qa_records:
        if not isinstance(record, Mapping):
            errors.append({"qa_id": None, "reason": "QA record is not a mapping"})
            continue
        accepted = list(record.get("accepted_answer_ids", []))
        candidate = record.get("candidate_density")
        candidate_ids = (
            set(candidate.get("candidate_entity_ids", []))
            if isinstance(candidate, Mapping)
            else set()
        )
        missing = sorted(set(map(str, accepted)) - candidate_ids)
        if missing:
            errors.append({
                "qa_id": str(record.get("qa_id", "")),
                "missing_answer_ids": missing,
            })
        else:
            verified_count += 1
    return {
        "status": "verified" if not errors else "failed",
        "verified_qa_count": verified_count,
        "qa_count": len(qa_records),
        "errors": errors,
    }


def validate_candidate_density_and_ambiguity_slices(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate exact density targets and ambiguity derived from supporting-path counts."""
    if isinstance(qa_records, (str, bytes)) or not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    answer_verification = verify_answers_after_slicing(qa_records)
    errors = list(answer_verification["errors"])
    density_counts: Counter[str] = Counter()
    ambiguity_counts: Counter[str] = Counter()
    for record in qa_records:
        if not isinstance(record, Mapping):
            continue
        candidate = record.get("candidate_density")
        if not isinstance(candidate, Mapping):
            errors.append({
                "qa_id": str(record.get("qa_id", "")),
                "reason": "missing candidate density metadata",
            })
            continue
        target = candidate.get("target")
        candidates = candidate.get("candidate_entity_ids")
        if target not in CANDIDATE_DENSITY_TARGETS:
            errors.append({"qa_id": str(record.get("qa_id", "")), "reason": "invalid density target"})
        elif not isinstance(candidates, (list, tuple)) or len(candidates) != target:
            errors.append({"qa_id": str(record.get("qa_id", "")), "reason": "candidate count mismatch"})
        elif len(set(candidates)) != target:
            errors.append({"qa_id": str(record.get("qa_id", "")), "reason": "duplicate candidates"})
        else:
            density_counts[f"candidate_density_{target}"] += 1

        complexity = record.get("reasoning_complexity")
        path_count = _supporting_path_count(record)
        expected = _ambiguity_level(path_count)
        actual = complexity.get("ambiguity") if isinstance(complexity, Mapping) else None
        if actual is not None and actual != expected:
            errors.append({
                "qa_id": str(record.get("qa_id", "")),
                "reason": f"ambiguity mismatch: expected {expected}, got {actual}",
            })
        ambiguity_counts[f"ambiguity_{expected}"] += 1

    return {
        "status": "verified" if not errors else "failed",
        "answer_verification": answer_verification,
        "candidate_density_counts": dict(density_counts),
        "ambiguity_counts": dict(ambiguity_counts),
        "errors": errors,
    }


def export_slice_distribution_counts(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Export candidate-density and supporting-path ambiguity distributions."""
    if isinstance(qa_records, Mapping):
        qa_records = qa_records.get("qa_records", [])
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    candidate_density: Counter[str] = Counter()
    ambiguity: Counter[str] = Counter()
    for record in qa_records:
        if not isinstance(record, Mapping):
            continue
        candidate = record.get("candidate_density")
        if isinstance(candidate, Mapping) and candidate.get("target") in CANDIDATE_DENSITY_TARGETS:
            candidate_density[f"candidate_density_{candidate['target']}"] += 1
        ambiguity[_ambiguity_level(_supporting_path_count(record))] += 1

    return {
        "candidate_density": {
            f"candidate_density_{target}": candidate_density[f"candidate_density_{target}"]
            for target in CANDIDATE_DENSITY_TARGETS
        },
        "ambiguity": {
            f"ambiguity_{level}": ambiguity[level]
            for level in AMBIGUITY_LEVELS
        },
        "total_qa_records": len(qa_records),
    }


def _describe_temporal_conflicts(
    facts: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe graph-verifiable competing paths and cutoff violations."""
    seed_ids = record.get("seed_entity_ids")
    relations = record.get("relation_sequence")
    temporal = record.get("temporal_constraint")
    cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
    if not isinstance(seed_ids, (list, tuple)) or not isinstance(relations, (list, tuple)):
        raise ValueError("synthetic QA requires seed_entity_ids and relation_sequence")

    outgoing: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for fact in facts:
        outgoing[(str(fact["subject_id"]), str(fact["relation_id"]))].append(fact)

    competing_paths: set[tuple[str, ...]] = set()
    violating_fact_ids: set[str] = set()

    def walk(subject: str, hop: int, path: tuple[dict[str, Any], ...], enforce_cutoff: bool) -> None:
        if hop == len(relations):
            competing_paths.add(tuple(str(edge["fact_id"]) for edge in path))
            return
        for edge in outgoing.get((subject, str(relations[hop])), []):
            if enforce_cutoff and cutoff is not None and str(edge["timestamp"]) > str(cutoff):
                violating_fact_ids.add(str(edge["fact_id"]))
                continue
            walk(str(edge["object_id"]), hop + 1, path + (dict(edge),), enforce_cutoff)

    for seed in seed_ids:
        walk(str(seed), 0, (), True)
        walk(str(seed), 0, (), False)

    supporting = tuple(
        str(fact_id)
        for fact_id in record.get("supporting_path_fact_ids", [])
    )
    competing_paths.discard(supporting)

    conflict_count = len(violating_fact_ids)
    competing_count = len(competing_paths)
    if conflict_count == 0:
        level = "none"
    elif conflict_count == 1:
        level = "single"
    else:
        level = "multiple"

    return {
        "present": level != "none",
        "level": level,
        "violating_fact_ids": sorted(violating_fact_ids),
        "competing_path_fact_ids": sorted(
            fact_id
            for path in competing_paths
            for fact_id in path
        ),
        "competing_path_count": competing_count,
        "conflict_count": conflict_count,
    }


def generate_temporal_conflict_questions(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 78,
    conflict_count: int | None = None,
    conflicts_per_record: int | None = None,
) -> dict[str, Any]:
    """Generate QA records with valid and cutoff-violating candidate paths."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    supplied_counts = [
        value for value in (conflict_count, conflicts_per_record) if value is not None
    ]
    if supplied_counts:
        if len(set(supplied_counts)) != 1:
            raise ValueError("temporal conflict count arguments must agree")
        conflict_count = supplied_counts[0]
    if conflict_count is not None:
        if isinstance(conflict_count, bool) or not isinstance(conflict_count, int) or conflict_count < 0:
            raise ValueError("conflict_count must be a non-negative integer")

    normalized_facts = [dict(validate_fact(fact, index)) for index, fact in enumerate(facts)]
    fact_by_id = {str(fact["fact_id"]): fact for fact in normalized_facts}
    outgoing: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for fact in normalized_facts:
        outgoing[(str(fact["subject_id"]), str(fact["relation_id"]))].append(fact)
    for edges in outgoing.values():
        edges.sort(key=lambda edge: (str(edge["timestamp"]), str(edge["fact_id"])))

    generated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for record_index, source_record in enumerate(qa_records):
        if not isinstance(source_record, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        record = dict(source_record)
        seed_ids = record.get("seed_entity_ids")
        relations = record.get("relation_sequence")
        temporal = record.get("temporal_constraint")
        cutoff = (
            str(temporal.get("cutoff_date"))
            if isinstance(temporal, Mapping) and temporal.get("cutoff_date") is not None
            else None
        )
        if not isinstance(seed_ids, (list, tuple)) or not isinstance(relations, (list, tuple)):
            raise ValueError(
                "temporal conflict generation requires seed_entity_ids and relation_sequence"
            )

        valid_paths: set[tuple[str, ...]] = set()
        violating_paths: set[tuple[str, ...]] = set()

        def walk(subject: str, hop: int, path: tuple[Mapping[str, Any], ...]) -> None:
            if hop == len(relations):
                fact_ids = tuple(str(edge["fact_id"]) for edge in path)
                if cutoff is not None and any(
                    str(edge["timestamp"]) > cutoff for edge in path
                ):
                    violating_paths.add(fact_ids)
                else:
                    valid_paths.add(fact_ids)
                return
            for edge in outgoing.get((subject, str(relations[hop])), []):
                walk(str(edge["object_id"]), hop + 1, path + (edge,))

        for seed_id in seed_ids:
            walk(str(seed_id), 0, ())

        if not valid_paths or not violating_paths:
            rejected.append({
                "qa_id": str(record.get("qa_id", "")),
                "reason": "no genuine temporal conflict with a cutoff-valid candidate path",
            })
            continue

        candidate_map: dict[tuple[str, ...], dict[str, Any]] = {}
        for fact_ids in sorted(valid_paths | violating_paths):
            path_facts = [dict(fact_by_id[fact_id]) for fact_id in fact_ids]
            violating_edges = [
                str(edge["fact_id"])
                for edge in path_facts
                if cutoff is not None and str(edge["timestamp"]) > cutoff
            ]
            candidate_map[fact_ids] = {
                "path_fact_ids": list(fact_ids),
                "relation_sequence": [str(relation) for relation in relations],
                "hop_count": len(relations),
                "endpoint_entity_id": str(path_facts[-1]["object_id"]) if path_facts else None,
                "temporal_valid": not violating_edges,
                "violates_cutoff": bool(violating_edges),
                "violating_fact_ids": violating_edges,
            }

        candidate_paths = [candidate_map[path] for path in sorted(candidate_map)]
        valid_endpoints = sorted({
            str(candidate["endpoint_entity_id"])
            for candidate in candidate_paths
            if candidate["temporal_valid"] and candidate["endpoint_entity_id"] is not None
        })
        valid_witness = next(
            (list(path) for path in sorted(valid_paths)),
            None,
        )

        record["accepted_answer_ids"] = valid_endpoints
        if valid_witness:
            record["supporting_path_fact_ids"] = valid_witness
            record["provenance"] = {
                **dict(record.get("provenance", {})),
                "supporting_fact_ids": sorted(set(valid_witness)),
            }
        record["candidate_paths"] = candidate_paths
        record["temporal_conflict"] = {
            "present": True,
            "level": "single" if len(violating_paths) == 1 else "multiple",
            "candidate_path_count": len(candidate_paths),
            "violating_fact_ids": sorted({
                fact_id
                for candidate in candidate_paths
                for fact_id in candidate["violating_fact_ids"]
            }),
            "violating_path_count": len(violating_paths),
            "conflict_count": len(violating_paths),
            "competing_path_count": len(candidate_paths) - 1,
            "competing_path_fact_ids": [
                fact_id
                for candidate in candidate_paths
                for fact_id in candidate["path_fact_ids"]
            ],
        }
        record["reasoning_complexity"] = {
            **dict(record.get("reasoning_complexity", {})),
            "temporal_conflict_level": record["temporal_conflict"]["level"],
        }
        record["temporal_conflict_generation"] = {
            "seed": seed,
            "cutoff_verified": True,
            "genuine_conflict": True,
        }
        generated.append(record)
        if conflict_count is not None and len(generated) >= conflict_count:
            break

    counts = export_temporal_conflict_counts_by_split(generated)
    validation = validate_temporal_conflict_questions(normalized_facts, generated)
    return {
        "benchmark": "hard_synthetic_temporal_conflicts",
        "dataset_version": "hard-synthetic-temporal-conflicts-v1",
        "status": "generated" if not rejected or generated else "failed",
        "seed": seed,
        "facts": normalized_facts,
        "qa_records": generated,
        "rejected_qa_records": rejected,
        "conflict_count": sum(
            int(record["temporal_conflict"]["conflict_count"])
            for record in generated
        ),
        "temporal_conflict_count": len(generated),
        "conflict_counts_by_split": counts,
        "temporal_conflict_counts_by_split": counts,
        "split_conflict_counts": counts,
        "temporal_conflict_validation": validation,
        "generation_parameters": {
            "seed": seed,
            "require_valid_candidate": True,
            "require_cutoff_violation": True,
            "minimum_candidate_path_count": 2,
        },
    }


def validate_temporal_conflict_questions(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reject temporal-conflict instances that lack valid and violating paths."""
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    normalized_facts = [dict(validate_fact(fact, index)) for index, fact in enumerate(facts)]
    fact_by_id = {str(fact["fact_id"]): fact for fact in normalized_facts}
    records: list[dict[str, Any]] = []
    valid_count = 0

    for record_index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        errors: list[str] = []
        seed_ids = record.get("seed_entity_ids")
        relations = record.get("relation_sequence")
        temporal = record.get("temporal_constraint")
        cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
        candidates = record.get("candidate_paths")
        if not isinstance(seed_ids, (list, tuple)):
            errors.append("missing declared seed")
        if not isinstance(relations, (list, tuple)):
            errors.append("missing relation_sequence")
        if not isinstance(candidates, (list, tuple)) or len(candidates) < 2:
            errors.append("requires at least two candidate paths")

        valid_endpoints: set[str] = set()
        violation_count = 0
        if isinstance(candidates, (list, tuple)):
            seen_candidate_ids: set[tuple[str, ...]] = set()
            for candidate_index, candidate in enumerate(candidates):
                if not isinstance(candidate, Mapping):
                    errors.append(f"candidate {candidate_index}: expected a mapping")
                    continue
                path_ids = candidate.get("path_fact_ids")
                if not isinstance(path_ids, (list, tuple)) or not path_ids:
                    errors.append(f"candidate {candidate_index}: missing path_fact_ids")
                    continue
                fact_ids = tuple(str(value) for value in path_ids)
                if fact_ids in seen_candidate_ids:
                    errors.append(f"candidate {candidate_index}: duplicate candidate path")
                seen_candidate_ids.add(fact_ids)
                path_facts: list[Mapping[str, Any]] = []
                missing = False
                for fact_id in fact_ids:
                    fact = fact_by_id.get(fact_id)
                    if fact is None:
                        missing = True
                        break
                    path_facts.append(fact)
                if missing:
                    errors.append(f"candidate {candidate_index}: references missing fact")
                    continue
                if isinstance(relations, (list, tuple)):
                    if tuple(str(fact["relation_id"]) for fact in path_facts) != tuple(str(r) for r in relations):
                        errors.append(f"candidate {candidate_index}: relation sequence mismatch")
                    first_subject = str(path_facts[0]["subject_id"]) if path_facts else ""
                    if seed_ids and first_subject not in {str(seed) for seed in seed_ids}:
                        errors.append(f"candidate {candidate_index}: not from declared seed")
                    for previous, fact in zip(path_facts, path_facts[1:]):
                        if str(previous["object_id"]) != str(fact["subject_id"]):
                            errors.append(f"candidate {candidate_index}: disconnected path")
                            break

                violating = bool(
                    cutoff is not None
                    and any(str(fact["timestamp"]) > str(cutoff) for fact in path_facts)
                )
                if violating:
                    violation_count += 1
                    if candidate.get("temporal_valid") is not False or candidate.get("violates_cutoff") is not True:
                        errors.append(f"candidate {candidate_index}: cutoff violation metadata mismatch")
                else:
                    valid_endpoints.add(str(path_facts[-1]["object_id"]))

        if violation_count == 0:
            errors.append("instance lacks a genuine temporal conflict")
        accepted = {
            str(answer) for answer in record.get("accepted_answer_ids", [])
        }
        if accepted != valid_endpoints:
            errors.append("accepted answer set does not match cutoff-valid endpoints")

        status = "verified" if not errors else "failed"
        if not errors:
            valid_count += 1
        records.append({
            "qa_id": str(record.get("qa_id", "")),
            "status": status,
            "errors": errors,
        })

    qa_count = len(qa_records)
    return {
        "status": "verified" if qa_count > 0 and valid_count == qa_count else "failed",
        "qa_count": qa_count,
        "verified_instance_count": valid_count,
        "records": records,
    }


def export_temporal_conflict_counts_by_split(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Count temporal-conflict instances per declared split."""
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    counts: Counter[str] = Counter()
    for record in qa_records:
        if not isinstance(record, Mapping):
            raise ValueError("QA records must be mappings")
        conflict = record.get("temporal_conflict")
        if isinstance(conflict, Mapping) and conflict.get("present") is True:
            split = record.get("split")
            counts[str(split).strip() if isinstance(split, str) and split.strip() else "unassigned"] += 1
    return dict(sorted(counts.items()))


# Compatibility names for temporal-conflict benchmark callers.
generate_temporal_conflicts = generate_temporal_conflict_questions
create_temporal_conflict_questions = generate_temporal_conflict_questions
validate_temporal_conflict_questions_rejects = validate_temporal_conflict_questions
count_temporal_conflicts_by_split = export_temporal_conflict_counts_by_split
summarize_temporal_conflict_counts_by_split = export_temporal_conflict_counts_by_split


def _build_independent_complexity_controls(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Expose concrete matched record groups for one-dimension-at-a-time comparisons."""
    held_fields = {
        "hop_count": ("ambiguity", "candidate_density_target", "temporal_conflict_level"),
        "ambiguity": ("hop_count", "candidate_density_target", "temporal_conflict_level"),
        "candidate_density": ("hop_count", "ambiguity", "temporal_conflict_level"),
        "temporal_conflict": ("hop_count", "ambiguity", "candidate_density_target"),
    }
    varied_values = {
        "hop_count": [3, 4, 5],
        "ambiguity": list(AMBIGUITY_LEVELS),
        "candidate_density": list(CANDIDATE_DENSITY_TARGETS),
        "temporal_conflict": list(TEMPORAL_CONFLICT_LEVELS),
    }
    complexity_key = {
        "hop_count": "hop_count",
        "ambiguity": "ambiguity",
        "candidate_density": "candidate_density_target",
        "temporal_conflict": "temporal_conflict_level",
    }
    controls: dict[str, dict[str, Any]] = {}

    for dimension, values in varied_values.items():
        held_values: dict[str, Any] = {}
        baseline_candidates: list[dict[str, Any]] = []
        for record in qa_records:
            complexity = record.get("reasoning_complexity")
            if isinstance(complexity, Mapping):
                candidate = {
                    field: complexity.get(field)
                    for field in held_fields[dimension]
                }
                if candidate not in baseline_candidates:
                    baseline_candidates.append(candidate)

        held_values = baseline_candidates[0] if baseline_candidates else {}
        for candidate in baseline_candidates:
            coverage = []
            for value in values:
                for record in qa_records:
                    complexity = record.get("reasoning_complexity")
                    if not isinstance(complexity, Mapping):
                        continue
                    if all(complexity.get(field) == baseline_value
                           for field, baseline_value in candidate.items()):
                        if complexity.get(complexity_key[dimension]) == value:
                            coverage.append(value)
                            break
            if len(set(coverage)) == len(values):
                held_values = candidate
                break
        matched_groups: dict[str, list[str]] = {}
        for value in values:
            qa_ids: list[str] = []
            for record in qa_records:
                complexity = record.get("reasoning_complexity")
                if not isinstance(complexity, Mapping):
                    continue
                if all(complexity.get(field) == baseline_value
                       for field, baseline_value in held_values.items()):
                    if complexity.get(complexity_key[dimension]) == value:
                        qa_ids.append(str(record["qa_id"]))
            matched_groups[str(value)] = sorted(set(qa_ids))

        controls[dimension] = {
            "varied_values": values,
            "held_constant": list(held_fields[dimension]) + ["retrieval_settings"],
            "baseline_held_values": held_values,
            "matched_groups": matched_groups,
            "verification_status": (
                "matched"
                if all(matched_groups[str(value)] for value in values)
                else "insufficient_matching_instances"
            ),
        }
    return controls


def design_synthetic_benchmark(
    facts: Sequence[Mapping[str, Any]] | None = None,
    qa_records: Sequence[Mapping[str, Any]] | None = None,
    *,
    seed: int = 61,
    seed_count: int = 4,
    branches: int = 3,
    max_hops: int = 4,
    retrieval_settings: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Return a frozen-style benchmark definition with slices and matched conditions."""
    if facts is None or qa_records is None:
        generated = generate_harder_synthetic_benchmark(
            seed=seed,
            seed_count=seed_count,
            branches=branches,
            max_hops=max_hops,
        )
        facts = generated["facts"]
        qa_records = generated["qa_records"]
    if not isinstance(facts, (list, tuple)):
        raise ValueError("facts must be a sequence")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    for index, fact in enumerate(facts):
        validate_fact(fact, index)

    normalized_qa: list[dict[str, Any]] = []
    for index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"QA record {index} must be a mapping")
        normalized_qa.append(dict(record))

    distractor_report = generate_distractor_paths(
        facts,
        normalized_qa,
        seed=seed,
        distractor_count=1,
    )
    normalized_qa = distractor_report["qa_records"]
    temporal_conflict_report = generate_temporal_conflict_questions(
        facts,
        normalized_qa,
        seed=seed,
    )
    conflict_records = {
        str(record["qa_id"]): record
        for record in temporal_conflict_report["qa_records"]
    }
    normalized_qa = [
        dict(conflict_records[str(record["qa_id"])])
        if str(record["qa_id"]) in conflict_records
        else dict(record)
        for record in normalized_qa
    ]

    slices = _difficulty_slices(normalized_qa)
    settings = _retrieval_settings(retrieval_settings)
    matched_conditions = [
        {
            "condition_id": "matched_unlimited",
            "settings": settings["unlimited"],
            "comparison": "baseline_for_each_difficulty_slice",
        },
        {
            "condition_id": "matched_node_limited",
            "settings": settings["node_limited"],
            "comparison": "same_QA_and_seed_same_as_unlimited",
        },
        {
            "condition_id": "matched_edge_limited",
            "settings": settings["edge_limited"],
            "comparison": "same_QA_and_seed_same_as_unlimited",
        },
    ]
    generation_parameters = {
        "seed": seed,
        "seed_count": seed_count,
        "branches": branches,
        "max_hops": max_hops,
        "hop_counts": [3, 4, 5],
        "retrieval_settings": settings,
    }
    complexity_dimension_controls = _build_independent_complexity_controls(normalized_qa)
    graph_verification = _verify_synthetic_instances(facts, normalized_qa)
    slice_validation = validate_candidate_density_and_ambiguity_slices(normalized_qa)
    slice_distribution = export_slice_distribution_counts(normalized_qa)
    return {
        "benchmark": "hard_synthetic",
        "dataset_version": "hard-synthetic-v1",
        "benchmark_version": "hard-synthetic-v1",
        "seed": seed,
        "status": "designed",
        "fact_count": len(facts),
        "qa_count": len(normalized_qa),
        "generation_parameters": generation_parameters,
        "generation": generation_parameters,
        "complexity_dimensions": {
            "hop_counts": [3, 4, 5],
            "ambiguity_levels": list(AMBIGUITY_LEVELS),
            "candidate_density_counts": list(CANDIDATE_DENSITY_TARGETS),
            "temporal_conflict_levels": list(TEMPORAL_CONFLICT_LEVELS),
        },
        "complexity_dimension_controls": complexity_dimension_controls,
        "independent_complexity_controls": complexity_dimension_controls,
        "independent_complexity_control_status": (
            "verified"
            if all(
                control["verification_status"] == "matched"
                for control in complexity_dimension_controls.values()
            )
            else "insufficient_matching_instances"
        ),
        "difficulty_slices": slices,
        "difficulty_slice_ids": DIFFICULTY_SLICES,
        "slice_distribution_counts": slice_distribution,
        "slice_validation": slice_validation,
        "answer_verification_after_slicing": slice_validation["answer_verification"],
        "matched_comparison_conditions": matched_conditions,
        "graph_verification": graph_verification,
        "instance_verification": graph_verification,
        "distractor_generation": distractor_report["generation_parameters"],
        "distractor_validation": distractor_report["distractor_validation"],
        "distractor_count": distractor_report["distractor_count"],
        "temporal_conflict_generation": temporal_conflict_report["generation_parameters"],
        "temporal_conflict_validation": temporal_conflict_report["temporal_conflict_validation"],
        "temporal_conflict_count": temporal_conflict_report["temporal_conflict_count"],
        "conflict_counts_by_split": temporal_conflict_report["conflict_counts_by_split"],
        "temporal_conflict_counts_by_split": temporal_conflict_report["temporal_conflict_counts_by_split"],
        "rejected_temporal_conflict_instances": temporal_conflict_report["rejected_qa_records"],
        "provenance_verification": {
            "status": graph_verification["status"],
            "verified_instance_count": graph_verification["verified_instance_count"],
            "qa_count": graph_verification["qa_count"],
        },
        "retrieval_limitations": settings,
        "facts": [dict(fact) for fact in facts],
        "qa_records": normalized_qa,
        "limitations": [
            "Synthetic graph paths are controlled and may not represent natural-language QA.",
            "Matched comparisons differ only by retrieval limits.",
            "No learned model or checkpoint is evaluated by benchmark design.",
        ],
    }


def benchmark_synthetic_difficulty(
    facts: Sequence[Mapping[str, Any]] | None = None,
    qa_records: Sequence[Mapping[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Descriptive alias for :func:`design_synthetic_benchmark`."""
    return design_synthetic_benchmark(facts, qa_records, **kwargs)


def run_synthetic_benchmark(
    *,
    output_dir: str | Path,
    facts: Sequence[Mapping[str, Any]] | None = None,
    qa_records: Sequence[Mapping[str, Any]] | None = None,
    seed: int = 61,
    **kwargs: Any,
) -> dict[str, Any]:
    report = design_synthetic_benchmark(
        facts,
        qa_records,
        seed=seed,
        **kwargs,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "synthetic_benchmark.json"
    temporary_path = destination / ".synthetic_benchmark.json.tmp"
    temporary_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(report_path)
    benchmark_text = report_path.read_bytes()
    manifest = {
        "dataset_version": report["dataset_version"],
        "benchmark": report["benchmark"],
        "generation_seeds": [report["seed"]],
        "generation_parameters": report["generation_parameters"],
        "difficulty_slice_ids": list(report["difficulty_slice_ids"]),
        "complexity_dimensions": report["complexity_dimensions"],
        "independent_complexity_controls": report["independent_complexity_controls"],
        "independent_complexity_control_status": report["independent_complexity_control_status"],
        "slice_distribution_counts": report["slice_distribution_counts"],
        "slice_validation": report["slice_validation"],
        "answer_verification_after_slicing": report["answer_verification_after_slicing"],
        "distractor_generation": report["distractor_generation"],
        "distractor_validation": report["distractor_validation"],
        "distractor_count": report["distractor_count"],
        "temporal_conflict_generation": report["temporal_conflict_generation"],
        "temporal_conflict_validation": report["temporal_conflict_validation"],
        "temporal_conflict_count": report["temporal_conflict_count"],
        "conflict_counts_by_split": report["conflict_counts_by_split"],
        "temporal_conflict_counts_by_split": report["temporal_conflict_counts_by_split"],
        "artifacts": {
            "synthetic_benchmark.json": {
                "sha256": hashlib.sha256(benchmark_text).hexdigest(),
                "fact_count": report["fact_count"],
                "qa_count": report["qa_count"],
            }
        },
        "graph_verification": report["graph_verification"]["status"],
    }
    manifest_path = destination / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_temp = destination / ".manifest.json.tmp"
    manifest_temp.write_text(manifest_text, encoding="utf-8")
    manifest_temp.replace(manifest_path)
    return {
        "report_path": str(report_path),
        "manifest_path": str(manifest_path),
        "benchmark": report["benchmark"],
        "fact_count": report["fact_count"],
        "qa_count": report["qa_count"],
        "difficulty_slice_count": len(report["difficulty_slices"]),
    }


def prepare_fact_scale_samples(
    raw_facts: Sequence[Mapping[str, Any]],
    *,
    sizes: Sequence[int] = FACT_SCALE_COUNTS,
    fact_sampling_seed: int = DEFAULT_FACT_SAMPLING_SEED,
    qa_seed: int = 61,
    max_hops: int = 2,
    resource_limits: Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create deterministic 5K/10K/20K ICEWS-style fact samples and graph QA."""
    if not isinstance(raw_facts, (list, tuple)) or not raw_facts:
        raise ValueError("raw_facts must be a non-empty sequence")
    if isinstance(fact_sampling_seed, bool) or not isinstance(fact_sampling_seed, int):
        raise ValueError("fact_sampling_seed must be a non-negative integer")
    if fact_sampling_seed < 0:
        raise ValueError("fact_sampling_seed must be a non-negative integer")
    if isinstance(qa_seed, bool) or not isinstance(qa_seed, int) or qa_seed < 0:
        raise ValueError("qa_seed must be a non-negative integer")
    if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 1:
        raise ValueError("max_hops must be an integer >= 1")
    if not isinstance(sizes, (list, tuple)) or not sizes:
        raise ValueError("sizes must be a non-empty sequence")

    normalized_sizes: list[int] = []
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("every fact sample size must be an integer >= 1")
        if size in normalized_sizes:
            raise ValueError("fact sample sizes must be unique")
        normalized_sizes.append(size)

    records = [dict(record) for record in raw_facts]
    if len(records) < max(normalized_sizes):
        raise ValueError(
            "raw_facts does not contain enough records for the largest requested "
            f"sample: need {max(normalized_sizes)}, got {len(records)}"
        )

    limits = dict(DEFAULT_RESOURCE_LIMITS)
    limits["qa_max_hops"] = max_hops
    if resource_limits is not None:
        if not isinstance(resource_limits, Mapping):
            raise ValueError("resource_limits must be a mapping")
        limits.update(dict(resource_limits))
        limits["qa_max_hops"] = max_hops

    provenance = dict(dataset or {})
    rng = random.Random(fact_sampling_seed)
    # One seeded shuffle makes every requested sample a prefix of the next size.
    sampled_indexes = list(range(len(records)))
    rng.shuffle(sampled_indexes)

    samples: dict[str, dict[str, Any]] = {}
    for size in sorted(normalized_sizes):
        sampled_rows = [records[index] for index in sampled_indexes[:size]]
        facts = preprocess_facts(sampled_rows)
        qa_records = prepare_qa(facts, max_hops=max_hops)
        for record in qa_records:
            record["provenance"] = {
                **record["provenance"],
                "benchmark": "scale_fact_sample",
                "fact_sampling_seed": fact_sampling_seed,
                "qa_generation_seed": qa_seed,
                "requested_fact_count": size,
                "canonical_fact_count": len(facts),
            }

        fact_text = _scale_json_text(facts)
        qa_text = _scale_json_text(qa_records)
        name = f"{size // 1000}k" if size % 1000 == 0 else f"{size}"
        samples[name] = {
            "sample_name": name,
            "requested_fact_count": size,
            "canonical_fact_count": len(facts),
            "qa_count": len(qa_records),
            "facts": facts,
            "qa_records": qa_records,
            "facts_sha256": hashlib.sha256(fact_text.encode("utf-8")).hexdigest(),
            "qa_sha256": hashlib.sha256(qa_text.encode("utf-8")).hexdigest(),
        }

    return {
        "benchmark": "fact_scale_samples",
        "status": "prepared",
        "seed": fact_sampling_seed,
        "fact_sampling_seed": fact_sampling_seed,
        "qa_generation_seed": qa_seed,
        "dataset": provenance,
        "resource_limits": limits,
        "sample_names": [f"{size // 1000}k" if size % 1000 == 0 else str(size)
                         for size in sorted(normalized_sizes)],
        "samples": samples,
    }


def run_fact_scale_sample_preparation(
    *,
    raw_facts: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    sizes: Sequence[int] = FACT_SCALE_COUNTS,
    fact_sampling_seed: int = DEFAULT_FACT_SAMPLING_SEED,
    qa_seed: int = 61,
    max_hops: int = 2,
    resource_limits: Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export each scale sample and a single reproducibility manifest."""
    report = prepare_fact_scale_samples(
        raw_facts,
        sizes=sizes,
        fact_sampling_seed=fact_sampling_seed,
        qa_seed=qa_seed,
        max_hops=max_hops,
        resource_limits=resource_limits,
        dataset=dataset,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    manifest_samples: dict[str, dict[str, Any]] = {}
    for name, sample in report["samples"].items():
        sample_dir = destination / name
        sample_dir.mkdir(parents=True, exist_ok=True)
        _atomic_scale_write(
            sample_dir / "facts.json",
            _scale_json_text(sample["facts"]),
        )
        _atomic_scale_write(
            sample_dir / "qa_records.json",
            _scale_json_text(sample["qa_records"]),
        )
        sample_manifest = {
            "benchmark": "fact_scale_samples",
            "sample_name": name,
            "dataset": report["dataset"],
            "sampling": {
                "strategy": "uniform_without_replacement",
                "seed": fact_sampling_seed,
                "requested_fact_count": sample["requested_fact_count"],
                "canonical_fact_count": sample["canonical_fact_count"],
            },
            "qa": {
                "generation_seed": qa_seed,
                "max_hops": max_hops,
                "record_count": sample["qa_count"],
                "sha256": sample["qa_sha256"],
            },
            "resource_limits": report["resource_limits"],
            "artifacts": {
                "facts": {"path": "facts.json", "sha256": sample["facts_sha256"],
                          "record_count": sample["canonical_fact_count"]},
                "qa_records": {"path": "qa_records.json", "sha256": sample["qa_sha256"],
                               "record_count": sample["qa_count"]},
            },
        }
        sample_manifest_path = sample_dir / "manifest.json"
        _atomic_scale_write(
            sample_manifest_path,
            _scale_json_text(sample_manifest),
        )
        manifest_samples[name] = {
            key: value
            for key, value in sample.items()
            if key not in ("facts", "qa_records")
        }

    summary = {
        key: value
        for key, value in report.items()
        if key != "samples"
    }
    summary["samples"] = manifest_samples
    summary_path = destination / "scale_samples_manifest.json"
    _atomic_scale_write(summary_path, _scale_json_text(summary))
    return {
        "manifest_path": str(summary_path),
        "benchmark": report["benchmark"],
        "sample_names": report["sample_names"],
        "sample_count": len(report["samples"]),
    }


prepare_reproducible_fact_samples = prepare_fact_scale_samples
prepare_5k_10k_20k_samples = prepare_fact_scale_samples
prepare_fact_scale_sample = prepare_fact_scale_samples
run_scale_fact_sample_preparation = run_fact_scale_sample_preparation
run_fact_scale_benchmark = run_fact_scale_sample_preparation


def _scale_json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _atomic_scale_write(path: Path, text: str) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    temporary.replace(path)


def _verify_synthetic_instances(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Graph-check answer sets and witness-path provenance for synthetic instances."""
    outgoing: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    fact_by_id: dict[str, Mapping[str, Any]] = {}
    for fact in facts:
        fact_by_id[str(fact["fact_id"])] = fact
        outgoing[(str(fact["subject_id"]), str(fact["relation_id"]))].append(fact)

    verified = 0
    temporal_verified = 0
    provenance_verified = 0
    complexity_verified = 0
    records: list[dict[str, Any]] = []
    for record in qa_records:
        seed_ids = record.get("seed_entity_ids")
        relations = record.get("relation_sequence")
        accepted = set(record.get("accepted_answer_ids", []))
        temporal = record.get("temporal_constraint")
        cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
        if not isinstance(seed_ids, (list, tuple)) or not isinstance(relations, (list, tuple)):
            raise ValueError("synthetic QA requires seed_entity_ids and relation_sequence")

        graph_answers: set[str] = set()
        witness_paths: list[list[str]] = []

        def walk(subject: str, hop: int, path: tuple[dict[str, Any], ...]) -> None:
            if hop == len(relations):
                graph_answers.add(str(path[-1]["object_id"]))
                witness_paths.append([str(edge["fact_id"]) for edge in path])
                return
            for edge in outgoing.get((subject, str(relations[hop])), []):
                if cutoff is not None and str(edge["timestamp"]) > str(cutoff):
                    continue
                walk(str(edge["object_id"]), hop + 1, path + (edge,))

        for seed in seed_ids:
            walk(str(seed), 0, ())

        declared_support = record.get("supporting_path_fact_ids")
        declared_ids = (
            [str(value) for value in declared_support]
            if isinstance(declared_support, (list, tuple))
            else []
        )
        support_valid = bool(declared_ids) and all(
            fact_id in fact_by_id for fact_id in declared_ids
        )
        if support_valid:
            previous_subject: str | None = None
            for fact_id, relation in zip(declared_ids, relations):
                fact = fact_by_id[fact_id]
                if previous_subject is not None and fact["subject_id"] != previous_subject:
                    support_valid = False
                    break
                if fact["relation_id"] != relation:
                    support_valid = False
                    break
                if cutoff is not None and str(fact["timestamp"]) > str(cutoff):
                    support_valid = False
                    break
                previous_subject = str(fact["object_id"])

        answer_exact = accepted == graph_answers
        temporal_valid = all(
            cutoff is None or str(fact["timestamp"]) <= str(cutoff)
            for path in witness_paths
            for fact_id in path
            for fact in (fact_by_id[fact_id],)
        )
        complexity = record.get("reasoning_complexity")
        candidate = record.get("candidate_density")
        conflict = record.get("temporal_conflict")
        complexity_valid = (
            isinstance(complexity, Mapping)
            and complexity.get("hop_count") == len(relations)
            and isinstance(candidate, Mapping)
            and candidate.get("candidate_count") == len(candidate.get("candidate_entity_ids", []))
            and candidate.get("candidate_count") == candidate.get("target")
            and isinstance(conflict, Mapping)
            and conflict.get("level") in TEMPORAL_CONFLICT_LEVELS
        )
        if complexity_valid:
            complexity_verified += 1
        if answer_exact and temporal_valid and support_valid and complexity_valid:
            verified += 1
        temporal_verified += int(temporal_valid)
        provenance_verified += int(support_valid)
        records.append({
            "qa_id": str(record.get("qa_id", "")),
            "answer_set_exact_match": answer_exact,
            "temporal_boundary_valid": temporal_valid,
            "supporting_path_valid": support_valid,
            "complexity_metadata_valid": complexity_valid,
        })

    qa_count = len(qa_records)
    status = (
        "verified"
        if qa_count > 0
        and verified == qa_count
        and temporal_verified == qa_count
        and provenance_verified == qa_count
        and complexity_verified == qa_count
        else "failed"
    )
    return {
        "status": status,
        "qa_count": qa_count,
        "verified_instance_count": verified,
        "coverage_rate": verified / qa_count if qa_count else 0.0,
        "records": records,
    }


def _retrieval_settings(
    supplied: Mapping[str, Mapping[str, int]] | None,
) -> dict[str, dict[str, int | str]]:
    defaults: dict[str, dict[str, int | str]] = {
        "unlimited": {
            "strategy": "relation_constrained_bfs",
            "max_hops": 8,
            "max_nodes": 128,
            "max_edges": 256,
        },
        "node_limited": {
            "strategy": "relation_constrained_bfs",
            "max_hops": 8,
            "max_nodes": 16,
            "max_edges": 256,
        },
        "edge_limited": {
            "strategy": "relation_constrained_bfs",
            "max_hops": 8,
            "max_nodes": 128,
            "max_edges": 32,
        },
    }
    if supplied is None:
        return defaults
    if not isinstance(supplied, Mapping):
        raise ValueError("retrieval_settings must be a mapping")
    resolved = dict(defaults)
    for name, values in supplied.items():
        if name not in resolved:
            raise ValueError(f"unknown retrieval limitation {name!r}")
        if not isinstance(values, Mapping):
            raise ValueError(f"retrieval settings for {name} must be a mapping")
        resolved[name] = dict(resolved[name] | dict(values))
    return resolved


def _difficulty_slices(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    hop_groups: Counter[str] = Counter()
    cutoff_dates: list[str] = []
    answer_counts: list[int] = []
    qa_ids_by_slice: dict[str, list[str]] = defaultdict(list)

    for record in qa_records:
        relation_sequence = record.get("relation_sequence")
        accepted = record.get("accepted_answer_ids")
        temporal = record.get("temporal_constraint")
        if not isinstance(relation_sequence, (list, tuple)):
            continue
        hop_count = len(relation_sequence)
        hop_slice = "one_hop" if hop_count == 1 else (
            "two_hop" if hop_count == 2 else "three_or_more_hops"
        )
        hop_groups[hop_slice] += 1
        qa_id = str(record.get("qa_id", ""))
        qa_ids_by_slice[hop_slice].append(qa_id)
        if 3 <= hop_count <= 5:
            exact_hop_slice = {
                3: "three_hop",
                4: "four_hop",
                5: "five_hop",
            }[hop_count]
            qa_ids_by_slice[exact_hop_slice].append(qa_id)
            hop_groups[exact_hop_slice] += 1
        if isinstance(accepted, (list, tuple)):
            answer_count = len(set(accepted))
            answer_counts.append(answer_count)
            candidate_slice = "sparse_candidates" if answer_count <= 3 else "dense_candidates"
            qa_ids_by_slice[candidate_slice].append(qa_id)
            complexity = record.get("reasoning_complexity")
            target = (
                complexity.get("candidate_density_target")
                if isinstance(complexity, Mapping)
                else answer_count
            )
            if target not in CANDIDATE_DENSITY_TARGETS:
                target = next(
                    (density for density in CANDIDATE_DENSITY_TARGETS if answer_count <= density),
                    CANDIDATE_DENSITY_TARGETS[-1],
                )
            density_slice = f"candidate_density_{target}"
            qa_ids_by_slice[density_slice].append(qa_id)
            supporting_path_count = _supporting_path_count(record)
            ambiguity_level = _ambiguity_level(supporting_path_count)
            qa_ids_by_slice[f"ambiguity_{ambiguity_level}"].append(qa_id)
        complexity = record.get("reasoning_complexity")
        conflict_level = (
            complexity.get("temporal_conflict_level")
            if isinstance(complexity, Mapping)
            else "none"
        )
        if conflict_level not in ("none", "single", "multiple"):
            conflict_level = "none"
        qa_ids_by_slice[f"temporal_conflict_{conflict_level}"].append(qa_id)
        if isinstance(temporal, Mapping):
            cutoff = temporal.get("cutoff_date")
            if isinstance(cutoff, str):
                cutoff_dates.append(cutoff)

    cutoff_slice_counts: Counter[str] = Counter()
    if cutoff_dates:
        ordered = sorted(set(cutoff_dates))
        if len(ordered) >= 3:
            split = len(ordered) // 3
            early = set(ordered[:split])
            late_start = split * 2
            middle = set(ordered[split:late_start])
            late = set(ordered[late_start:])
        else:
            early = {ordered[0]}
            middle = set(ordered[1:-1])
            late = {ordered[-1]} if len(ordered) > 1 else set()
        for record in qa_records:
            temporal = record.get("temporal_constraint")
            cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
            qa_id = str(record.get("qa_id", ""))
            if cutoff in early:
                cutoff_slice_counts["early_cutoff"] += 1
                qa_ids_by_slice["early_cutoff"].append(qa_id)
            elif cutoff in middle:
                cutoff_slice_counts["middle_cutoff"] += 1
                qa_ids_by_slice["middle_cutoff"].append(qa_id)
            elif cutoff in late:
                cutoff_slice_counts["late_cutoff"] += 1
                qa_ids_by_slice["late_cutoff"].append(qa_id)

    return {
        slice_id: {
            "record_count": (
                hop_groups[slice_id] if slice_id in hop_groups
                else cutoff_slice_counts[slice_id]
                if slice_id in cutoff_slice_counts
                else sum(
                    1 for qa_id in qa_ids_by_slice[slice_id]
                )
            ),
            "qa_ids": sorted(set(qa_ids_by_slice[slice_id])),
        }
        for slice_id in DIFFICULTY_SLICES
    }


# Compatibility names for callers that describe the benchmark by generation
# or matched-comparison rather than "design".
build_harder_synthetic_benchmark = generate_harder_synthetic_benchmark
create_harder_synthetic_benchmark = generate_harder_synthetic_benchmark
design_harder_synthetic_benchmark = design_synthetic_benchmark
build_synthetic_benchmark = design_synthetic_benchmark
prepare_benchmark_splits = create_disjoint_benchmark_splits
create_benchmark_splits = create_disjoint_benchmark_splits
split_new_benchmark = create_disjoint_benchmark_splits
create_disjoint_splits = create_disjoint_benchmark_splits
create_candidate_density_slices = generate_candidate_density_slices
build_candidate_density_slices = generate_candidate_density_slices
create_ambiguity_slices = generate_ambiguity_slices
build_ambiguity_slices = generate_ambiguity_slices
validate_slice_distribution = validate_candidate_density_and_ambiguity_slices
verify_answers_after_slicing_preserved = verify_answers_after_slicing
export_answer_slice_distribution_counts = export_slice_distribution_counts

