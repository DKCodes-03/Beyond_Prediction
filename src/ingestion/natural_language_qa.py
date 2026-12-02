"""Natural-language paraphrase templates for temporal QA questions."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


TEMPLATE_VERSION = "natural-language-temporal-qa-v2"

PARAPHRASE_FAMILIES = (
    "direct",
    "evidence_focused",
    "clue_style",
)

QUESTION_TYPES = (
    "one_hop",
    "two_hop",
    "multi_hop",
    "temporal_conflict",
)

TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "direct": {
        "one_hop": (
            "Which entity was related to {subject} by the historical action \"{relation_chain}\" in evidence available by {cutoff}?",
            "In the record set through {cutoff}, identify the entity for which the action \"{relation_chain}\" with {subject} is documented.",
            "Which entity performed or received the historical action \"{relation_chain}\" with {subject} by {cutoff}?",
        ),
        "two_hop": (
            "Which entity received or took part in \"{relation_2}\" after an entity had \"{relation_1}\" {subject}, using evidence available by {cutoff}?",
            "Identify the entity that was the result of \"{relation_2}\" from a nation that had \"{relation_1}\" {subject} before {cutoff}.",
            "Which country was reached when an entity that had \"{relation_1}\" {subject} subsequently engaged in \"{relation_2}\", as of {cutoff}?",
        ),
        "multi_hop": (
            "Starting with {subject}, follow the historical actions \"{relation_chain}\" and identify the resulting entity using evidence available by {cutoff}?",
            "In evidence through {cutoff}, follow from {subject} using the historical actions \"{relation_chain}\" and identify the resulting entity.",
            "Which entity results from {subject} through the historical actions \"{relation_chain}\" when evidence is restricted to {cutoff}?",
        ),
        "temporal_conflict": (
            "Which entity is connected to {subject} by the historical action \"{relation_chain}\" according to evidence no later than {cutoff}, when later conflicting records are excluded?",
            "Resolve competing historical records for {subject} and identify the entity supported by the action \"{relation_chain}\" through {cutoff}.",
            "Which entity remains supported for {subject} under action \"{relation_chain}\" at the {cutoff} cutoff, despite conflicting later evidence?",
        ),
    },
    "evidence_focused": {
        "one_hop": (
            "For evidence dated on or before {cutoff}, which entity is involved with {subject} in the action \"{relation_chain}\"?",
            "Considering historical records through {cutoff}, identify the entity involved in \"{relation_chain}\" with {subject}.",
            "Which entity is supported for {subject} by historical evidence of \"{relation_chain}\" available through {cutoff}?",
        ),
        "two_hop": (
            "Based on evidence through {cutoff}, identify the entity that engaged in \"{relation_2}\" after an entity had \"{relation_1}\" {subject}.",
            "Using historical records available no later than {cutoff}, find the entity reached after \"{relation_1}\" {subject} and subsequent \"{relation_2}\".",
            "Which entity is supported for {subject} by evidence of \"{relation_1}\" followed by \"{relation_2}\" through {cutoff}?",
        ),
        "multi_hop": (
            "Based on evidence through {cutoff}, follow \"{relation_chain}\" from {subject} and identify the resulting entity.",
            "Using historical records available no later than {cutoff}, follow \"{relation_chain}\" beginning with {subject}.",
            "Which entity is supported for {subject} by the historical actions \"{relation_chain}\" restricted to records through {cutoff}?",
        ),
        "temporal_conflict": (
            "Which entity does the historical evidence support for {subject} as of {cutoff}, when later conflicting records are excluded?",
            "At the {cutoff} cutoff, resolve the competing historical records for {subject} and name the supported associated entity.",
            "Using only records no later than {cutoff}, determine the entity supported for {subject} despite conflicting historical alternatives.",
        ),
    },
    "clue_style": {
        "one_hop": (
            "What entity took part in \"{relation_chain}\" with {subject} according to evidence available by {cutoff}?",
            "A historical clue starts with {subject}. Which entity took part in \"{relation_chain}\" using evidence through {cutoff}?",
            "Given the clue rooted at {subject}, identify the entity involved in \"{relation_chain}\" under the {cutoff} cutoff.",
        ),
        "two_hop": (
            "Trace the clue: an entity \"{relation_1}\" {subject}, and later \"{relation_2}\" another entity. Who was the second entity by {cutoff}?",
            "The clue begins with {subject}. It involves an entity that \"{relation_1}\" {subject} and later \"{relation_2}\" the answer. Who is the answer by {cutoff}?",
            "Solve the clue using evidence no later than {cutoff}: one entity \"{relation_1}\" {subject}, then it \"{relation_2}\" another country.",
        ),
        "multi_hop": (
            "Trace the clue from {subject} through \"{relation_chain}\" and find the resulting entity by {cutoff}.",
            "The clue begins with {subject}. Follow \"{relation_chain}\" and find the resulting entity through {cutoff}.",
            "Solve the clue rooted at {subject} using \"{relation_chain}\" and records no later than {cutoff}.",
        ),
        "temporal_conflict": (
            "Trace the clue from {subject}, but stop at {cutoff}; which ending entity remains supported?",
            "Several alternatives arise from {subject}. Apply the {cutoff} cutoff and select the supported endpoint.",
            "Resolve the conflicting clues rooted at {subject} using evidence only through {cutoff}.",
        ),
    },
}


def _question_type(record: Mapping[str, Any]) -> str:
    relations = record.get("relation_sequence", [])
    temporal = record.get("temporal_conflict")
    if isinstance(temporal, Mapping) and temporal.get("present") is True:
        return "temporal_conflict"
    hop_count = len(relations) if isinstance(relations, (list, tuple)) else 0
    if hop_count == 1:
        return "one_hop"
    if hop_count == 2:
        return "two_hop"
    return "multi_hop"


def _labels(record: Mapping[str, Any]) -> tuple[str, str | None, str, str, str]:
    seed_ids = record.get("seed_entity_ids")
    seed = seed_ids[0] if isinstance(seed_ids, (list, tuple)) and seed_ids else "the starting entity"
    seed = str(seed)
    subject = record.get("seed_entity_label")
    if not isinstance(subject, str) or not subject.strip():
        subject = seed
    temporal = record.get("temporal_constraint")
    cutoff = temporal.get("cutoff_date") if isinstance(temporal, Mapping) else None
    relation_ids = record.get("relation_sequence", [])
    relation_labels = record.get("relation_labels")
    if not isinstance(relation_labels, Mapping):
        relation_labels = record.get("relation_semantic_labels")
    if not isinstance(relation_labels, Mapping):
        relation_labels = {}
    semantic_relations = [
        str(relation_labels.get(str(relation), relation)).strip()
        if isinstance(relation_labels, Mapping)
        else str(relation).strip()
        for relation in relation_ids
    ]
    relation_chain = " then ".join(
        label for label in semantic_relations if label
    ) or "the documented historical relationship"
    return (
        subject,
        str(cutoff) if cutoff else "the declared cutoff",
        relation_chain,
        semantic_relations[0] if semantic_relations else "participated with",
        semantic_relations[1] if len(semantic_relations) > 1 else (
            semantic_relations[0] if semantic_relations else "was historically connected to"
        ),
    )


def design_paraphrase_templates() -> dict[str, Any]:
    """Return the versioned, multi-family paraphrase template registry."""
    canonical = json.dumps(
        TEMPLATES, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return {
        "status": "designed",
        "dataset_version": TEMPLATE_VERSION,
        "template_version": TEMPLATE_VERSION,
        "template_families": list(PARAPHRASE_FAMILIES),
        "question_types": list(QUESTION_TYPES),
        "templates": {family: dict(TEMPLATES[family]) for family in PARAPHRASE_FAMILIES},
        "family_variant_counts": {
            family: {
                question_type: len(variants)
                for question_type, variants in TEMPLATES[family].items()
            }
            for family in PARAPHRASE_FAMILIES
        },
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "human_check": {
            "required": True,
            "status": "pending",
            "instructions": (
                "Approve only if graph relation identifiers are absent, hop counts "
                "are not explicit, the question is readable and describes a meaningful "
                "historical relationship, the answer set is unchanged, temporal "
                "constraints are preserved, and the task can be described without the "
                "graph schema."
            ),
        },
        "forbidden_graph_content": [
            "relation_id",
            "relation_sequence",
            "supporting_path_fact_ids",
            "accepted_supporting_paths",
        ],
    }


def render_paraphrase(
    record: Mapping[str, Any],
    family: str,
    variant_index: int = 0,
) -> str:
    """Render one template without exposing graph IDs or direct relation identifiers."""
    if family not in TEMPLATES:
        raise ValueError("unknown paraphrase template family")
    question_type = _question_type(record)
    variants = TEMPLATES[family][question_type]
    if isinstance(variant_index, bool) or not isinstance(variant_index, int):
        raise ValueError("variant_index must be a non-negative integer")
    if variant_index < 0:
        raise ValueError("variant_index must be a non-negative integer")
    subject, cutoff, relation_chain, relation_1, relation_2 = _labels(record)
    return variants[variant_index % len(variants)].format(
        subject=subject,
        cutoff=cutoff,
        relation_chain=relation_chain,
        relation_1=relation_1,
        relation_2=relation_2,
    ).strip()


def generate_natural_language_paraphrases(
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 84,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate deterministic family realizations for every QA record."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    if not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    selected_families = (
        list(PARAPHRASE_FAMILIES)
        if families is None
        else [str(family) for family in families]
    )
    if not selected_families:
        raise ValueError("families must contain at least one template family")
    for family in selected_families:
        if family not in TEMPLATES:
            raise ValueError(f"unknown paraphrase template family: {family}")

    rng = random.Random(seed)
    generated: list[dict[str, Any]] = []
    for record_index, source in enumerate(qa_records):
        if not isinstance(source, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        record = dict(source)
        original_answers = [
            str(answer) for answer in record.get("accepted_answer_ids", [])
        ]
        realizations: dict[str, str] = {}
        for family in selected_families:
            variant_index = rng.randrange(
                len(TEMPLATES[family][_question_type(record)])
            )
            realizations[family] = render_paraphrase(
                record, family, variant_index
            )
        record["original_question"] = record.get("question")
        record["paraphrased_question"] = realizations
        record["paraphrase_template_version"] = TEMPLATE_VERSION
        record["answer_set_before_paraphrase"] = list(original_answers)
        record["paraphrase_template_generation"] = {
            "seed": seed,
            "families": selected_families,
        }
        record["accepted_answer_ids"] = original_answers
        generated.append(record)

    sample_size = min(12, len(generated))
    rng = random.Random(seed)
    sample_indices = sorted(rng.sample(range(len(generated)), sample_size))
    registry = design_paraphrase_templates()
    return {
        "status": "generated",
        "dataset_version": TEMPLATE_VERSION,
        "seed": seed,
        "template_registry": registry,
        "qa_records": generated,
        "human_check_sample": [
            {
                "qa_id": generated[index].get("qa_id"),
                "question_type": _question_type(generated[index]),
                "realizations": generated[index]["paraphrased_question"],
                "accepted_answer_ids": generated[index]["accepted_answer_ids"],
            }
            for index in sample_indices
        ],
    }


def generate_multiple_linguistic_realizations(
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 85,
    realizations_per_family: int = 3,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate a deterministic list of linguistic realizations for every QA record."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        isinstance(realizations_per_family, bool)
        or not isinstance(realizations_per_family, int)
        or realizations_per_family < 1
    ):
        raise ValueError("realizations_per_family must be a positive integer")
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    if not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")

    selected_families = (
        list(PARAPHRASE_FAMILIES)
        if families is None
        else [str(family) for family in families]
    )
    if not selected_families:
        raise ValueError("families must contain at least one template family")
    for family in selected_families:
        if family not in TEMPLATES:
            raise ValueError(f"unknown paraphrase template family: {family}")

    generated: list[dict[str, Any]] = []
    for record_index, source in enumerate(qa_records):
        if not isinstance(source, Mapping):
            raise ValueError(f"QA record {record_index} must be a mapping")
        record = dict(source)
        original_answers = [
            str(answer) for answer in record.get("accepted_answer_ids", [])
        ]
        lists: dict[str, list[str]] = {}
        family_selected: dict[str, str] = {}
        rng = random.Random(seed + record_index)
        for family in selected_families:
            variants = TEMPLATES[family][_question_type(record)]
            first_variant = rng.randrange(len(variants))
            realization_texts = [
                render_paraphrase(record, family, first_variant + offset)
                for offset in range(realizations_per_family)
            ]
            # Preserve a representative realization for compatibility with Task 84.
            unique_realizations = list(dict.fromkeys(realization_texts))
            lists[family] = realization_texts
            family_selected[family] = realization_texts[0]

        record["original_question"] = record.get("question")
        record["linguistic_realizations"] = lists
        record["linguistic_realization_count"] = (
            len(selected_families) * realizations_per_family
        )
        record["paraphrased_question"] = family_selected
        record["paraphrase_template_version"] = TEMPLATE_VERSION
        record["linguistic_realization_version"] = "linguistic-realizations-v1"
        record["answer_set_before_realization"] = list(original_answers)
        record["answer_set_before_paraphrase"] = list(original_answers)
        record["accepted_answer_ids"] = original_answers
        record["linguistic_realization_generation"] = {
            "seed": seed,
            "realizations_per_family": realizations_per_family,
            "families": selected_families,
        }
        generated.append(record)

    validation = validate_semantic_equivalence(generated)
    distribution = export_realization_distribution_statistics(generated)
    return {
        "status": "generated",
        "dataset_version": TEMPLATE_VERSION,
        "seed": seed,
        "template_registry": design_paraphrase_templates(),
        "qa_records": generated,
        "semantic_equivalence": validation,
        "distribution_statistics": distribution,
    }


def validate_semantic_equivalence(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate answer, cutoff, relation-label, and graph-content equivalence."""
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    record_reports: list[dict[str, Any]] = []
    errors: list[str] = []
    valid_count = 0

    for index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            errors.append(f"QA record {index}: expected a mapping")
            continue
        record_errors: list[str] = []
        realizations = record.get("linguistic_realizations")
        if not isinstance(realizations, Mapping) or not realizations:
            realizations = {}
            if isinstance(record.get("paraphrased_question"), Mapping):
                realizations = {
                    family: [question]
                    for family, question in record["paraphrased_question"].items()
                }
        answers = [
            str(answer) for answer in record.get("accepted_answer_ids", [])
        ]
        if not isinstance(record.get("accepted_answer_ids"), (list, tuple)):
            record_errors.append("missing accepted_answer_ids")
        relations = record.get("relation_sequence")
        if not isinstance(relations, (list, tuple)) or not relations:
            record_errors.append("missing relation_sequence")
        before = record.get("answer_set_before_realization")
        if before is None:
            before = record.get("answer_set_before_paraphrase")
        if before is not None and set(answers) != {
            str(answer) for answer in before
        }:
            record_errors.append("accepted answer set changed during realization")

        temporal = record.get("temporal_constraint")
        cutoff = (
            str(temporal.get("cutoff_date"))
            if isinstance(temporal, Mapping) and temporal.get("cutoff_date")
            else None
        )
        relation_labels = record.get("relation_labels")
        if not isinstance(relation_labels, Mapping):
            record_errors.append("missing semantic relation_labels")
        else:
            for relation in record.get("relation_sequence", []):
                label = relation_labels.get(str(relation))
                if not isinstance(label, str) or not label.strip():
                    record_errors.append(
                        f"missing semantic label for relation identifier {relation}"
                    )

        if not realizations:
            record_errors.append("missing linguistic realizations")
        for family, texts in realizations.items():
            if not isinstance(texts, (list, tuple)) or not texts:
                record_errors.append(f"{family}: realization list is empty")
                continue
            for realization in texts:
                if not isinstance(realization, str) or not realization.strip():
                    record_errors.append(f"{family}: realization is empty")
                    continue
                if cutoff is not None and cutoff not in realization:
                    record_errors.append(
                        f"{family}: temporal cutoff {cutoff} is not preserved"
                    )
                if "relation_sequence" in realization or "supporting_path_fact_ids" in realization:
                    record_errors.append(f"{family}: exposes graph metadata")
                lowered = realization.lower()
                if any(
                    term in lowered
                    for term in (
                        "hop", "hops", "step", "steps", "stage", "stages",
                        "two-part", "multi-stage", "one-stage", "chain",
                        "hop count",
                    )
                ):
                    record_errors.append(
                        f"{family}: explicitly states a hop count or chain structure"
                    )
                for relation in record.get("relation_sequence", []):
                    relation_text = str(relation).strip()
                    if relation_text and relation_text in realization:
                        record_errors.append(
                            f"{family}: exposes relation identifier {relation_text}"
                        )

        status = "verified" if not record_errors else "failed"
        if status == "verified":
            valid_count += 1
        else:
            errors.extend(
                f"QA record {index}: {error}" for error in record_errors
            )
        record_reports.append({
            "qa_id": record.get("qa_id"),
            "status": status,
            "errors": record_errors,
        })

    return {
        "status": "verified" if not errors else "failed",
        "version": "linguistic-realizations-v1",
        "record_count": len(qa_records),
        "valid_record_count": valid_count,
        "errors": errors,
        "records": record_reports,
    }


def export_realization_distribution_statistics(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize realization counts and linguistic-family distributions."""
    if isinstance(qa_records, Mapping):
        qa_records = qa_records.get("qa_records", [])
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")

    family_counts = {family: 0 for family in PARAPHRASE_FAMILIES}
    question_type_counts = {question_type: 0 for question_type in QUESTION_TYPES}
    realization_text_count = 0
    unique_realizations = 0
    seen_texts: set[str] = set()
    for record in qa_records:
        if not isinstance(record, Mapping):
            raise ValueError("every QA record must be a mapping")
        question_type_counts[_question_type(record)] = (
            question_type_counts[_question_type(record)] + 1
        )
        realizations = record.get("linguistic_realizations")
        if not isinstance(realizations, Mapping):
            realizations = record.get("paraphrased_question")
        if not isinstance(realizations, Mapping):
            continue
        for family, texts in realizations.items():
            if family in family_counts:
                values = texts if isinstance(texts, (list, tuple)) else [texts]
                family_counts[family] += len(values)
                for text in values:
                    if isinstance(text, str) and text.strip():
                        realization_text_count += 1
                        if text not in seen_texts:
                            unique_realizations += 1
                            seen_texts.add(text)

    return {
        "status": "exported",
        "qa_record_count": len(qa_records),
        "realization_count": realization_text_count,
        "unique_realization_count": unique_realizations,
        "uniqueness_fraction": (
            unique_realizations / realization_text_count
            if realization_text_count
            else 0.0
        ),
        "family_counts": family_counts,
        "question_type_counts": question_type_counts,
    }


# Concise aliases for task-facing and external callers.
generate_linguistic_realizations = generate_multiple_linguistic_realizations
generate_deterministic_linguistic_realizations = generate_multiple_linguistic_realizations
export_linguistic_realization_distribution = export_realization_distribution_statistics
export_realization_distribution = export_realization_distribution_statistics
export_realization_stats = export_realization_distribution_statistics
validate_linguistic_realizations = validate_semantic_equivalence


def validate_natural_language_templates(
    qa_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate answer preservation and absence of graph identifiers in realizations."""
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    record_reports: list[dict[str, Any]] = []
    valid_count = 0
    errors: list[str] = []

    for index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            errors.append(f"QA record {index}: expected a mapping")
            continue
        record_errors: list[str] = []
        realizations = record.get("paraphrased_question")
        relations = record.get("relation_sequence")
        relation_labels = record.get("relation_labels")
        if not isinstance(relations, (list, tuple)) or not relations:
            record_errors.append("missing relation_sequence")
        if not isinstance(relation_labels, Mapping):
            record_errors.append("missing semantic relation_labels")
        else:
            for relation in relations if isinstance(relations, (list, tuple)) else []:
                label = relation_labels.get(str(relation))
                if not isinstance(label, str) or not label.strip():
                    record_errors.append(
                        f"missing semantic label for relation identifier {relation}"
                    )
        accepted_answers = [
            str(answer) for answer in record.get("accepted_answer_ids", [])
        ]
        answers_before = record.get("answer_set_before_paraphrase")
        if answers_before is not None:
            before_answers = [str(answer) for answer in answers_before]
            if set(accepted_answers) != set(before_answers):
                record_errors.append("accepted answer set changed during paraphrasing")
        temporal = record.get("temporal_constraint")
        cutoff = (
            str(temporal.get("cutoff_date"))
            if isinstance(temporal, Mapping) and temporal.get("cutoff_date")
            else None
        )
        if not isinstance(realizations, Mapping) or not realizations:
            record_errors.append("missing paraphrased_question realizations")
        else:
            for family, question in realizations.items():
                if not isinstance(question, str) or not question.strip():
                    record_errors.append(f"{family}: realization is empty")
                    continue
                if cutoff is not None and cutoff not in question:
                    record_errors.append(
                        f"{family}: temporal cutoff {cutoff} is not preserved"
                    )
                if "relation_sequence" in question or "supporting_path_fact_ids" in question:
                    record_errors.append(f"{family}: exposes graph metadata")
                lowered = question.lower()
                explicit_hop_terms = (
                    "hop", "hops", "step", "steps", "stage", "stages",
                    "two-part", "multi-stage", "one-stage", "chain",
                    "hop count",
                )
                if any(term in lowered for term in explicit_hop_terms):
                    record_errors.append(f"{family}: explicitly states a hop count or chain structure")
                relations = record.get("relation_sequence")
                if isinstance(relations, (list, tuple)):
                    for relation in relations:
                        relation_text = str(relation).strip()
                        if relation_text and relation_text in question:
                            record_errors.append(
                                f"{family}: exposes relation identifier {relation_text}"
                            )
        if not isinstance(record.get("accepted_answer_ids"), (list, tuple)):
            record_errors.append("missing accepted_answer_ids")
        if record_errors:
            errors.extend(
                f"QA record {index}: {error}" for error in record_errors
            )
        else:
            valid_count += 1
        record_reports.append({
            "qa_id": record.get("qa_id"),
            "status": "verified" if not record_errors else "failed",
            "errors": record_errors,
        })

    status = "verified" if not errors else "failed"
    return {
        "status": status,
        "template_version": TEMPLATE_VERSION,
        "record_count": len(qa_records),
        "valid_record_count": valid_count,
        "errors": errors,
        "records": record_reports,
    }


def _task84_review_fixture() -> list[dict[str, Any]]:
    """Create one representative review row for every question type and family."""
    records: list[dict[str, Any]] = []
    definitions = (
        (
            "one_hop",
            "Syria",
            ["Consult"],
            {"Consult": "consulted with"},
            "Which country consulted with Syria before 2013?",
            ["Turkey"],
            "2013-01-01",
        ),
        (
            "two_hop",
            "Syria",
            ["Consult", "Provide Aid"],
            {"Consult": "consulted with", "Provide Aid": "provided aid to"},
            "Which country received aid from a nation that had previously consulted with Syria before 2013?",
            ["Qatar"],
            "2013-12-31",
        ),
        (
            "multi_hop",
            "Syria",
            ["Make Statement", "Appeal", "Express Intent To Cooperate"],
            {
                "Make Statement": "made a statement to",
                "Appeal": "appealed to",
                "Express Intent To Cooperate": "expressed intent to cooperate with",
            },
            "Which country is connected to Syria through a sequence of statements, appeals, and cooperation before 2013?",
            ["Egypt"],
            "2013-12-31",
        ),
        (
            "temporal_conflict",
            "Syria",
            ["Provide Aid"],
            {"Provide Aid": "provided aid to"},
            "Which country received aid from Syria according to evidence available before 2013, excluding later reports?",
            ["Jordan"],
            "2013-01-01",
        ),
    )
    for index, (
        question_type,
        seed,
        relations,
        relation_labels,
        fixture_question,
        accepted_answers,
        cutoff,
    ) in enumerate(definitions):
        record: dict[str, Any] = {
            "qa_id": f"task84_review_{index + 1:02d}",
            "seed_entity_ids": [seed],
            "seed_entity_label": seed,
            "relation_sequence": relations,
            "relation_labels": relation_labels,
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": cutoff,
            },
            "accepted_answer_ids": accepted_answers,
            "question": fixture_question,
        }
        if question_type == "temporal_conflict":
            record["temporal_conflict"] = {
                "present": True,
                "conflict_count": 1,
            }
        records.append(record)
    return records


def export_template_review_bundle(
    output_dir: str | Path,
    qa_records: Sequence[Mapping[str, Any]] | None = None,
    *,
    seed: int = 84,
) -> dict[str, Any]:
    """Export a human-review JSON and Markdown bundle for Task 84 templates."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    records = (
        _task84_review_fixture()
        if qa_records is None
        else [dict(record) for record in qa_records]
    )
    generated = generate_natural_language_paraphrases(records, seed=seed)
    validation = validate_natural_language_templates(generated["qa_records"])
    if validation["status"] != "verified":
        raise ValueError("generated Task 84 realizations failed validation")

    review_items = []
    for sample in generated["human_check_sample"] or [
        {
            "qa_id": record["qa_id"],
            "question_type": _question_type(record),
            "realizations": record["paraphrased_question"],
            "accepted_answer_ids": record["accepted_answer_ids"],
        }
        for record in generated["qa_records"]
    ]:
        review_items.append({
            **sample,
            "review_status": "pending",
            "graph_relation_identifiers_absent": None,
            "hop_counts_not_explicit": None,
            "human_readable": None,
            "meaningful_historical_relationship": None,
            "answer_set_unchanged": None,
            "temporal_constraints_preserved": None,
            "task_describable_without_graph_schema": None,
            "reviewer_notes": "",
        })

    review = {
        "status": "pending_human_review",
        "template_version": TEMPLATE_VERSION,
        "seed": seed,
        "template_registry_sha256": generated["template_registry"]["sha256"],
        "review_instructions": (
            "For each item, set all seven acceptance fields to true or false, "
            "add reviewer_notes, and set review_status to approved or rejected."
        ),
        "review_items": review_items,
        "automated_validation": validation,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "task84_template_review.json"
    markdown_path = destination / "task84_template_review.md"
    json_path.write_text(
        json.dumps(review, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Task 84 Human Template Review",
        "",
        f"- Status: `{review['status']}`",
        f"- Template version: `{TEMPLATE_VERSION}`",
        f"- Deterministic seed: `{seed}`",
        f"- Registry SHA-256: `{review['template_registry_sha256']}`",
        "",
        "For each item, replace `pending` and enter `true`/`false` for each "
        "semantic check.",
        "",
    ]
    for item in review_items:
        lines.extend([
            f"## {item['qa_id']} - {item['question_type']}",
            "",
            f"- Accepted answers: `{', '.join(item['accepted_answer_ids'])}`",
            "- Review status: `pending`",
            "- 1. Graph relation identifiers absent: `pending`",
            "- 2. Hop counts not explicitly stated: `pending`",
            "- 3. Question understandable to a human reader: `pending`",
            "- 4. Meaningful historical relationship described: `pending`",
            "- 5. Answer set remains unchanged: `pending`",
            "- 6. Temporal constraints preserved: `pending`",
            "- 7. Task describable without the graph schema: `pending`",
            "- Reviewer notes:",
            "",
        ])
        for family, realization in item["realizations"].items():
            lines.append(f"  - **{family}:** {realization}")
        lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "status": "pending_human_review",
        "template_version": TEMPLATE_VERSION,
        "seed": seed,
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "markdown_sha256": hashlib.sha256(markdown_path.read_bytes()).hexdigest(),
        "review_item_count": len(review_items),
    }


def record_template_human_review(
    json_path: str | Path,
    decisions: Sequence[Mapping[str, Any]],
    *,
    reviewer: str,
) -> dict[str, Any]:
    """Apply a reviewed decision set and mark the bundle approved only if complete."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer must be a non-empty string")
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    review = json.loads(path.read_text(encoding="utf-8"))

    by_id = {
        str(decision["qa_id"]): decision
        for decision in decisions
        if isinstance(decision, Mapping) and decision.get("qa_id") is not None
    }
    expected_ids = {
        str(item["qa_id"]) for item in review["review_items"]
    }
    if set(by_id) != expected_ids:
        raise ValueError("human review decisions must cover every review item exactly once")

    all_approved = True
    for item in review["review_items"]:
        decision = by_id[str(item["qa_id"])]
        status = decision.get("review_status")
        criteria = (
            "graph_relation_identifiers_absent",
            "hop_counts_not_explicit",
            "human_readable",
            "meaningful_historical_relationship",
            "answer_set_unchanged",
            "temporal_constraints_preserved",
            "task_describable_without_graph_schema",
        )
        if status not in ("approved", "approved_with_comments", "rejected"):
            raise ValueError(
                "review_status must be approved, approved_with_comments, or rejected"
            )
        if status not in ("approved", "approved_with_comments") or any(
            decision.get(field) is not True for field in criteria
        ):
            all_approved = False
        item.update({
            "review_status": status,
            **{field: decision.get(field) for field in criteria},
            "reviewer_notes": str(decision.get("reviewer_notes", "")),
        })
    has_comments = any(
        item["review_status"] == "approved_with_comments"
        for item in review["review_items"]
    )
    review["status"] = (
        "approved_with_comments"
        if all_approved and has_comments
        else "approved"
        if all_approved
        else "reviewed_with_rejections"
    )
    review["reviewer"] = reviewer.strip()
    review["human_check"] = {
        "status": "verified" if all_approved else "failed",
        "reviewed_item_count": len(review["review_items"]),
    }
    path.write_text(
        json.dumps(review, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return review


# Compatibility names for task-oriented imports.
design_natural_language_templates = design_paraphrase_templates
generate_paraphrase_templates = generate_natural_language_paraphrases
validate_paraphrase_templates = validate_natural_language_templates
