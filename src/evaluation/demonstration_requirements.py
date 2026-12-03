"""Task 115: requirements and UI contracts for the interactive demonstration."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
TASK115_VERSION = "task115-interactive-demonstration-v1"

SUPPORTED_QUERY_TYPES = (
    "one_hop",
    "two_hop",
    "multi_hop",
    "temporal_conflict",
)


def resolve_supported_query(
    qa_record: Mapping[str, Any] | None = None,
    *,
    question: str | None = None,
) -> dict[str, Any]:
    """Resolve a supported synthetic QA record to retrieval seed inputs.

    Arbitrary natural-language parsing is intentionally unsupported.  The
    service must obtain seed entities and ordered relations explicitly from a
    synthetic QA record or structured form fields.
    """
    if qa_record is not None:
        if not isinstance(qa_record, Mapping):
            raise ValueError("qa_record must be a mapping")
        seed_entity_ids = qa_record.get("seed_entity_ids")
        relation_sequence = qa_record.get("relation_sequence")
        temporal = qa_record.get("temporal_constraint")
        if not isinstance(seed_entity_ids, (list, tuple)) or not seed_entity_ids:
            raise ValueError("qa_record must contain seed_entity_ids")
        if not isinstance(relation_sequence, (list, tuple)) or not relation_sequence:
            raise ValueError("qa_record must contain relation_sequence")
        if not isinstance(temporal, Mapping):
            raise ValueError("qa_record must contain temporal_constraint")
        cutoff = temporal.get("cutoff_date")
        if not isinstance(cutoff, str) or not cutoff.strip():
            raise ValueError("qa_record temporal_constraint must contain cutoff_date")

        relations = [str(value) for value in relation_sequence]
        hop_count = len(relations)
        query_type = (
            "temporal_conflict"
            if isinstance(qa_record.get("temporal_conflict"), Mapping)
            and qa_record["temporal_conflict"].get("present") is True
            else "one_hop"
            if hop_count == 1
            else "two_hop"
            if hop_count == 2
            else "multi_hop"
        )
        return {
            "status": "resolved",
            "query_type": query_type,
            "supported": True,
            "natural_language_support": False,
            "question": (
                str(question).strip()
                if isinstance(question, str) and question.strip()
                else qa_record.get("question")
            ),
            "seed_entity_ids": [str(value) for value in seed_entity_ids],
            "relation_sequence": relations,
            "cutoff": cutoff,
        }

    if isinstance(question, str) and question.strip():
        raise ValueError(
            "arbitrary natural-language questions require an explicit structured "
            "qa_record and are not supported for retrieval"
        )
    raise ValueError("qa_record or question must be provided")


def build_task115_requirements(
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Build the Task 115 demonstration requirements manifest."""
    del root
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "defined",
        "task": 115,
        "title": "Interactive Demonstration Requirements",
        "requirements_version": TASK115_VERSION,
        "scope": {
            "initial_demo": (
                "Temporal retrieval, reasoning, and explanations on supported "
                "synthetic and document-derived data only."
            ),
            "natural_language_policy": (
                "Synthetic templates and explicit structured inputs are supported. "
                "Arbitrary natural-language questions are not claimed until "
                "retrieval and language-understanding support is implemented."
            ),
        },
        "user_workflows": [
            {
                "id": "submit_query",
                "name": "Submit a supported temporal query",
                "steps": [
                    "Select dataset and graph version.",
                    "Choose a synthetic query template or enter a prepared question.",
                    "Select seed entity/entities and ordered relations.",
                    "Provide or confirm the temporal cutoff.",
                    "Submit and inspect status before visual evidence.",
                ],
            },
            {
                "id": "inspect_evidence",
                "name": "Inspect retrieved evidence",
                "steps": [
                    "Review entity and relation counts.",
                    "Filter or inspect nodes and timestamped edges.",
                    "Open visible provenance and source document links.",
                ],
            },
            {
                "id": "compare_models",
                "name": "Compare baseline and SELR",
                "steps": [
                    "Select two compatible saved checkpoints.",
                    "Verify graph, cutoff, and retrieval settings are identical.",
                    "Compare answer, explanation, support, and diagnostics panels.",
                ],
            },
            {
                "id": "diagnose_failure",
                "name": "Diagnose retrieval and reasoning outcomes",
                "steps": [
                    "Review candidate count, limits, recall, and supporting paths.",
                    "Distinguish retrieval, reasoning, explanation, and unknown states.",
                    "Open the reproducible representative example.",
                ],
            },
        ],
        "supported_query_types": list(SUPPORTED_QUERY_TYPES),
        "views": [
            {
                "id": "query",
                "name": "Question submission",
                "required": [
                    "dataset selection",
                    "graph version",
                    "question text",
                    "seed entity selection",
                    "ordered relation selection",
                    "temporal cutoff",
                    "compatibility and validation errors",
                ],
            },
            {
                "id": "evidence",
                "name": "Retrieved evidence",
                "required": [
                    "entities",
                    "timestamped relations",
                    "visible provenance",
                    "interactive node and edge inspection",
                    "retrieval limits",
                ],
            },
            {
                "id": "reasoning",
                "name": "Temporal reasoning paths",
                "required": [
                    "available supporting paths",
                    "temporal order",
                    "edge provenance",
                    "verified support label only when available",
                    "graph-derived or annotated label",
                ],
            },
            {
                "id": "answer",
                "name": "Answer",
                "required": [
                    "answer set or unavailable state",
                    "answer status",
                    "checkpoint and graph identifiers",
                ],
            },
            {
                "id": "explanation",
                "name": "Explanation",
                "required": [
                    "explanation text separately from answer",
                    "provenance",
                    "supported, unsupported, unverified, unavailable status",
                    "metrics when available",
                ],
            },
            {
                "id": "comparison",
                "name": "Baseline versus SELR",
                "required": [
                    "compatible model selection",
                    "identical query and retrieval settings",
                    "side-by-side answer and explanation states",
                ],
            },
            {
                "id": "diagnostics",
                "name": "Retrieval diagnostics",
                "required": [
                    "candidate count",
                    "retrieval limits",
                    "candidate recall",
                    "supporting-path coverage",
                    "failure classification or unknown",
                ],
            },
        ],
        "backend_api": {
            "base_path": "/api",
            "question_resolution": {
                "method": "POST",
                "path": "/api/query",
                "request": {
                    "question": "string",
                    "dataset_id": "string",
                    "graph_version": "string",
                    "checkpoint_id": "string",
                    "temporal_cutoff": "ISO-8601 date, optional",
                    "seed_entity_ids": "array of strings, optional for prepared query",
                    "relation_sequence": "array of strings, optional for prepared query",
                    "qa_record_id": "string, optional",
                },
                "response": {
                    "status": "success | unavailable | incompatible | error",
                    "answer": "array or null",
                    "answer_status": "available | unavailable | unsupported",
                    "entities": "array",
                    "timestamped_relations": "array",
                    "paths": "array",
                    "provenance": "object or null",
                    "explanation": "object or null",
                    "explanation_status": (
                        "available | unsupported | unverified | unavailable"
                    ),
                    "diagnostics": "object",
                    "cutoff_resolution": "object",
                },
            },
            "capabilities": {
                "method": "GET",
                "path": "/api/capabilities",
                "response": [
                    "datasets",
                    "graph_versions",
                    "checkpoints",
                    "supported_query_types",
                    "explanation_capabilities",
                    "retrieval_limits",
                ],
            },
            "state_contract": {
                "available": "Field is present and verified.",
                "unavailable": "Field is present and explicitly null or an unavailable status.",
                "unsupported": "The selected capability or query type is not supported.",
                "unverified": "A value exists but has not passed the required evidence check.",
                "error": "A structured error has a code, message, and optional fields.",
            },
        },
        "cutoff_policy": {
            "question_records": (
                "Use the record's declared cutoff when it is valid and compatible."
            ),
            "explicit_request": "An explicit ISO-8601 cutoff overrides no configured record.",
            "omitted_cutoff": (
                "Resolve from the selected QA record or structured temporal constraint;"
                " reject with CUTOFF_REQUIRED if no single valid cutoff exists."
            ),
            "historical_limit": (
                "Include facts dated on or before the resolved cutoff only."
            ),
        },
        "question_resolution": {
            "source_of_truth": "seed_entity_ids and relation_sequence",
            "steps": [
                "Resolve a prepared QA record or selected template.",
                "Read seed_entity_ids as the ordered retrieval frontier.",
                "Read relation_sequence as the ordered relation-constrained traversal.",
                "Resolve and validate the temporal cutoff.",
                "Map question text to display only; do not parse arbitrary text here.",
            ],
            "synthetic_support": [
                "one_hop",
                "two_hop",
                "bounded multi_hop",
                "temporal_conflict",
            ],
            "unsupported_claim": (
                "Do not advertise arbitrary natural-language entity or relation "
                "resolution before a verified language-understanding component."
            ),
        },
        "ui_mockups": [
            "outputs/reports/task115_demo_requirements/mockups/query.svg",
            "outputs/reports/task115_demo_requirements/mockups/evidence.svg",
            "outputs/reports/task115_demo_requirements/mockups/comparison.svg",
        ],
        "limitations": [
            "Requirements only; no claim that a backend or UI is implemented.",
            "Synthetic templates are the supported initial query mechanism.",
            "A graph-derived or annotated path is not claimed to be observed latent reasoning.",
            "Unavailable, unsupported, and unverified states must remain distinct.",
        ],
    }


build_demonstration_requirements = build_task115_requirements
resolve_question_to_retrieval_inputs = resolve_supported_query


def render_task115_markdown(requirements: Mapping[str, Any]) -> str:
    if not isinstance(requirements, Mapping):
        raise ValueError("requirements must be a mapping")
    if requirements.get("status") != "defined":
        raise ValueError("requirements must have status 'defined'")

    lines = [
        "# Task 115: Interactive Demonstration Requirements",
        "",
        "## Scope",
        str(requirements["scope"]["initial_demo"]),
        "",
        "## Supported query types",
        "",
    ]
    lines.extend(
        f"- `{query_type}`" for query_type in requirements["supported_query_types"]
    )
    lines.extend(["", "## User workflows", ""])
    for workflow in requirements["user_workflows"]:
        lines.append(f"### {workflow['name']}")
        lines.extend(f"{index}. {step}" for index, step in enumerate(workflow["steps"], 1))
        lines.append("")
    lines.extend(["## API contract", ""])
    api = requirements["backend_api"]["question_resolution"]
    lines.extend(
        [
            f"- Endpoint: `{api['method']} {api['path']}`",
            "- Request fields: "
            + ", ".join(f"`{key}`" for key in api["request"]),
            "- Explicit states: `available`, `unavailable`, `unsupported`, "
            "`unverified`, and `error`.",
            "",
            "## Query resolution",
            "",
        ]
    )
    lines.extend(
        f"- {step}" for step in requirements["question_resolution"]["steps"]
    )
    lines.extend(["", "## UI mockups", ""])
    lines.extend(f"- [{path}]({path})" for path in requirements["ui_mockups"])
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in requirements["limitations"])
    return "\n".join(lines) + "\n"


render_demonstration_requirements_markdown = render_task115_markdown


def _svg(title: str, subtitle: str, panels: Sequence[str]) -> str:
    panel_x = 30
    panel_y = 100
    panel_width = 220
    panel_gap = 22
    panel_height = 320
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500">',
        '<rect width="900" height="500" fill="#F4F1E8"/>',
        '<rect width="900" height="72" fill="#17365D"/>',
        f'<text x="30" y="32" fill="#FFFFFF" font-family="Arial" font-size="22">{title}</text>',
        f'<text x="30" y="58" fill="#C6A54A" font-family="Arial" font-size="13">{subtitle}</text>',
    ]
    for index, panel in enumerate(panels):
        x = panel_x + index * (panel_width + panel_gap)
        parts.extend([
            f'<rect x="{x}" y="{panel_y}" width="{panel_width}" height="{panel_height}" rx="8" fill="#FFFFFF" stroke="#17365D"/>',
            f'<text x="{x + 16}" y="{panel_y + 32}" fill="#17365D" font-family="Arial" font-size="16">{panel}</text>',
        ])
    parts.append("</svg>")
    return "\n".join(parts)


def write_task115_requirements(
    requirements: Mapping[str, Any],
    *,
    output_dir: Path | str,
) -> dict[str, str]:
    if not isinstance(requirements, Mapping):
        raise ValueError("requirements must be a mapping")
    if requirements.get("status") != "defined":
        raise ValueError("requirements must have status 'defined'")

    base = Path(output_dir)
    mockup_dir = base / "mockups"
    base.mkdir(parents=True, exist_ok=True)
    mockup_dir.mkdir(parents=True, exist_ok=True)

    json_path = base / "task115_requirements.json"
    markdown_path = base / "task115_requirements.md"
    json_path.write_text(
        json.dumps(requirements, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_task115_markdown(requirements),
        encoding="utf-8",
    )

    mockups = {
        "query.svg": _svg(
            "Beyond Prediction",
            "Query setup",
            ("Dataset and graph", "Question and cutoff", "Seed entities and relations"),
        ),
        "evidence.svg": _svg(
            "Retrieved evidence",
            "Timestamped graph and visible provenance",
            ("Entities", "Relations", "Diagnostics"),
        ),
        "comparison.svg": _svg(
            "Baseline versus SELR",
            "Identical query, graph, cutoff, and retrieval settings",
            ("Baseline answer", "SELR answer", "Explanation and support"),
        ),
    }
    for filename, content in mockups.items():
        (mockup_dir / filename).write_text(content, encoding="utf-8")

    return {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "mockups": str(mockup_dir),
    }


write_demonstration_requirements = write_task115_requirements


def main() -> None:
    requirements = build_task115_requirements()
    paths = write_task115_requirements(
        requirements,
        output_dir=Path("outputs/reports/task115_demo_requirements"),
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
