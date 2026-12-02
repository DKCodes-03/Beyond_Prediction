"""Score checkpoint-generated explanations using the reference path grammar."""

import re
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.metrics import normalize_answer_ids
from src.graph.graph_utils import canonical_id, normalize_date
from src.graph.temporal_graph import TemporalGraph


_CLAIM = re.compile(
    r"(?P<subject_id>.+?) -\[(?P<relation_id>.+?)\]-> "
    r"(?P<object_id>.+?) \((?P<timestamp>[0-9]{4}-[0-9]{2}-[0-9]{2})\)"
)


def parse_generated_path(text: str) -> list[dict[str, str]]:
    """Parse a complete generated path without consulting the graph or labels."""
    prefix = "Evidence path: "
    if not text.startswith(prefix) or not text.endswith("."):
        return []
    path = []
    for step in text[len(prefix):-1].split("; "):
        match = _CLAIM.fullmatch(step)
        if match is None:
            return []
        claim = match.groupdict()
        try:
            normalize_date(claim["timestamp"])
            for field in ("subject_id", "relation_id", "object_id"):
                claim[field] = canonical_id(claim[field], field)
        except ValueError:
            return []
        path.append(claim)
    return path


def exact_paired_p_value(improved: int, regressed: int) -> float:
    """Return the exact two-sided McNemar p-value for paired binary outcomes."""
    discordant = improved + regressed
    if not discordant:
        return 1.0
    tail = sum(comb(discordant, i) for i in range(min(improved, regressed) + 1))
    return min(1.0, (2 * tail) / (2 ** discordant))


def score_checkpoint_explanations(
    graph: TemporalGraph,
    qa_records: Sequence[Mapping[str, Any]],
    generated: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare paths to the first accepted answer, matching the training policy."""
    rows = []
    claims = []
    for qa in qa_records:
        qa_id = canonical_id(qa["qa_id"], "qa_id")
        answer_id = normalize_answer_ids(qa["accepted_answer_ids"])[0]
        output = generated[qa_id] if generated is not None else None
        path = parse_generated_path(output["text"]) if output and output["ended_with_eos"] else []
        if output is None:
            status = "decoder_unavailable"
        elif not output["ended_with_eos"]:
            status = "missing_eos"
        elif not path:
            status = "invalid_path_format"
        else:
            status = "parsed"
        claims.append({"qa_id": qa_id, "answer_id": answer_id, "supporting_path": path})
        rows.append({
            **claims[-1],
            "generation_status": status,
            "generated_text": output["text"] if output is not None else None,
            "token_ids": output["token_ids"] if output is not None else [],
        })
    scores = evaluate_explanations(graph, qa_records, claims)
    for row, details in zip(rows, scores.pop("per_explanation"), strict=True):
        row["evaluation"] = details
    scores["decoder_available"] = generated is not None
    scores["parsed_path_count"] = sum(row["generation_status"] == "parsed" for row in rows)
    return scores, rows
