"""Evaluate SELR directly on each question's annotated supporting facts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.evaluation.task137_runner import (
    _load_task137_learned_runtime,
    _summarize_candidate_diagnostic,
)
from src.graph.graph_utils import canonical_id
from src.ingestion.preprocess import preprocess_facts
from src.llm.answer_decoder import CandidateAnswerDecoder, CandidateScores
from src.pipeline import SELRInference


def build_oracle_evidence(qa: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Build the same per-question evidence and candidate pool for train and evaluation."""
    qa_id = canonical_id(qa.get("qa_id"), "qa_id")
    srq = qa.get("srq")
    plain = qa.get("plain_text")
    references = qa.get("reference_graph_facts")
    if not isinstance(srq, Mapping) or not isinstance(plain, Mapping):
        raise ValueError(f"{qa_id} requires srq and plain_text mappings")
    if not isinstance(references, (list, tuple)) or not references:
        raise ValueError(f"{qa_id} requires annotated supporting facts")
    question = canonical_id(plain.get("question"), "question")
    seed = canonical_id(srq.get("seed_entity"), "seed_entity")
    relations = srq.get("relation_path")
    answers = srq.get("answer")
    if not isinstance(relations, (list, tuple)) or not relations:
        raise ValueError(f"{qa_id} requires a relation path")
    if not isinstance(answers, (list, tuple)) or not answers:
        raise ValueError(f"{qa_id} requires accepted answers")

    raw_facts = []
    for index, reference in enumerate(references):
        if not isinstance(reference, Mapping):
            raise ValueError(f"{qa_id} reference fact {index} must be a mapping")
        raw_facts.append({
            "subject_id": reference.get("subject"),
            "relation_id": reference.get("predicate", reference.get("relation")),
            "object_id": reference.get("object"),
            "timestamp": reference.get("timestamp"),
            "source_id": f"{qa_id}:{index}",
        })
    facts = preprocess_facts(raw_facts)
    candidates = sorted({
        fact[field] for fact in facts for field in ("subject_id", "object_id")
    })
    query = {
        "qa_id": qa_id,
        "question": question,
        "seed_entity_ids": [seed],
        "relation_sequence": [canonical_id(value, "relation_id") for value in relations],
    }
    return {
        "query_context": query,
        "facts": facts,
        "entity_id_map": {entity: entity for entity in candidates},
        "candidate_answer_ids": candidates,
    }, [canonical_id(answer, "answer") for answer in answers]


@torch.inference_mode()
def evaluate_oracle_candidates(
    qa_records: Sequence[Mapping[str, Any]],
    runtime: SELRInference,
    *,
    additional_candidates: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score each QA's gold facts without graph or passage retrieval."""
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty list")
    if runtime.encoder.training or runtime.model.training:
        raise ValueError("encoder and SELR model must be in evaluation mode")
    if type(runtime.max_candidates) is not int or runtime.max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")

    labels = []
    rows = []
    object_predictions = []
    seen = set()
    with torch.random.fork_rng(devices=[]):
        decoder = CandidateAnswerDecoder(runtime.model.encoder_dim)
    for qa in qa_records:
        if not isinstance(qa, Mapping):
            raise ValueError("QA records must be mappings")
        qa_id = canonical_id(qa.get("qa_id"), "qa_id")
        if qa_id in seen:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        seen.add(qa_id)
        evidence, answers = build_oracle_evidence(qa)
        query = evidence["query_context"]
        facts = evidence["facts"]
        if additional_candidates is not None:
            extra = additional_candidates.get(qa_id, ())
            if not isinstance(extra, (list, tuple)):
                raise ValueError(f"{qa_id} additional candidates must be a list")
            candidates = sorted(set(evidence["candidate_answer_ids"]) | {
                canonical_id(candidate, "additional_candidate") for candidate in extra
            })
            evidence["candidate_answer_ids"] = candidates
            evidence["entity_id_map"] = {entity: entity for entity in candidates}
        candidates = evidence["candidate_answer_ids"]
        if len(candidates) > runtime.max_candidates:
            raise ValueError(f"{qa_id} exceeds the model candidate limit")
        encoded = runtime.encoder(evidence)
        memory = torch.cat((
            encoded.context_embedding.unsqueeze(0),
            encoded.node_embeddings,
            encoded.edge_embeddings,
        )).unsqueeze(0)
        states, mask = runtime.model._reason({
            "encoder_memory": memory,
            "encoder_memory_mask": torch.ones(
                memory.shape[:2], device=memory.device, dtype=torch.bool,
            ),
        })
        logits = runtime.model.answer_head(
            states, mask, encoded.candidate_embeddings.unsqueeze(0),
            torch.ones((1, len(candidates)), device=memory.device, dtype=torch.bool),
        )
        prediction = decoder.decode(
            CandidateScores(encoded.candidate_ids, logits[0]),
            qa_id=qa_id,
            model_variant="selr",
        )
        label = {
            "qa_id": qa_id,
            "accepted_answer_ids": answers,
        }
        labels.append(label)
        object_predictions.append({
            "qa_id": qa_id,
            "status": "ok",
            "predicted_answer_ids": sorted({fact["object_id"] for fact in facts}),
        })
        gold = set(label["accepted_answer_ids"])
        predicted = set(prediction["predicted_answer_ids"])
        per_question_f1 = 2 * len(gold & predicted) / (len(gold) + len(predicted))
        rows.append({
            "qa_id": qa_id,
            "query": query,
            "prediction": prediction,
            "accepted_answer_ids": label["accepted_answer_ids"],
            "answer_f1": per_question_f1,
            "candidate_answer_recall": len(gold & set(candidates)) / len(gold),
            "retrieval": {
                "candidate_answer_ids": candidates,
                "supplied_fact_ids": [fact["fact_id"] for fact in facts],
            },
            "execution_trace": {"selr": {"status": "complete"}},
        })

    summary = _summarize_candidate_diagnostic(labels, rows, runtime)
    from src.evaluation.metrics import compute_answer_metrics

    summary["fact_objects_baseline_metrics"] = compute_answer_metrics(
        labels, object_predictions,
    )
    gold_count = sum(len(set(item["accepted_answer_ids"])) for item in labels)
    covered = sum(
        len(set(label["accepted_answer_ids"]) & set(row["retrieval"]["candidate_answer_ids"]))
        for label, row in zip(labels, rows)
    )
    summary.update({
        "schema_version": 1,
        "experiment": "oracle_candidate_direct_evidence",
        "retrieval_bypassed": True,
        "supporting_fact_recall": 1.0,
        "candidate_answer_recall": covered / gold_count,
        "answer_f1": summary["model_metrics"]["macro_f1"],
        "checkpoint": dict(runtime.provenance or {}),
        "protocol": (
            "Each question receives only its own annotated reference graph facts. "
            "All subject and object entities in those facts are candidates"
            + ("; explicitly supplied additional candidates are included" if additional_candidates is not None else "")
            + ". Gold answers are used only for evaluation. No retrieval is run."
        ),
        "limitations": (
            "This checkpoint consumes structured graph facts, not raw supporting "
            "passages. Gold annotations may encode answers; this is a development "
            "diagnostic, not a production or held-out result. Compare against the "
            "all-candidates and fact-object baselines and candidate OOV counts "
            "before attributing results to reasoning or deciding whether to retrain."
        ),
    })
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    qa_path = root / "data" / "raw" / "data_collection" / "development" / "development_qa.json"
    qa_records = json.loads(qa_path.read_text(encoding="utf-8"))
    runtime, _ = _load_task137_learned_runtime(root)
    report, predictions = evaluate_oracle_candidates(qa_records, runtime)
    report["qa_sha256"] = hashlib.sha256(qa_path.read_bytes()).hexdigest()
    destination = args.output_dir or root / "outputs" / "experiments" / "oracle_candidate"
    destination.mkdir(parents=True, exist_ok=True)
    for name, payload in (("report.json", report), ("predictions.json", predictions)):
        (destination / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    print(json.dumps({
        "question_count": report["question_count"],
        "supporting_fact_recall": report["supporting_fact_recall"],
        "candidate_answer_recall": report["candidate_answer_recall"],
        "answer_f1": report["answer_f1"],
        "output_dir": str(destination),
    }, indent=2))


if __name__ == "__main__":
    main()
