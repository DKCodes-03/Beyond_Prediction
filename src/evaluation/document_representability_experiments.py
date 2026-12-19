"""Development-only representability, graph-centric QA and projection studies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

from src.evaluation.document_compatibility_followup import RELATION_REVIEW
from src.evaluation.document_dependency_ablations import load_parser
from src.evaluation.document_graph_alignment_experiment import _reference_facts
from src.evaluation.document_integrated_trigger_experiment import build_dependency_graphs
from src.evaluation.metrics import compute_answer_metrics
from src.graph.graph_utils import fact_signature
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import ExtractedGraph, build_graph_from_extraction_records
from src.pipeline import answer_temporal_queries
from src.training.train_document_oracle import load_document_oracle


CLASS_NAMES = {
    "directly extractable": "directly extractable",
    "derivable through semantic projection": "can be derived",
    "not currently representable": "cannot be expressed",
}


def representability(qa: list[dict[str, Any]]) -> dict[str, Any]:
    relations = {ref.get("predicate", ref.get("relation"))
                 for item in qa for ref in item["reference_graph_facts"]}
    if not set(RELATION_REVIEW).issubset(relations):
        raise ValueError(f"benchmark is missing reviewed relations: {set(RELATION_REVIEW) - relations}")
    rows = []
    for relation in sorted(relations):
        review = RELATION_REVIEW.get(relation)
        rows.append({
            "relation": relation,
            "classification": CLASS_NAMES[review[0]] if review else "not reviewed",
            "rationale": review[1] if review else "Not covered by the prior three-document review.",
        })
    counts = Counter(row["classification"] for row in rows)
    n = len(RELATION_REVIEW)
    if not n:
        raise ValueError("benchmark has no relations")
    return {
        "relation_count": len(rows), "reviewed_relation_count": n,
        "relations": rows, "counts": dict(counts),
        "percent_representable": 100 * (counts["directly extractable"] + counts["can be derived"]) / n,
        "percent_projectable": 100 * counts["can be derived"] / n,
        "percent_incompatible": 100 * counts["cannot be expressed"] / n,
        "denominator": "25 reviewed distinct reference relation IDs; the rest of the development inventory is unreviewed.",
        "definitions": {
            "representable": "Directly extractable or derivable; includes projectable relations.",
            "projectable": "Derivable through an explicitly justified projection, excluding direct relations.",
            "incompatible": "Not currently expressible from the extracted representation, not a claim of theoretical impossibility.",
        },
    }


def graph_questions(document_id: str, extracted: ExtractedGraph, cutoff: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for fact in extracted.graph.facts:
        if fact["timestamp"] <= cutoff:
            grouped[(fact["subject_id"], fact["relation_id"])].append(fact)
    questions = []
    for index, ((subject, relation), facts) in enumerate(sorted(grouped.items()), 1):
        label = extracted.evidence_by_fact_id[facts[0]["fact_id"]][0]["subject"]["text"]
        questions.append({
            "qa_id": f"{document_id}:graph:{index}",
            "question": f"Which graph entities are connected from {label} by relation {relation} on or before {cutoff}?",
            "seed_entity_ids": [subject], "relation_sequence": [relation],
            "temporal_constraint": {"operator": "on_or_before", "cutoff_date": cutoff},
            "accepted_answer_ids": sorted({fact["object_id"] for fact in facts}),
            "supporting_fact_ids": sorted(fact["fact_id"] for fact in facts),
        })
    return questions


def evaluate_graph_qa(
    graphs: dict[str, ExtractedGraph], documents: list[dict[str, Any]], runtime: Any,
) -> dict[str, Any]:
    questions, model_rows = [], []
    for doc in documents:
        document_id = doc["document_id"]
        queries = graph_questions(document_id, graphs[document_id], doc["publication_date"])
        if queries:
            unlabeled = [{key: value for key, value in query.items()
                          if key not in {"accepted_answer_ids", "supporting_fact_ids"}}
                         for query in queries]
            predictions = answer_temporal_queries(
                graphs[document_id].graph, unlabeled, runtime, include_trace=True,
            )
            questions.extend(queries)
            model_rows.extend(predictions)
    if not questions:
        raise ValueError("no graph-centric questions generated")
    scores = compute_answer_metrics(questions, [row["prediction"] for row in model_rows])
    total_facts = total_answers = retrieved_facts = retrieved_answers = 0
    details = []
    by_relation: dict[str, Counter[str]] = defaultdict(Counter)
    for question, row in zip(questions, model_rows, strict=True):
        expected_facts = set(question["supporting_fact_ids"])
        expected_answers = set(question["accepted_answer_ids"])
        found_facts = set(row["retrieval"]["retrieved_fact_ids"])
        found_answers = set(row["retrieval"]["candidate_answer_ids"])
        relation = question["relation_sequence"][0]
        counters = by_relation[relation]
        counters["questions"] += 1
        counters["supporting_facts"] += len(expected_facts)
        counters["retrieved_supporting_facts"] += len(expected_facts & found_facts)
        counters["answers"] += len(expected_answers)
        counters["retrieved_answers"] += len(expected_answers & found_answers)
        counters["model_invocations"] += row["execution_trace"]["selr"]["status"] == "complete"
        counters["exact_match"] += set(row["prediction"]["predicted_answer_ids"]) == expected_answers
        total_facts += len(expected_facts)
        total_answers += len(expected_answers)
        retrieved_facts += len(expected_facts & found_facts)
        retrieved_answers += len(expected_answers & found_answers)
        details.append({"question": question, "prediction": row["prediction"],
                        "retrieval": row["retrieval"],
                        "model_invoked": row["execution_trace"]["selr"]["status"] == "complete"})
    answer_count_groups = {}
    for group, selected in (
        ("single_answer", [d for d in details if len(d["question"]["accepted_answer_ids"]) == 1]),
        ("multiple_answers", [d for d in details if len(d["question"]["accepted_answer_ids"]) > 1]),
    ):
        correct = sum(set(d["question"]["accepted_answer_ids"]) ==
                      set(d["prediction"]["predicted_answer_ids"]) for d in selected)
        answer_count_groups[group] = {
            "question_count": len(selected), "exact_matches": correct,
            "exact_match_accuracy": correct / len(selected) if selected else None,
        }
    return {
        "question_count": len(questions), "supporting_fact_count": total_facts,
        "retrieved_supporting_fact_count": retrieved_facts,
        "retrieval_fact_recall": retrieved_facts / total_facts,
        "answer_count": total_answers, "retrieved_answer_count": retrieved_answers,
        "candidate_recall": retrieved_answers / total_answers,
        "model_invocations": sum(row["model_invoked"] for row in details),
        "selr_answer_metrics": scores, "by_answer_count": answer_count_groups,
        "by_relation": dict(by_relation), "questions": details,
    }


def project_release(extracted: ExtractedGraph) -> ExtractedGraph:
    """Derive release inverses only; preserve assertion provenance and timestamp."""
    records = [copy.deepcopy(record) for evidence in extracted.evidence_by_fact_id.values()
               for record in evidence]
    for original in list(records):
        if original["relation"]["relation_id"] != "released":
            continue
        inverse = copy.deepcopy(original)
        inverse["subject"], inverse["object"] = inverse["object"], inverse["subject"]
        inverse["relation"]["relation_id"] = "released_by"
        inverse["relation"]["text"] += " by"
        inverse["projection"] = "directed_inverse"
        records.append(inverse)
    return build_graph_from_extraction_records(records, failures=extracted.failures)


def projection_study(
    qa: list[dict[str, Any]], graphs: dict[str, ExtractedGraph],
) -> dict[str, Any]:
    projected = {doc: project_release(graph) for doc, graph in graphs.items()}
    results = {}
    for target, source in (("released_by", "released"), ("confirmed_person", "confirmed"),
                           ("confirmed_role", "confirmed")):
        references = []
        for item in qa:
            for ref in _reference_facts(item, graphs[item["document_id"]]):
                if ref["relation_id"] == target:
                    references.append((item["qa_id"], item["document_id"], ref))
        details = []
        for qa_id, doc, ref in references:
            signature = fact_signature(ref)
            baseline = {fact_signature(f) for f in graphs[doc].graph.facts}
            after = {fact_signature(f) for f in projected[doc].graph.facts}
            endpoint = signature[:3]
            details.append({
                "qa_id": qa_id, "document_id": doc, "reference": ref,
                "baseline_exact_dated_match": signature in baseline,
                "projected_exact_dated_match": signature in after,
                "baseline_endpoint_relation_match": any(s[:3] == endpoint for s in baseline),
                "projected_endpoint_relation_match": any(s[:3] == endpoint for s in after),
            })
        source_count = sum(f["relation_id"] == source for graph in graphs.values() for f in graph.graph.facts)
        projected_signatures = [
            (doc, fact_signature(fact)) for doc, graph in projected.items()
            for fact in graph.graph.facts
            if fact["relation_id"] == target
            and fact_signature(fact) not in {fact_signature(f) for f in graphs[doc].graph.facts}
        ]
        results[target] = {
            "source_relation": source,
            "status": "evaluated" if target == "released_by" else "unsupported_missing_event_and_role_arguments",
            "reason": ("Reverse the extracted subject and object without changing the date."
                       if target == "released_by" else
                       "A binary confirmed edge does not establish a confirmation event node and its person or office role."),
            "source_fact_count": source_count, "new_projected_fact_count": len(projected_signatures),
            "reference_occurrences": len(details),
            "baseline_endpoint_relation_matches": sum(d["baseline_endpoint_relation_match"] for d in details),
            "projected_endpoint_relation_matches": sum(d["projected_endpoint_relation_match"] for d in details),
            "baseline_exact_dated_matches": sum(d["baseline_exact_dated_match"] for d in details),
            "projected_exact_dated_matches": sum(d["projected_exact_dated_match"] for d in details),
            "references": details,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        "audit": root / "outputs" / "experiments" / "document_compatibility_followup" / "report.json",
        "graph_audit": root / "outputs" / "experiments" / "document_graph_alignment" / "report.json",
        "development": root / "data" / "raw" / "data_collection" / "development" / "development_collection.json",
        "qa": root / "data" / "raw" / "data_collection" / "development" / "development_qa.json",
        "checkpoint": root / "outputs" / "experiments" / "document_oracle" / "document_oracle.pt",
        "retrieval": root / "configs" / "retrieval_config.yaml",
    }
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    prior_reviews = {row["relation"]: (row["classification"], row["rationale"])
                     for row in audit["relation_review"]}
    if prior_reviews != RELATION_REVIEW:
        raise ValueError("relation judgments differ from prior audit")
    for name in ("graph_audit", "development", "qa", "checkpoint", "retrieval"):
        if hashes[name] != audit["input_sha256"][name]:
            raise ValueError(f"input differs from prior audit: {name}")
    graph_audit = json.loads(paths["graph_audit"].read_text(encoding="utf-8"))
    prior = graph_audit["dependency_nominal_filtered"]["graphs"]
    documents = json.loads(paths["development"].read_text(encoding="utf-8"))
    qa = json.loads(paths["qa"].read_text(encoding="utf-8"))
    document_ids = {d["document_id"] for d in documents}
    if not set(prior).issubset(document_ids) or any(
        q["collection"] != "development" or q["document_id"] not in document_ids for q in qa
    ):
        raise ValueError("expected audited and additional development documents and questions")
    nlp = load_parser()
    graphs = build_dependency_graphs(documents, nlp)
    for doc in prior:
        graph = graphs[doc]
        if {fact_signature(f) for f in graph.graph.facts} != {fact_signature(f) for f in prior[doc]}:
            raise ValueError(f"rebuilt graph differs from prior audit: {doc}")
    runtime = load_document_oracle(paths["checkpoint"])
    settings = yaml.safe_load(paths["retrieval"].read_text(encoding="utf-8"))
    runtime.retrieval_settings = {key: settings[key] for key in ("strategy", "max_hops", "max_nodes", "max_edges")}
    torch.set_num_threads(2)
    report = {
        "schema_version": 1,
        "scope": "Exploratory development documents only; no holdout accessed.",
        "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "parser": {"name": nlp.meta["name"], "version": nlp.meta["version"],
                   "spacy_version": importlib.metadata.version("spacy")},
        "document_ids": sorted(graphs), "retrieval_settings": runtime.retrieval_settings,
        "e11": representability(qa),
        "e12": evaluate_graph_qa(graphs, documents, runtime),
        "e13": projection_study(qa, graphs),
        "limitations": [
            "E11 reuses 25 prior development-derived relation judgments; remaining development relation IDs are unreviewed and excluded from percentages.",
            "E12 labels and supporting facts come from the evaluated graph, so retrieval is a self-consistency check, not extraction accuracy or generalization.",
            "E12 candidates are exactly the graph-generated answers for untruncated one-hop questions; single-answer questions are especially easy.",
            "E12 asks structured relation-ID questions, not unrestricted natural-language document questions.",
            "The extracted graph includes inverse edges and may contain erroneous assertions or publication-anchor timestamps.",
            "E13 uses development reference labels, and endpoint and date matches do not establish independently adjudicated projection precision.",
            "No confirmation-role mapping is inferred without event and typed role arguments.",
            "This is not a Task 137 compatibility gate or a holdout evaluation.",
        ],
    }
    output = args.output_dir or root / "outputs" / "experiments" / "document_representability"
    _atomic_write(output / "report.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"e11": {k: v for k, v in report["e11"].items() if k.startswith("percent_")},
                      "e12": {k: report["e12"][k] for k in ("question_count", "retrieval_fact_recall",
                               "candidate_recall", "model_invocations", "selr_answer_metrics",
                               "by_answer_count")},
                      "e13": {k: {field: value for field, value in v.items() if field != "references"}
                              for k, v in report["e13"].items()}}, indent=2))


if __name__ == "__main__":
    main()
