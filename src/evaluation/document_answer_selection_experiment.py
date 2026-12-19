"""E22: compare extractive, relation-aware, and local evidence-grounded answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from src.evaluation.document_semantic_experiments import OUTPUT, _read, _write, load_development
from src.evaluation.document_semantic_followup import _answer_equal, _citation_valid, _graphs_and_predictions
from src.evaluation.task137_runner import _build_development_passage_index
from src.retrieval.passage_answerer import _extract_event_paths, answer_from_passages


_PROBES = [
    ("Who leads NASA?", "NASA", ["leader"], "NASA released a report."),
    ("When was NASA founded?", "NASA", ["founded_on"], "NASA released a report in 2024."),
    ("Which agency launched Orion?", "Orion", ["launched_by"], "Orion is a spacecraft."),
    ("Who confirmed Alice Brown?", "Alice Brown", ["confirmed_by"], "Alice Brown wrote a book."),
]


def relation_aware(question: str, seed: str, relations: list[str], passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Only return spans reachable by an explicit extracted relation path."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    answers = _extract_event_paths(seed, relations, passages)
    return {"status": "answered" if answers else "insufficient_evidence",
            "method": "relation_aware_event_path", "answers": answers}


def generation_prompt(question: str, passages: list[dict[str, Any]], graph_context: list[dict[str, str]]) -> str:
    return (
        "Answer using only the supplied passages. Return JSON only, in the form "
        '{"answers":[{"text":"exact source span","passage":0}]}. '
        'Use an empty answers list when evidence is insufficient. '
        "Each answer must be an exact substring of its cited passage. "
        "Graph hints are extracted, may be wrong, and are not independent evidence.\n"
        + json.dumps({"question": question, "passages": [
            {"index": i, "text": p["text"]} for i, p in enumerate(passages)
        ], "graph_hints": graph_context}, ensure_ascii=False)
    )


def parse_generation(raw: str, passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate JSON and bind each accepted answer to its cited source span."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"status": "invalid_generation", "answers": [], "error": f"invalid JSON: {exc.msg}"}
    if not isinstance(payload, dict) or set(payload) != {"answers"} or not isinstance(payload["answers"], list):
        return {"status": "invalid_generation", "answers": [], "error": "expected an answers array"}
    answers = []
    seen = set()
    rejected = []
    for item in payload["answers"]:
        if (not isinstance(item, dict) or set(item) != {"text", "passage"}
                or not isinstance(item["text"], str) or not item["text"].strip()
                or isinstance(item["passage"], bool) or not isinstance(item["passage"], int)
                or not 0 <= item["passage"] < len(passages)):
            return {"status": "invalid_generation", "answers": [], "error": "invalid answer or passage index"}
        passage = passages[item["passage"]]
        text = item["text"].strip()
        match = re.search(re.escape(text), passage["text"], re.IGNORECASE)
        if match is None:
            rejected.append({"text": text, "passage": item["passage"], "reason": "not_in_cited_passage"})
            continue
        surface = passage["text"][match.start():match.end()]
        key = surface.casefold()
        if key in seen:
            continue
        seen.add(key)
        answers.append({
            "text": surface,
            "citations": [{
                "document_id": passage["document_id"], "paragraph_id": passage["paragraph_id"],
                "source_type": "document_passage", "locator": f"paragraph:{passage['paragraph_id']}",
                "char_start": passage["char_start"] + match.start(),
                "char_end": passage["char_start"] + match.end(), "text": surface,
            }],
        })
    return {
        "status": "answered" if answers else "unsupported_output" if rejected else "insufficient_evidence",
        "answers": answers, "rejected_answers": rejected,
    }


def answer_score(predicted: list[str], expected: list[str]) -> dict[str, Any]:
    """One-to-one normalized answer-set F1, with duplicate predictions penalized."""
    matched: dict[int, int] = {}

    def assign(index: int, seen: set[int]) -> bool:
        for gold_index, answer in enumerate(expected):
            if gold_index in seen or not _answer_equal(predicted[index], answer):
                continue
            seen.add(gold_index)
            if gold_index not in matched or assign(matched[gold_index], seen):
                matched[gold_index] = index
                return True
        return False

    for index in range(len(predicted)):
        assign(index, set())
    hits = len(matched)
    return {
        "exact": hits == len(predicted) == len(expected),
        "f1": 2 * hits / (len(predicted) + len(expected)) if predicted or expected else 1.0,
        "completeness": hits / len(expected) if expected else None,
    }


def graph_hints(question: dict[str, Any], graph: Any, model_row: dict[str, Any],
                passages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Use only actually retrieved graph evidence contained in retrieved passages."""
    hints = []
    for fact_id in model_row["retrieved_fact_ids"]:
        for record in graph.evidence_by_fact_id[fact_id]:
            excerpt = record["provenance"].get("excerpt")
            if not isinstance(excerpt, str) or not excerpt:
                continue
            if not any(p["document_id"] == question["document_id"] and excerpt in p["text"] for p in passages):
                continue
            hints.append({
                "subject": record["subject"]["text"], "relation": record["relation"]["text"],
                "object": record["object"]["text"], "evidence": excerpt,
            })
    return hints


def _review_packet(variants: dict[str, list[dict[str, Any]]], qa_by_id: dict[str, dict[str, Any]],
                   documents: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for variant, rows in variants.items():
        for row in rows:
            for index, answer in enumerate(row["answers"]):
                citations = answer.get("citations", [])
                item = {
                    "item_id": f"{variant}:{row['qa_id']}:{index}", "variant": variant,
                    "qa_id": row["qa_id"], "question": qa_by_id[row["qa_id"]]["plain_text"]["question"],
                    "answer": answer["text"], "citations": citations,
                    "cited_passages": [
                        {"document_id": citation["document_id"], "paragraph_id": citation["paragraph_id"],
                         "text": next(p["text"] for p in documents[citation["document_id"]]["paragraphs"]
                                      if p["paragraph_id"] == citation["paragraph_id"])}
                        for citation in citations
                    ],
                }
                item["item_sha256"] = hashlib.sha256(
                    json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                items.append(item)
    return items


def apply_reviews(items: list[dict[str, Any]], review: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if review is None:
        return {}
    if (review.get("independent_of_system_development") is not True
            or not isinstance(review.get("reviewer_id"), str) or not review["reviewer_id"].strip()
            or not isinstance(review.get("items"), list)):
        raise ValueError("review requires an independent reviewer ID and items")
    expected = {item["item_id"]: item for item in items}
    results = {}
    for entry in review["items"]:
        if not isinstance(entry, dict) or entry.get("item_id") not in expected:
            raise ValueError("review contains an unknown item")
        key = entry["item_id"]
        if (key in results or entry.get("item_sha256") != expected[key]["item_sha256"]
                or not isinstance(entry.get("entailed"), bool)
                or not isinstance(entry.get("provenance_correct"), bool)):
            raise ValueError(f"{key}: duplicate, stale, or invalid review")
        results[key] = entry
    return results


def run_e22(
    generate: Callable[[str], str] | None = None, review: dict[str, Any] | None = None,
    generation_metadata: dict[str, Any] | None = None,
) -> None:
    documents, qa, _, hashes = load_development()
    graphs, _, baseline, _ = _graphs_and_predictions(documents, qa, hashes)
    index = _build_development_passage_index(documents)
    doc_by_id = {doc["document_id"]: doc for doc in documents}
    qa_by_id = {q["qa_id"]: q for q in qa}
    graph_by_id = {row["qa_id"]: row for row in baseline}
    variants: dict[str, list[dict[str, Any]]] = {
        "current_extractive": [], "relation_aware": [],
    }
    if generate is not None:
        variants.update({"evidence_grounded_generation": [], "graph_assisted_generation": []})
    for q in qa:
        query, seed, relations = q["plain_text"]["question"], q["srq"]["seed_entity"], q["srq"]["relation_path"]
        passages = index.retrieve(f"{query} {seed}", limit=5, include_list_context=True)
        hints = graph_hints(q, graphs[q["document_id"]], graph_by_id[q["qa_id"]], passages)
        results = {
            "current_extractive": answer_from_passages(query, seed, relations, passages),
            "relation_aware": relation_aware(query, seed, relations, passages),
        }
        if generate is not None:
            for name, context in (("evidence_grounded_generation", []), ("graph_assisted_generation", hints)):
                raw = generate(generation_prompt(query, passages, context))
                results[name] = {**parse_generation(raw, passages), "raw_generation": raw}
        for name, result in results.items():
            answers = result["answers"]
            values = [answer["text"] for answer in answers]
            variants[name].append({
                "qa_id": q["qa_id"], **result, "score": answer_score(values, q["srq"]["answer"]),
                "multi_answer": len(q["srq"]["answer"]) > 1,
                "citation_offsets_valid": bool(answers) and all(
                    bool(answer.get("citations")) and all(
                        _citation_valid(citation, doc_by_id) for citation in answer["citations"]
                    ) for answer in answers
                ),
                "graph_hint_count": len(hints) if name == "graph_assisted_generation" else 0,
                "retrieved_passages": [{"document_id": p["document_id"], "paragraph_id": p["paragraph_id"]}
                                       for p in passages],
            })
    packet = _review_packet(variants, qa_by_id, doc_by_id)
    reviews = apply_reviews(packet, review)
    results = {}
    for name, rows in variants.items():
        multi = [row for row in rows if row["multi_answer"]]
        relevant = [item for item in packet if item["variant"] == name]
        reviewed = [reviews[item["item_id"]] for item in relevant if item["item_id"] in reviews]
        answered = [row for row in rows if row["answers"]]
        results[name] = {
            "status": "completed", "questions": len(rows),
            "exact_answer_accuracy": sum(row["score"]["exact"] for row in rows) / len(rows) if rows else None,
            "answer_f1": sum(row["score"]["f1"] for row in rows) / len(rows) if rows else None,
            "multi_answer_questions": len(multi),
            "multi_answer_completeness": sum(row["score"]["completeness"] for row in multi) / len(multi) if multi else None,
            "multi_answer_exact": sum(row["score"]["exact"] for row in multi) / len(multi) if multi else None,
            "answered_questions": len(answered),
            "citation_offset_validity": sum(row["citation_offsets_valid"] for row in answered) / len(answered) if answered else None,
            "reviewed_answers": len(reviewed), "reviewable_answers": len(relevant),
            "independent_evidence_entailment": sum(r["entailed"] for r in reviewed) / len(reviewed) if reviewed else None,
            "independent_provenance_correctness": sum(r["provenance_correct"] for r in reviewed) / len(reviewed) if reviewed else None,
            "invalid_generations": sum(row["status"] == "invalid_generation" for row in rows),
        }
    if generate is None:
        for name in ("evidence_grounded_generation", "graph_assisted_generation"):
            results[name] = {"status": "not_run", "reason": "No local generative model was supplied."}
    probes: dict[str, list[dict[str, Any]]] = {name: [] for name in variants}
    for i, (query, seed, relations, text) in enumerate(_PROBES):
        passages = [{"document_id": "synthetic", "paragraph_id": f"p{i}",
                     "char_start": 0, "char_end": len(text), "text": text}]
        trial = {"current_extractive": answer_from_passages(query, seed, relations, passages),
                 "relation_aware": relation_aware(query, seed, relations, passages)}
        if generate is not None:
            for name in ("evidence_grounded_generation", "graph_assisted_generation"):
                raw = generate(generation_prompt(query, passages, []))
                trial[name] = {**parse_generation(raw, passages), "raw_generation": raw}
        for name, result in trial.items():
            probes[name].append({"question": query, "passage": text, "result": result,
                                 "rejected": result["status"] in {"insufficient_evidence", "unsupported_output"}})
    report = {
        "experiment": "E22", "schema_version": 1, "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_predictions_sha256": hashlib.sha256((OUTPUT / "e16_semantic_predictions.json").read_bytes()).hexdigest(),
        "generation_metadata": generation_metadata,
        "variants": results, "predictions": variants,
        "unsupported_answer_rejection": {
            "type": "four synthetic no-answer probes, not a population estimate",
            "variants": {name: {"rejected": sum(row["rejected"] for row in rows),
                                 "total": len(rows),
                                 "rejection_rate": sum(row["rejected"] for row in rows) / len(rows) if rows else None,
                                 "cases": rows} for name, rows in probes.items()},
        },
        "independent_review": {
            "reviewer_id": review["reviewer_id"] if review else None,
            "review_sha256": hashlib.sha256(
                json.dumps(review, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest() if review else None,
            "reviewed_items": len(reviews), "reviewable_items": len(packet),
        },
        "holdout_accessed": False, "task137_status": "blocked",
        "limitations": [
            "All answer variants use the same BM25 passages. Relation-aware selection abstains unless the existing event parser supplies the complete requested path.",
            "Generated spans must occur in their cited passage, but substring and offset checks do not prove entailment.",
            "Generation is constrained to exact source spans, not freely paraphrased answers.",
            "Graph hints only contain graph evidence that was actually retrieved and appears in a retrieved passage; graph hints are not independent evidence.",
            "Independent review is externally supplied and hash-bound to each exact answer, citations and cited passage; missing or partial review is not extrapolated.",
            "Reviewer independence is declared in the review input, not independently verified by this software.",
            "The synthetic no-answer cases are diagnostic only. Development QA contains no independently reviewed unanswerable population.",
            "Answer F1 is one-to-one answer-set F1, not token overlap; exact matching uses case/whitespace and limited date normalization.",
        ],
    }
    _write("e22_review_packet.json", {"items": packet})
    _write("e22_report.json", report)
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", type=Path, help="Local Hugging Face model directory; network access is disabled")
    parser.add_argument("--review", type=Path, help="Independent review JSON bound to the review packet")
    args = parser.parse_args()
    review = _read(args.review)[0] if args.review else None
    generate = None
    metadata = None
    if args.local_model is not None:
        model = args.local_model.resolve()
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError("--local-model must be a local model directory containing config.json")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from src.llm.qwen_wrapper import QwenWrapper

        file_hashes = {}
        for path in sorted(model.rglob("*")):
            if not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            file_hashes[str(path.relative_to(model))] = digest.hexdigest()
        metadata = {"model_directory": str(model), "file_sha256": file_hashes,
                    "device": "cpu", "do_sample": False, "max_new_tokens": 256}
        wrapper = QwenWrapper(str(model), device_map="cpu", load_in_4bit=False)
        generate = lambda prompt: wrapper.generate(prompt, max_new_tokens=256, do_sample=False)
    run_e22(generate, review, metadata)


if __name__ == "__main__":
    main()
