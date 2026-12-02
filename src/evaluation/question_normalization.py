"""Task 86: raw-versus-normalized question processing."""

from __future__ import annotations

import argparse
import html
import json
import re
import hashlib
import unicodedata
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_answer_metrics


_WHITESPACE = re.compile(r"\s+")
_PUNCTUATION_SPACE = re.compile(r"\s+([,.;!?%])")
_PUNCTUATION_BEFORE_OPEN = re.compile(r"([([{])\s+")
_APOSTROPHE_SPACE = re.compile(r"\s+(['])")


def normalize_question(question: str) -> str:
    """Apply the bounded Task 86 textual normalization policy.

    This is intentionally lexical: Unicode compatibility, HTML escaping,
    punctuation normalization, case folding, and whitespace cleanup. It does
    not rewrite entities, infer answers, or change temporal constraints.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    text = html.unescape(question)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\xa0": " ",
    }))
    text = text.casefold()
    text = _WHITESPACE.sub(" ", text).strip()
    text = _PUNCTUATION_SPACE.sub(r"\1", text)
    text = _PUNCTUATION_BEFORE_OPEN.sub(r"\1", text)
    text = _APOSTROPHE_SPACE.sub(r"\1", text)
    return text


def normalize_qa_records(
    qa_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Copy QA records and add raw/normalized question fields."""
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(qa_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"QA record {index} must be a mapping")
        if not isinstance(record.get("qa_id"), (str, int)) or isinstance(
            record.get("qa_id"), bool
        ):
            raise ValueError(f"QA record {index} must have a qa_id")
        raw = record.get("question")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"QA record {index} must have a question")
        copied = dict(record)
        copied["raw_question"] = raw
        copied["question"] = normalize_question(raw)
        copied["normalized_question"] = copied["question"]
        normalized.append(copied)
    return normalized


def _prediction_groups(
    predictions: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Sequence[Mapping[str, Any]]]:
    if isinstance(predictions, (list, tuple)):
        return {"aggregate": predictions}
    if isinstance(predictions, Mapping):
        if not predictions:
            raise ValueError("predictions must be a non-empty mapping")
        result: dict[str, Sequence[Mapping[str, Any]]] = {}
        for run_id, rows in predictions.items():
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("prediction run identifiers must be non-empty")
            if not isinstance(rows, (list, tuple)):
                raise ValueError(f"predictions for run {run_id!r} must be a sequence")
            result[run_id] = rows
        return result
    raise ValueError("predictions must be a sequence or mapping")


def build_task86_normalization_report(
    qa_records: Sequence[Mapping[str, Any]],
    raw_predictions: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    normalized_predictions: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare raw and normalized question predictions at aggregate and run level."""
    if normalized_predictions is None:
        normalized_predictions = kwargs.pop("normalized_prediction_records", None)
    if normalized_predictions is None:
        normalized_predictions = kwargs.pop("normalized_predictions", None)
    if kwargs:
        raise TypeError(f"unexpected arguments: {sorted(kwargs)!r}")
    if normalized_predictions is None:
        raise ValueError("normalized_predictions are required")

    normalized_qa = normalize_qa_records(qa_records)
    raw_groups = _prediction_groups(raw_predictions)
    norm_groups = _prediction_groups(normalized_predictions)

    if set(raw_groups) != set(norm_groups):
        if set(raw_groups) == {"aggregate"} or set(norm_groups) == {"aggregate"}:
            raw_rows = raw_groups.get("aggregate")
            norm_rows = norm_groups.get("aggregate")
            if raw_rows is not None and norm_rows is not None:
                raw_groups = {"aggregate": raw_rows}
                norm_groups = {"aggregate": norm_rows}
        if set(raw_groups) != set(norm_groups):
            raise ValueError("raw and normalized prediction run identifiers must match")

    raw_metrics = {}
    normalized_metrics = {}
    paired_delta = {}
    for run_id in sorted(raw_groups):
        raw = compute_answer_metrics(normalized_qa, raw_groups[run_id])
        norm = compute_answer_metrics(normalized_qa, norm_groups[run_id])
        raw_metrics[run_id] = raw
        normalized_metrics[run_id] = norm
        paired_delta[run_id] = {
            metric: norm[metric] - raw[metric]
            for metric in (
                "exact_match_accuracy",
                "micro_precision",
                "micro_recall",
                "micro_f1",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            )
        }

    metric_names = (
        "exact_match_accuracy",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )

    def aggregate_metrics(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        if set(groups) == {"aggregate"}:
            return dict(groups["aggregate"])
        values: dict[str, Any] = {}
        for metric in metric_names:
            per_run = [float(group[metric]) for group in groups.values()]
            values[metric] = {
                "per_run": per_run,
                "mean": statistics.mean(per_run),
                "sample_std": statistics.stdev(per_run) if len(per_run) > 1 else 0.0,
            }
        status_names = ("ok", "retrieval_miss", "no_candidates", "model_error")
        values["status_counts"] = {
            status: {
                "per_run": [int(group["status_counts"][status]) for group in groups.values()],
                "mean": statistics.mean(
                    int(group["status_counts"][status]) for group in groups.values()
                ),
            }
            for status in status_names
        }
        return values

    aggregate_delta: dict[str, Any] = {}
    for metric in metric_names:
        if set(raw_metrics) == {"aggregate"}:
            aggregate_delta[metric] = float(
                normalized_metrics["aggregate"][metric] - raw_metrics["aggregate"][metric]
            )
        else:
            raw_values = [float(metrics[metric]) for metrics in raw_metrics.values()]
            norm_values = [float(metrics[metric]) for metrics in normalized_metrics.values()]
            differences = [
                norm - raw
                for raw, norm in zip(raw_values, norm_values, strict=True)
            ]
            aggregate_delta[metric] = {
                "per_run": differences,
                "mean": statistics.mean(differences),
                "sample_std": statistics.stdev(differences) if len(differences) > 1 else 0.0,
            }

    return {
        "status": "completed",
        "task_id": 86,
        "qa_count": len(normalized_qa),
        "normalization": {
            "unicode": "NFKC",
            "case": "casefold",
            "punctuation": "ASCII-compatible quote/dash and spacing normalization",
            "whitespace": "collapsed",
            "semantic_constraints": "answers and temporal constraints unchanged",
        },
        "qa_records": normalized_qa,
        "raw_metrics": raw_metrics,
        "normalized_metrics": normalized_metrics,
        "paired_delta": paired_delta,
        "aggregate_statistics": {
            "raw": aggregate_metrics(raw_metrics),
            "normalized": aggregate_metrics(normalized_metrics),
            "paired_delta": aggregate_delta,
        },
    }


def run_task86_question_normalization(
    *,
    qa_records: str | Path | Sequence[Mapping[str, Any]],
    raw_predictions: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    normalized_predictions: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Export Task 86 JSON and Markdown reports."""
    root_path = Path(root).resolve()

    def load(value: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]]) -> Any:
        if isinstance(value, (list, tuple, Mapping)):
            return value
        path = Path(value)
        if not path.is_absolute():
            path = root_path / path
        return json.loads(path.read_text(encoding="utf-8"))

    qa = load(qa_records)
    raw = load(raw_predictions)
    if normalized_predictions is None:
        raise ValueError("normalized_predictions are required")
    norm = load(normalized_predictions)
    report = build_task86_normalization_report(qa, raw, norm)

    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root_path / destination
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "task86_question_normalization.json"
    markdown_path = destination / "task86_question_normalization.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Task 86 Raw-versus-Normalized Question Processing",
        "",
        f"- Status: `{report['status']}`",
        f"- QA records: {report['qa_count']}",
        "",
        "## Comparative metrics",
        "",
        "| Run | Raw EM | Normalized EM | EM delta | Raw micro F1 | Normalized micro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run_id in sorted(report["raw_metrics"]):
        raw_metrics = report["raw_metrics"][run_id]
        norm_metrics = report["normalized_metrics"][run_id]
        delta = report["paired_delta"][run_id]["exact_match_accuracy"]
        lines.append(
            f"| `{run_id}` | {raw_metrics['exact_match_accuracy']:.6f} | "
            f"{norm_metrics['exact_match_accuracy']:.6f} | {delta:+.6f} | "
            f"{raw_metrics['micro_f1']:.6f} | {norm_metrics['micro_f1']:.6f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["json_path"] = str(json_path)
    report["markdown_path"] = str(markdown_path)
    return report


def evaluate_task86_checkpoints(
    *,
    freeze_manifest: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Run frozen checkpoints on raw and normalized test questions.

    The evaluation uses oracle retrieval and the frozen model/configuration
    protocol. It never retunes checkpoints, candidates, or prediction thresholds.
    """
    import torch

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.metrics import normalize_answer_ids
    from src.graph.graph_builder import build_temporal_graph
    from src.retrieval.subgraph_retriever import retrieve_subgraph
    from src.training.train_selr import collate_encoded_examples
    from src.training.trainer import BaselineAnswerModel, SELRAnswerModel
    from src.utils.checkpoint import load_checkpoint
    from src.utils.seed import set_seed

    root_path = Path(root).resolve()
    freeze_path = Path(freeze_manifest)
    if not freeze_path.is_absolute():
        freeze_path = root_path / freeze_path
    split_path = Path(split_dir)
    if not split_path.is_absolute():
        split_path = root_path / split_path
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root_path / destination

    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("status") != "frozen":
        raise ValueError("freeze manifest must be schema version 2 and frozen")
    if manifest.get("held_out_guardrails", {}).get("test_evaluation_performed") is not False:
        raise ValueError("freeze manifest does not preserve the held-out guardrail")

    checksum_path = freeze_path.with_name("benchmark_freeze.sha256")
    if not checksum_path.is_file():
        raise ValueError("freeze manifest checksum sidecar is missing")
    manifest_checksum = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
    if checksum_path.read_text(encoding="ascii").strip() != manifest_checksum:
        raise ValueError("freeze manifest checksum mismatch")

    split_manifest_path = split_path / "benchmark_splits_manifest.json"
    if not split_manifest_path.is_file():
        raise ValueError("benchmark split manifest is missing")
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("status") != "prepared":
        raise ValueError("benchmark split manifest is not prepared")
    if split_manifest.get("test_reserved_for_final_evaluation") is not True:
        raise ValueError("test split must be reserved for final evaluation")
    for filename in ("facts.json", "train.json", "test.json", "val.json"):
        artifact = split_path / filename
        if not artifact.is_file():
            raise ValueError(f"benchmark split artifact missing: {artifact}")

    facts = json.loads((split_path / "facts.json").read_text(encoding="utf-8"))
    train = json.loads((split_path / "train.json").read_text(encoding="utf-8"))
    test = json.loads((split_path / "test.json").read_text(encoding="utf-8"))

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

    raw_predictions: dict[str, list[dict[str, Any]]] = {}
    normalized_predictions: dict[str, list[dict[str, Any]]] = {}
    destination.mkdir(parents=True, exist_ok=True)

    for checkpoint_entry in manifest["checkpoints"]:
        config_id = checkpoint_entry["configuration_id"]
        seed = checkpoint_entry["seed"]
        run_id = f"oracle__{config_id}__seed_{seed}"
        checkpoint_path = root_path / checkpoint_entry["path"]
        if not checkpoint_path.is_file():
            raise ValueError(f"frozen checkpoint missing: {checkpoint_path}")
        checkpoint_sha = checkpoint_entry.get("sha256")
        if isinstance(checkpoint_sha, str) and hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest() != checkpoint_sha:
            raise ValueError(f"frozen checkpoint checksum mismatch: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        set_seed(seed, deterministic=True, num_threads=int(training_config["num_threads"]))

        encoder_config = model_config["encoder"]
        selected_config = next(
            item
            for item in manifest["configurations"]
            if item["configuration_id"] == config_id
        )
        model_variant = selected_config["model_variant"]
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

        def evaluate_question_mode(normalized: bool) -> list[dict[str, Any]]:
            encoder = GraphQuestionEncoder(
                vocabulary,
                embedding_dim=embedding_dim,
                dropout=float(encoder_config["dropout"]),
            )
            encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
            load_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                expected_config=checkpoint["config"],
                expected_seed=seed,
                map_location="cpu",
            )
            model.eval()
            predictions: list[dict[str, Any]] = []
            with torch.no_grad():
                for record in test:
                    record_copy = dict(record)
                    if normalized:
                        record_copy["question"] = normalize_question(record_copy["question"])
                    qa_id = str(record_copy["qa_id"]).strip()
                    retrieved = retrieve_subgraph(
                        graph,
                        record_copy,
                        graph_id=graph_digest,
                        settings=oracle_settings,
                        example_id=qa_id,
                    )
                    candidates = tuple(retrieved["candidate_answer_ids"])[:max_candidates]
                    gold = normalize_answer_ids(
                        record_copy["accepted_answer_ids"],
                        field=f"test QA {qa_id} accepted_answer_ids",
                    )
                    if not candidates:
                        predictions.append({
                            "qa_id": qa_id,
                            "status": "no_candidates",
                            "predicted_answer_ids": [],
                            "answer_scores": [],
                            "candidate_answer_ids": [],
                        })
                        continue
                    if set(gold).isdisjoint(set(candidates)):
                        predictions.append({
                            "qa_id": qa_id,
                            "status": "retrieval_miss",
                            "predicted_answer_ids": [],
                            "answer_scores": [],
                            "candidate_answer_ids": list(candidates),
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
                            torch.ones(encoded.node_embeddings.shape[0], dtype=torch.int64),
                            torch.full((encoded.edge_embeddings.shape[0],), 2, dtype=torch.int64),
                        )
                    )
                    targets = torch.tensor(
                        [float(candidate_id in gold) for candidate_id in encoded.candidate_ids],
                        dtype=encoded.candidate_embeddings.dtype,
                    )
                    batch = collate_encoded_examples([{
                        "encoder_memory": memory,
                        "encoder_memory_type_ids": memory_types,
                        "context_embeddings": encoded.context_embedding,
                        "candidate_embeddings": encoded.candidate_embeddings,
                        "answer_targets": targets,
                        "qa_id": qa_id,
                        "candidate_ids": encoded.candidate_ids,
                    }])
                    logits = model(batch)
                    probabilities = torch.sigmoid(logits)[0, :len(candidates)].tolist()
                    predicted = [
                        candidate_id
                        for candidate_id, score in zip(candidates, probabilities, strict=True)
                        if score >= 0.5
                    ]
                    if not predicted:
                        predicted = [
                            candidates[int(torch.tensor(probabilities).argmax().item())]
                        ]
                    predictions.append({
                        "qa_id": qa_id,
                        "status": "ok",
                        "predicted_answer_ids": predicted,
                        "answer_scores": [
                            {"answer_id": candidate_id, "score": float(score)}
                            for candidate_id, score in zip(candidates, probabilities, strict=True)
                        ],
                        "candidate_answer_ids": list(candidates),
                    })
            return predictions

        raw_predictions[run_id] = evaluate_question_mode(normalized=False)
        normalized_predictions[run_id] = evaluate_question_mode(normalized=True)

    report = build_task86_normalization_report(
        test,
        raw_predictions,
        normalized_predictions,
    )

    raw_dir = destination / "raw_predictions"
    normalized_dir = destination / "normalized_predictions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir.mkdir(parents=True, exist_ok=True)
    for run_id, predictions in raw_predictions.items():
        (raw_dir / f"{run_id}.json").write_text(
            json.dumps(predictions, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for run_id, predictions in normalized_predictions.items():
        (normalized_dir / f"{run_id}.json").write_text(
            json.dumps(predictions, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    report["freeze_manifest"] = str(freeze_path)
    report["source_freeze_sha256"] = hashlib.sha256(
        freeze_path.read_bytes()
    ).hexdigest()
    report["raw_predictions_dir"] = str(raw_dir)
    report["normalized_predictions_dir"] = str(normalized_dir)
    report["task86_output_dir"] = str(destination)
    json_path = destination / "task86_question_normalization.json"
    checksum_path = destination / "task86_question_normalization.json.sha256"
    markdown_path = destination / "task86_question_normalization.md"
    encoded = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    json_path.write_bytes(encoded)
    checksum_path.write_text(hashlib.sha256(encoded).hexdigest() + "\n", encoding="ascii")
    aggregate = report["aggregate_statistics"]
    lines = [
        "# Task 86 Raw-versus-Normalized Question Processing",
        "",
        "## Normalization policy",
        "",
        "- Unicode: NFKC",
        "- Case: casefold",
        "- HTML entities: decoded",
        "- Punctuation: compatibility quote/dash mapping and spacing cleanup",
        "- Whitespace: collapsed",
        "- Answer sets and temporal constraints: unchanged",
        "",
        "## Comparative metrics",
        "",
        "| Metric | Raw mean | Normalized mean | Paired mean delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "exact_match_accuracy",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ):
        raw_value = aggregate["raw"][metric]
        normalized_value = aggregate["normalized"][metric]
        delta_value = aggregate["paired_delta"][metric]
        raw_mean = raw_value["mean"] if isinstance(raw_value, Mapping) else raw_value
        normalized_mean = (
            normalized_value["mean"]
            if isinstance(normalized_value, Mapping)
            else normalized_value
        )
        delta_mean = (
            delta_value["mean"]
            if isinstance(delta_value, Mapping)
            else delta_value
        )
        lines.append(
            f"| `{metric}` | {raw_mean:.6f} | "
            f"{normalized_mean:.6f} | {delta_mean:+.6f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report["json_path"] = str(json_path)
    report["checksum_path"] = str(checksum_path)
    report["markdown_path"] = str(markdown_path)
    return report


normalize_question_text = normalize_question
normalize_questions = normalize_qa_records
build_normalization_report = build_task86_normalization_report
run_normalization_comparison = run_task86_question_normalization
evaluate_frozen_checkpoints = evaluate_task86_checkpoints


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 86 question normalization evaluation")
    parser.add_argument("--qa-records", type=Path)
    parser.add_argument("--raw-predictions", type=Path)
    parser.add_argument("--normalized-predictions", type=Path)
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--evaluate-checkpoints", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reports/question_normalization"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.evaluate_checkpoints:
        if args.freeze_manifest is None or args.split_dir is None:
            parser.error(
                "--freeze-manifest and --split-dir are required with "
                "--evaluate-checkpoints"
            )
        report = evaluate_task86_checkpoints(
            freeze_manifest=args.freeze_manifest,
            split_dir=args.split_dir,
            output_dir=args.output_dir,
            root=args.root,
        )
    else:
        if args.qa_records is None or args.raw_predictions is None or args.normalized_predictions is None:
            parser.error(
                "--qa-records, --raw-predictions, and --normalized-predictions "
                "are required unless --evaluate-checkpoints is used"
            )
        report = run_task86_question_normalization(
            qa_records=args.qa_records,
            raw_predictions=args.raw_predictions,
            normalized_predictions=args.normalized_predictions,
            output_dir=args.output_dir,
            root=args.root,
        )
    print(json.dumps({
        "status": report["status"],
        "task_id": 86,
        "qa_count": report["qa_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
