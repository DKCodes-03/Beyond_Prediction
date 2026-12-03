"""Train, run, and verify a self-contained CPU source-to-SELR example."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from src.ingestion.artifact_store import _atomic_write


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_demo_metrics(metrics_path: Path, output: Path) -> None:
    """Render a deterministic SVG from the exported per-question checks."""
    from matplotlib import rc_context
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    rows = _read(metrics_path)["per_question"]
    checks = [[int(row["answer_exact_match"]), int(row["valid_explanation"])] for row in rows]
    with rc_context({"svg.hashsalt": "task114-reproduction-v1", "svg.fonttype": "none"}):
        figure = Figure(figsize=(7.5, 2.75), layout="constrained")
        axes = figure.subplots()
        axes.imshow(checks, cmap=ListedColormap(["#f3dbd4", "#c4e8d5"]), vmin=0, vmax=1, aspect="auto")
        axes.set_title("Source-to-SELR verification", loc="left")
        axes.set_xticks([0, 1], ["Answer exact match", "Valid evidence path"])
        axes.set_yticks(range(len(rows)), [row["qa_id"].replace("-", " ") for row in rows])
        for index, checks_row in enumerate(checks):
            for column, passed in enumerate(checks_row):
                axes.text(column, index, "Pass" if passed else "Fail", ha="center", va="center")
        for spine in axes.spines.values():
            spine.set_visible(False)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, format="svg", metadata={"Date": None})


def run_demo(protocol_path: Path, output: Path) -> dict[str, Any]:
    """Train a small checkpoint on synthetic records, then process new source files."""
    import platform
    from importlib.metadata import version

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.explanation_benchmark import load_explanation_graph
    from src.evaluation.explanation_comparison import _collate_explanation_examples, _encode_targets
    from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
    from src.evaluation.path_baseline import graph_path_sanity_baseline
    from src.graph.graph_builder import build_temporal_graph
    from src.ingestion.explanation_targets import generate_training_explanation_targets
    from src.pipeline import load_selr_inference, run_source_qa_pipeline
    from src.pipeline_provenance import validate_answer_provenance
    from src.training.train_selr import EncodedQADataset, collate_encoded_examples
    from src.training.trainer import SELRAnswerModel, train_selr, train_selr_explanations
    from src.utils.seed import set_seed

    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("choose a new or empty reproduction output directory")
    if output.resolve() == protocol_path.parent.resolve():
        raise ValueError("the reproduction output must be separate from its inputs")
    protocol = _read(protocol_path)
    if protocol.get("schema_version") != 1:
        raise ValueError("expected reproduction protocol schema_version 1")
    inputs = {
        key: protocol_path.parent / protocol[key]
        for key in ("training_facts", "training_questions", "ingestion", "evaluation_questions")
    }
    ingestion = _read(inputs["ingestion"])
    input_paths = {protocol_path, *inputs.values(), *(
        inputs["ingestion"].parent / source["path"] for source in ingestion["sources"]
    )}
    input_hashes = {path.as_posix(): _sha256(path) for path in sorted(input_paths)}
    graph = load_explanation_graph(inputs["training_facts"])
    split_rows = _read(inputs["training_questions"])
    train = [row for row in split_rows if row["split"] == "train"]
    val = [row for row in split_rows if row["split"] == "validation"]
    if len(train) != 1 or len(val) != 1 or train[0]["qa_id"] == val[0]["qa_id"]:
        raise ValueError("the demo needs distinct single-example train and validation splits")

    model_config = protocol["model"]
    retrieval = protocol["retrieval"]
    train_config = {
        **protocol["training"], "checkpoint_dir": str(output / "answer_only"),
        "log_dir": str(output / "logs"),
    }
    seed = train_config["seed"]
    set_seed(seed, deterministic=True, num_threads=train_config["num_threads"])
    encoder_dim = model_config["encoder"]["embedding_dim"]
    encoder = GraphQuestionEncoder(
        build_encoder_vocabulary(graph, train),
        embedding_dim=encoder_dim, dropout=model_config["encoder"]["dropout"],
    ).eval()
    model_args = (encoder_dim, model_config["selr"]["latent_dim"], model_config["selr"]["max_steps"])
    train_examples = EncodedQADataset(
        graph, encoder, train, split="train", graph_id="task114-training",
        retrieval_settings=retrieval, max_candidates=model_config["answer_head"]["max_candidates"],
    )
    val_examples = EncodedQADataset(
        graph, encoder, val, split="validation", graph_id="task114-training",
        retrieval_settings=retrieval, max_candidates=model_config["answer_head"]["max_candidates"],
    )
    validation = [collate_encoded_examples([val_examples[0]])]
    answer_batch = collate_encoded_examples([train_examples[0]])
    answer = train_selr(
        SELRAnswerModel(*model_args), [answer_batch] * train_config["max_steps"], validation,
        config=train_config, seed=seed,
    )

    targets, vocabulary = _encode_targets(generate_training_explanation_targets(graph, train))
    explanation_batch = _collate_explanation_examples([{
        **train_examples[0], "explanation_target_ids": targets[train[0]["qa_id"]],
    }])
    explain_config = {
        **train_config,
        "objective": "answer_plus_explanation",
        "max_steps": protocol["explanation_steps"],
        "checkpoint_dir": str(output / "explanation_trained"),
        "explanation": {
            "vocab_size": len(vocabulary), "max_decode_steps": len(targets[train[0]["qa_id"]]),
            "pad_token_id": 0, "start_token_id": 1, "end_token_id": 2,
            "loss_weight": protocol["explanation_loss_weight"],
        },
    }
    explanation = train_selr_explanations(
        SELRAnswerModel(*model_args), [explanation_batch] * explain_config["max_steps"], validation,
        answer_checkpoint=answer.best_checkpoint, answer_config=train_config,
        config=explain_config, seed=seed,
    )
    if answer.global_step != train_config["max_steps"] or explanation.global_step != explain_config["max_steps"]:
        raise RuntimeError("training ended before completing the pinned step budgets")

    _write(output / "training_questions.json", train)
    _write(output / "model.json", model_config)
    _write(output / "retrieval.json", retrieval)
    _write(output / "explanation_vocabulary.json", vocabulary)
    _write(output / "checkpoint_manifest.json", {
        "schema_version": 1, "status": "complete", "seed": seed,
        "input_sha256": {
            "facts": _sha256(inputs["training_facts"]), "train": _sha256(output / "training_questions.json"),
        },
        "answer_checkpoint": answer.best_checkpoint,
        "explanation_checkpoint": explanation.best_checkpoint,
        "checkpoint_sha256": {"answer_plus_explanation": _sha256(Path(explanation.best_checkpoint))},
        "training": {"config": explain_config},
        "artifacts": {"explanation_vocabulary": "explanation_vocabulary.json"},
    })
    runtime = load_selr_inference(
        output / "checkpoint_manifest.json", inputs["training_facts"], output / "training_questions.json",
        model_config_path=output / "model.json", retrieval_config_path=output / "retrieval.json",
    )
    evaluation = _read(inputs["evaluation_questions"])
    queries = [{key: value for key, value in row.items() if key != "accepted_answer_ids"} for row in evaluation]
    report = run_source_qa_pipeline(inputs["ingestion"], queries, runtime, explain=True)
    provenance_summary = validate_answer_provenance(report, ingestion_config=inputs["ingestion"])
    held_graph = build_temporal_graph(report["ingestion"]["facts"])
    oracle = [graph_path_sanity_baseline(held_graph, row) for row in evaluation]
    if compute_answer_metrics(evaluation, oracle)["exact_match_accuracy"] != 1.0:
        raise ValueError("the held-source graph disagrees with the hand-labeled answers")

    report_path = output / "pipeline_report.json"
    metrics_path = output / "metrics.json"
    _write(report_path, report)
    per_question = []
    for gold, row in zip(evaluation, report["queries"], strict=True):
        predicted = normalize_answer_ids(row["prediction"]["predicted_answer_ids"], allow_empty=True)
        valid = row["explanation"]["status"] == "valid_generated_path"
        per_question.append({
            "qa_id": row["qa_id"], "answer_exact_match": predicted == normalize_answer_ids(gold["accepted_answer_ids"]),
            "valid_explanation": valid, "explanation_status": row["explanation"]["status"],
        })
    metrics = {
        "schema_version": 1, "pipeline_report_sha256": _sha256(report_path),
        "evaluation_labels_sha256": _sha256(inputs["evaluation_questions"]),
        "answers": compute_answer_metrics(evaluation, [row["prediction"] for row in report["queries"]]),
        "valid_explanation_count": sum(row["valid_explanation"] for row in per_question),
        "provenance_validation": provenance_summary,
        "per_question": per_question,
    }
    _write(metrics_path, metrics)
    render_demo_metrics(metrics_path, output / "checks.svg")
    artifacts = [
        "training_questions.json", "model.json", "retrieval.json", "explanation_vocabulary.json",
        "checkpoint_manifest.json", "answer_only/best.pt", "explanation_trained/best.pt",
        "pipeline_report.json", "metrics.json", "checks.svg",
    ]
    _write(output / "manifest.json", {
        "schema_version": 1, "package": "task114_source_qa_reproduction", "seed": seed,
        "environment": {
            "python": platform.python_version(),
            "dependencies": {name: version(name) for name in ("torch", "numpy", "networkx", "PyYAML", "matplotlib")},
        },
        "input_sha256": input_hashes,
        "artifact_sha256": {name: _sha256(output / name) for name in artifacts},
        "training_updates": {"answer_only": answer.global_step, "explanation": explanation.global_step},
        "interpretation": "Source files are held out. The two-hop evaluation path repeats training facts; the contact fact is new.",
    })
    return metrics


def verify_demo(output: Path) -> dict[str, int]:
    """Verify package input/output hashes and replay the saved provenance."""
    from src.pipeline_provenance import validate_answer_provenance

    manifest = _read(output / "manifest.json")
    if manifest.get("schema_version") != 1 or manifest.get("package") != "task114_source_qa_reproduction":
        raise ValueError("unsupported package manifest")
    for root, entries in ((Path("."), manifest["input_sha256"]), (output, manifest["artifact_sha256"])):
        for path, digest in entries.items():
            if _sha256(root / path) != digest:
                raise ValueError(f"checksum mismatch for {root / path}")
    metrics = _read(output / "metrics.json")
    if metrics["pipeline_report_sha256"] != _sha256(output / "pipeline_report.json"):
        raise ValueError("metrics do not link to the pipeline report")
    return validate_answer_provenance(_read(output / "pipeline_report.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Phase 11 source-to-SELR execution.")
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("--protocol", type=Path, default=Path("examples/reproduction/protocol.json"))
    run.add_argument("--output-dir", type=Path, required=True)
    verify = actions.add_parser("verify")
    verify.add_argument("--output-dir", type=Path, required=True)
    render = actions.add_parser("render")
    render.add_argument("--metrics", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        run_demo(args.protocol, args.output_dir)
        print(args.output_dir / "manifest.json")
    elif args.action == "verify":
        print(json.dumps(verify_demo(args.output_dir), sort_keys=True))
    else:
        render_demo_metrics(args.metrics, args.output)
        print(args.output)


if __name__ == "__main__":
    main()
