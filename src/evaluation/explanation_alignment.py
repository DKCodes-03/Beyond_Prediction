"""Trace decoder attention over latent states and render reproducible figures."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from src.ingestion.artifact_store import _atomic_write


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_explanation_alignment(
    *, facts_path: Path, train_path: Path, test_path: Path, comparison_path: Path,
    model_config_path: Path, retrieval_config_path: Path,
) -> dict[str, Any]:
    """Replay the selected checkpoint and trace generated or reference tokens."""
    import torch

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.explanation_benchmark import load_explanation_graph
    from src.evaluation.explanation_comparison import _load_selected_checkpoint, _read_yaml_mapping
    from src.evaluation.path_baseline import graph_path_sanity_baseline
    from src.ingestion.explanation_targets import _render_path
    from src.training.train_selr import EncodedQADataset, collate_encoded_examples
    from src.training.trainer import SELRAnswerModel
    from src.utils.seed import set_seed

    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    checksums = {"facts": _sha256(facts_path), "train": _sha256(train_path), "test": _sha256(test_path)}
    if comparison.get("status") != "complete" or any(
        comparison["input_sha256"].get(key) != digest for key, digest in checksums.items()
    ):
        raise ValueError("comparison is incomplete or fact/QA inputs differ from the training run")
    checkpoint = Path(comparison["explanation_checkpoint"])
    if _sha256(checkpoint) != comparison["checkpoint_sha256"]["answer_plus_explanation"]:
        raise ValueError("explanation checkpoint checksum mismatch")
    artifacts = comparison["artifacts"]
    vocabulary_path = comparison_path.parent / artifacts["explanation_vocabulary"]
    predictions_path = comparison_path.parent / artifacts["after_explanations"]
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    rows = json.loads(predictions_path.read_text(encoding="utf-8"))
    train = json.loads(train_path.read_text(encoding="utf-8"))
    test = json.loads(test_path.read_text(encoding="utf-8"))
    row_by_qa = {row["qa_id"]: row for row in rows}
    qa_indices = {qa["qa_id"]: index for index, qa in enumerate(test)}
    if len(row_by_qa) != len(rows) or set(row_by_qa) != set(qa_indices):
        raise ValueError("stored explanations must cover the test QA IDs exactly")

    training = comparison["training"]["config"]
    seed = comparison["seed"]
    set_seed(seed, deterministic=training["deterministic"], num_threads=training["num_threads"])
    model_config = _read_yaml_mapping(model_config_path, "model config")
    retrieval_config = _read_yaml_mapping(retrieval_config_path, "retrieval config")
    graph = load_explanation_graph(facts_path)
    encoder_dim = model_config["encoder"]["embedding_dim"]
    encoder = GraphQuestionEncoder(
        build_encoder_vocabulary(graph, train),
        embedding_dim=encoder_dim,
        dropout=float(model_config["encoder"]["dropout"]),
    ).eval()
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    dataset = EncodedQADataset(
        graph, encoder, test, split="test",
        graph_id=hashlib.sha256(
            json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        retrieval_settings={
            name: retrieval_config[name] for name in ("strategy", "max_hops", "max_nodes", "max_edges")
            if name in retrieval_config
        },
        max_candidates=model_config["answer_head"]["max_candidates"],
    )
    model = SELRAnswerModel(encoder_dim, model_config["selr"]["latent_dim"], model_config["selr"]["max_steps"])
    setup = training["explanation"]
    model.enable_explanation_decoder(
        vocab_size=setup["vocab_size"], max_decode_steps=setup["max_decode_steps"],
        pad_token_id=setup["pad_token_id"],
    )
    _load_selected_checkpoint(model, checkpoint, training, seed)
    model.to(training["device"]).eval()
    decoder = model.explanation_decoder
    assert decoder is not None
    tokens_by_id = {token_id: token for token, token_id in vocabulary.items()}
    if set(tokens_by_id) != set(range(decoder.vocab_size)) or len(vocabulary) != decoder.vocab_size:
        raise ValueError("saved vocabulary must cover the checkpoint vocabulary exactly")
    bos, eos = setup["start_token_id"], setup["end_token_id"]
    if vocabulary.get("<bos>") != bos or vocabulary.get("<eos>") != eos:
        raise ValueError("saved vocabulary start/end IDs do not match the checkpoint")

    def reference_for(row: dict[str, Any]) -> tuple[list[int], list[dict[str, str]]] | None:
        prediction = graph_path_sanity_baseline(graph, test[qa_indices[row["qa_id"]]])
        for witness in prediction["witness_paths"]:
            if witness["answer_id"] != row["answer_id"]:
                continue
            path = [graph.get_fact(fact_id) for fact_id in witness["fact_ids"]]
            tokens = _render_path(path).split()
            if len(tokens) < decoder.max_decode_steps and all(token in vocabulary for token in tokens):
                return [*(vocabulary[token] for token in tokens), eos], path
        return None

    def case(row: dict[str, Any], kind: str, reference=None) -> dict[str, Any]:
        batch = collate_encoded_examples([dataset[qa_indices[row["qa_id"]]]])
        with torch.inference_mode():
            states, mask = model._reason({
                name: batch[name].to(training["device"])
                for name in ("encoder_memory", "encoder_memory_mask")
            })
            if reference is None:
                targets = decoder.generate(states, mask, bos, eos)[0, 1:].tolist()
                ended = eos in targets
                stored_ids = targets[:targets.index(eos)] if ended else targets
                if stored_ids != row["token_ids"] or ended != (row["generation_status"] != "missing_eos"):
                    raise ValueError(f"checkpoint replay disagrees with stored generation for {row['qa_id']}")
            else:
                targets, _ = reference
            inputs = torch.tensor([[bos, *targets[:-1]]], device=states.device)
            logits, attention = decoder.forward_with_attention(states, mask, inputs)
            logits[..., decoder.pad_token_id] = torch.finfo(logits.dtype).min
            target_ids = torch.tensor(targets, device=states.device)
            probabilities = logits[0].softmax(dim=-1).gather(1, target_ids[:, None]).squeeze(1)
        return {
            "kind": kind,
            "qa_id": row["qa_id"],
            "question": test[qa_indices[row["qa_id"]]]["question"],
            "target_answer_id": row["answer_id"],
            "token_ids": targets,
            "tokens": [tokens_by_id[token_id] for token_id in targets],
            "target_token_probabilities": probabilities.tolist(),
            "latent_attention": attention[0].tolist(),
            "latent_mask": mask[0].tolist(),
            "generated_path_valid": row["evaluation"]["supporting_path_valid"] if reference is None else None,
            "path_failure_reasons": row["evaluation"]["path_failure_reasons"] if reference is None else [],
            "reference_supporting_path": reference[1] if reference is not None else None,
        }

    ordered = sorted(rows, key=lambda row: (-row["evaluation"]["supported_edge_count"], row["qa_id"]))
    success = next((row for row in ordered if row["evaluation"]["supporting_path_valid"]), None)
    failure = next((row for row in ordered if not row["evaluation"]["supporting_path_valid"]), None)
    cases = []
    if success is not None:
        cases.append(case(success, "valid_generated_path"))
    else:
        preferred = [failure, *ordered] if failure is not None else ordered
        for row in preferred:
            if reference := reference_for(row):
                cases.append(case(row, "verified_reference_teacher_forced", reference))
                break
    if failure is not None:
        cases.append(case(failure, "invalid_generated_path"))
    return {
        "schema_version": 1,
        "report": "task105_explanation_alignment",
        "seed": seed,
        "torch_version": str(torch.__version__),
        "input_sha256": {
            **checksums,
            "comparison": _sha256(comparison_path),
            "checkpoint": comparison["checkpoint_sha256"]["answer_plus_explanation"],
            "vocabulary": _sha256(vocabulary_path),
            "predictions": _sha256(predictions_path),
            "model_config": _sha256(model_config_path),
            "retrieval_config": _sha256(retrieval_config_path),
        },
        "successful_generation_count": sum(row["evaluation"]["supporting_path_valid"] for row in rows),
        "method": "Decoder attention for each next token over post-reasoner latent states.",
        "cases": cases,
    }


def render_alignment(report: dict[str, Any], output: Path) -> None:
    """Plot the exported attention arrays on a shared probability scale."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    cases = report["cases"]
    if not cases:
        raise ValueError("alignment report has no cases to plot")
    titles = {
        "valid_generated_path": "Valid generated path",
        "invalid_generated_path": "Invalid generated path",
        "verified_reference_teacher_forced": "Verified reference path (teacher-forced)",
    }
    figure = Figure(figsize=(12, 3.25 * len(cases)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(cases), 1, squeeze=False)[:, 0]
    for index, (row, axis) in enumerate(zip(cases, axes, strict=True)):
        columns = list(zip(*row["latent_attention"], strict=True))
        valid_states = [i for i, valid in enumerate(row["latent_mask"]) if valid]
        heatmap = axis.imshow([columns[i] for i in valid_states], vmin=0, vmax=1, aspect="auto", cmap="viridis")
        axis.set_xticks(range(len(row["tokens"])), row["tokens"], rotation=30, ha="right")
        axis.set_yticks(range(len(valid_states)), [str(i + 1) for i in valid_states])
        axis.set_ylabel("Latent state")
        axis.set_title(f"{chr(65 + index)}. {titles[row['kind']]}", loc="left")
    axes[-1].set_xlabel("Next explanation token")
    figure.colorbar(heatmap, ax=list(axes), label="Attention weight", fraction=0.04, pad=0.02)
    figure.suptitle(f"SELR explanation decoder attention · seed {report['seed']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace and plot Task 105 decoder attention.")
    actions = parser.add_subparsers(dest="action", required=True)
    trace = actions.add_parser("trace")
    for flag in ("facts", "train", "test", "comparison", "output"):
        trace.add_argument(f"--{flag}", type=Path, required=True)
    trace.add_argument("--model-config", type=Path, default=Path("configs/model_config.yaml"))
    trace.add_argument("--retrieval-config", type=Path, default=Path("configs/retrieval_config.yaml"))
    render = actions.add_parser("render")
    render.add_argument("--trace", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "trace":
        report = collect_explanation_alignment(
            facts_path=args.facts, train_path=args.train, test_path=args.test,
            comparison_path=args.comparison, model_config_path=args.model_config,
            retrieval_config_path=args.retrieval_config,
        )
        _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        render_alignment(json.loads(args.trace.read_text(encoding="utf-8")), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
