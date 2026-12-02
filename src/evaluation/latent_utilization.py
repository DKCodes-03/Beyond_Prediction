"""Task 83: latent-state utilization analysis for frozen SELR checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return Pearson r, or zero for a constant/empty series."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x = [float(value) for value in xs]
    y = [float(value) for value in ys]
    mx = statistics.mean(x)
    my = statistics.mean(y)
    vx = sum((value - mx) ** 2 for value in x)
    vy = sum((value - my) ** 2 for value in y)
    denominator = math.sqrt(vx * vy)
    if denominator == 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / denominator


def latent_state_metrics(latent_states: Any, latent_mask: Any | None = None) -> dict[str, float]:
    """Summarize utilization of one [S, L] or batched [B, S, L] latent tensor."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for latent utilization metrics") from exc

    states = latent_states
    if not isinstance(states, torch.Tensor) or states.ndim not in (2, 3):
        raise ValueError("latent_states must be a [S,L] or [B,S,L] tensor")
    if states.ndim == 2:
        states = states.unsqueeze(0)
        if isinstance(latent_mask, torch.Tensor) and latent_mask.ndim == 1:
            latent_mask = latent_mask.unsqueeze(0)
    if not torch.is_floating_point(states) or not torch.isfinite(states).all():
        raise ValueError("latent_states must contain finite floating-point values")
    batch_size, step_count, latent_dim = states.shape
    if latent_mask is None:
        mask = torch.ones((batch_size, step_count), dtype=torch.bool, device=states.device)
    else:
        if not isinstance(latent_mask, torch.Tensor) or latent_mask.shape != (batch_size, step_count):
            raise ValueError("latent_mask must have shape [B,S]")
        if latent_mask.dtype != torch.bool:
            raise ValueError("latent_mask must be boolean")
        mask = latent_mask

    rows: list[dict[str, float]] = []
    for batch_index in range(batch_size):
        valid = mask[batch_index]
        active = states[batch_index][valid]
        if active.shape[0] == 0:
            raise ValueError("every row must contain at least one active latent state")
        norms = torch.linalg.vector_norm(active, dim=1)
        norm_sum = norms.sum()
        normalized_norms = norms / norm_sum if norm_sum > 0 else torch.ones_like(norms) / active.shape[0]
        entropy = float(
            -(normalized_norms * (normalized_norms + 1e-12).log()).sum().item()
        )
        max_entropy = math.log(active.shape[0]) if active.shape[0] > 1 else 0.0
        step_utilization_entropy = entropy / max_entropy if max_entropy else 0.0

        gram = active @ active.transpose(0, 1)
        eigenvalues = torch.linalg.eigvalsh(gram)
        eigenvalues = torch.clamp(eigenvalues, min=0)
        eigen_sum = eigenvalues.sum()
        effective_rank = (
            float((eigen_sum * eigen_sum / (eigenvalues * eigenvalues).sum()).item())
            if eigen_sum > 0 and (eigenvalues * eigenvalues).sum() > 0
            else 0.0
        )
        effective_rank_fraction = effective_rank / active.shape[0]

        if active.shape[0] > 1:
            left = active[:-1]
            right = active[1:]
            cosine = torch.nn.functional.cosine_similarity(left, right, dim=1)
            adjacent_cosine = float(cosine.mean().item())
        else:
            adjacent_cosine = 1.0

        state_variance = float(active.var(dim=0, unbiased=False).mean().item())
        mean_norm = float(norms.mean().item())
        mean_absolute_activation = float(active.abs().mean().item())
        rows.append({
            "active_state_count": float(active.shape[0]),
            "active_state_fraction": float(active.shape[0] / step_count),
            "mean_state_norm": mean_norm,
            "state_variance": state_variance,
            "effective_state_rank": effective_rank,
            "effective_state_rank_fraction": effective_rank_fraction,
            "step_norm_entropy": step_utilization_entropy,
            "adjacent_cosine_similarity": adjacent_cosine,
            "mean_absolute_activation": mean_absolute_activation,
        })

    result: dict[str, float] = {}
    for key in rows[0]:
        result[key] = statistics.mean(row[key] for row in rows)
    return result


def _mean(values: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in values]
    return {
        "count": len(values),
        "mean": statistics.mean(values) if values else 0.0,
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _difficulty_scores(qa_record: Mapping[str, Any]) -> dict[str, float]:
    complexity = qa_record.get("reasoning_complexity")
    complexity = complexity if isinstance(complexity, Mapping) else {}
    hop_count = len(qa_record.get("relation_sequence", []))

    ambiguity = complexity.get("ambiguity")
    if ambiguity not in ("low", "medium", "high"):
        ambiguity = "unknown"
    ambiguity_score = {"low": 1.0, "medium": 2.0, "high": 3.0, "unknown": 0.0}[ambiguity]

    density = complexity.get("candidate_density_target")
    if not isinstance(density, int) or isinstance(density, bool):
        candidate = qa_record.get("candidate_density")
        density = candidate.get("target") if isinstance(candidate, Mapping) else 0
    density = float(density) if isinstance(density, int) and not isinstance(density, bool) else 0.0

    conflict = complexity.get("temporal_conflict_level")
    if conflict not in ("none", "single", "multiple"):
        temporal = qa_record.get("temporal_conflict")
        conflict = temporal.get("level") if isinstance(temporal, Mapping) else "none"
    conflict_score = {"none": 0.0, "single": 1.0, "multiple": 2.0}[conflict]
    return {
        "hop_count": float(hop_count),
        "ambiguity": ambiguity_score,
        "candidate_density": density,
        "temporal_conflict": conflict_score,
    }


def build_task83_utilization_report(
    freeze_manifest: Mapping[str, Any],
    qa_records: Sequence[Mapping[str, Any]],
    checkpoint_examples: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Aggregate utilization and difficulty/outcome correlations per checkpoint."""
    if not isinstance(freeze_manifest, Mapping):
        raise ValueError("freeze_manifest must be a mapping")
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    if not isinstance(checkpoint_examples, Mapping) or not checkpoint_examples:
        raise ValueError("checkpoint_examples must be a non-empty mapping")

    qa_by_id = {str(record["qa_id"]): record for record in qa_records}
    if len(qa_by_id) != len(qa_records):
        raise ValueError("qa_records contain duplicate qa_id values")

    checkpoint_reports: dict[str, Any] = {}
    utilization_names = (
        "active_state_count",
        "active_state_fraction",
        "mean_state_norm",
        "state_variance",
        "effective_state_rank",
        "effective_state_rank_fraction",
        "step_norm_entropy",
        "adjacent_cosine_similarity",
        "mean_absolute_activation",
    )
    for checkpoint_id, examples in checkpoint_examples.items():
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise ValueError("checkpoint identifiers must be non-empty strings")
        if not isinstance(examples, (list, tuple)):
            raise ValueError(f"examples for {checkpoint_id!r} must be a sequence")
        by_id = {str(example["qa_id"]): example for example in examples}
        if set(by_id) != set(qa_by_id):
            raise ValueError(f"checkpoint {checkpoint_id!r} QA IDs do not match test records")

        outcomes: list[dict[str, Any]] = []
        for qa_id, qa_record in qa_by_id.items():
            example = by_id[qa_id]
            utilization = example.get("utilization")
            if not isinstance(utilization, Mapping):
                raise ValueError(f"checkpoint {checkpoint_id!r} missing utilization for {qa_id}")
            status = example.get("status")
            if status not in ("success", "failure"):
                raise ValueError(f"checkpoint {checkpoint_id!r} has invalid outcome for {qa_id}")
            outcomes.append({
                "qa_id": qa_id,
                "success": status == "success",
                "difficulty": _difficulty_scores(qa_record),
                "utilization": dict(utilization),
            })

        aggregate: dict[str, Any] = {}
        for name in utilization_names:
            aggregate[name] = _mean([
                float(outcome["utilization"][name])
                for outcome in outcomes
            ])
        success = [row for row in outcomes if row["success"]]
        failure = [row for row in outcomes if not row["success"]]
        outcome_groups: dict[str, Any] = {}
        for group_name, group in (("success", success), ("failure", failure)):
            outcome_groups[group_name] = {
                name: _mean([
                    float(row["utilization"][name])
                    for row in group
                ])
                for name in utilization_names
            }

        correlations: dict[str, dict[str, float]] = {}
        for name in utilization_names:
            metric_values = [float(row["utilization"][name]) for row in outcomes]
            correlations[name] = {
                "outcome_success": pearson_correlation(
                    metric_values,
                    [1.0 if row["success"] else 0.0 for row in outcomes],
                ),
                "hop_count": pearson_correlation(
                    metric_values,
                    [row["difficulty"]["hop_count"] for row in outcomes],
                ),
                "ambiguity": pearson_correlation(
                    metric_values,
                    [row["difficulty"]["ambiguity"] for row in outcomes],
                ),
                "candidate_density": pearson_correlation(
                    metric_values,
                    [row["difficulty"]["candidate_density"] for row in outcomes],
                ),
                "temporal_conflict": pearson_correlation(
                    metric_values,
                    [row["difficulty"]["temporal_conflict"] for row in outcomes],
                ),
            }

        checkpoint_reports[checkpoint_id] = {
            "latent_utilization_applicable": "baseline" not in checkpoint_id.lower(),
            "example_count": len(outcomes),
            "success_count": len(success),
            "failure_count": len(failure),
            "aggregate": aggregate,
            "success_failure": outcome_groups,
            "correlations": correlations,
            "per_example": outcomes,
        }

    return {
        "schema_version": 1,
        "task_id": 83,
        "status": "complete",
        "benchmark": freeze_manifest.get("benchmark", {}).get("name", "unknown")
        if isinstance(freeze_manifest.get("benchmark"), Mapping)
        else "unknown",
        "version": "v1",
        "checkpoint_count": len(checkpoint_reports),
        "checkpoints": checkpoint_reports,
    }


def run_task83_latent_utilization(
    *,
    freeze_manifest: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Compute utilization metrics for all SELR checkpoints and export v1 artifacts."""
    import torch

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.freeze_benchmark import verify_freeze
    from src.evaluation.synthetic_benchmark import generate_harder_synthetic_benchmark
    from src.graph.graph_builder import build_temporal_graph
    from src.retrieval.subgraph_retriever import retrieve_subgraph
    from src.training.train_selr import collate_encoded_examples
    from src.training.trainer import BaselineAnswerModel, SELRAnswerModel
    from src.utils.checkpoint import load_checkpoint
    from src.utils.seed import set_seed

    root_path = Path(root).resolve()
    freeze_path = freeze_manifest if isinstance(freeze_manifest, Path) else Path(freeze_manifest)
    if not freeze_path.is_absolute():
        freeze_path = root_path / freeze_path
    split_path = split_dir if isinstance(split_dir, Path) else Path(split_dir)
    if not split_path.is_absolute():
        split_path = root_path / split_path

    verification = verify_freeze(freeze_path, root=root_path)
    if verification["status"] != "verified":
        raise ValueError("freeze manifest failed verification")
    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    if manifest.get("held_out_guardrails", {}).get("test_evaluation_performed") is not False:
        raise ValueError("freeze manifest does not preserve the held-out guardrail")

    facts = json.loads((split_path / "facts.json").read_text(encoding="utf-8"))
    train = json.loads((split_path / "train.json").read_text(encoding="utf-8"))
    test = json.loads((split_path / "test.json").read_text(encoding="utf-8"))

    regenerated = generate_harder_synthetic_benchmark(seed=61, seed_count=4, branches=3, max_hops=4)
    metadata_by_id = {str(record["qa_id"]): record for record in regenerated["qa_records"]}
    test = [dict(record) for record in test]
    for record in test:
        source = metadata_by_id.get(str(record["qa_id"]))
        if source is not None:
            record["reasoning_complexity"] = dict(source.get("reasoning_complexity", {}))
            record["supporting_path_count"] = source.get("supporting_path_count")
            if isinstance(source.get("candidate_density"), Mapping):
                record["candidate_density"] = dict(source["candidate_density"])
            if isinstance(source.get("temporal_conflict"), Mapping):
                record["temporal_conflict"] = dict(source["temporal_conflict"])

    graph = build_temporal_graph(facts)
    vocabulary = build_encoder_vocabulary(graph, train)
    model_config = manifest["model_config"]
    training_config = manifest["training_config"]
    embedding_dim = int(model_config["encoder"]["embedding_dim"])
    latent_dim = int(model_config["selr"]["latent_dim"])
    max_candidates = int(model_config["answer_head"]["max_candidates"])
    condition = manifest["retrieval"]["conditions"][0]
    settings = {
        "strategy": "relation_constrained_bfs",
        "max_hops": int(condition["max_hops"]),
        "max_nodes": int(condition["max_nodes"]),
        "max_edges": int(condition["max_edges"]),
        "retrieval_mode": str(condition.get("retrieval_mode", "oracle")),
    }
    graph_digest = __import__("hashlib").sha256(
        json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    configurations = {item["configuration_id"]: item for item in manifest["configurations"]}
    checkpoint_examples: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["checkpoints"]:
        configuration_id = entry["configuration_id"]
        configuration = configurations[configuration_id]
        checkpoint_id = f"{configuration_id}__seed_{entry['seed']}"
        if configuration["model_variant"] == "baseline":
            checkpoint_path = entry["path"]
            checkpoint_file = Path(checkpoint_path)
            if not checkpoint_file.is_absolute():
                checkpoint_file = root_path / checkpoint_file
            checkpoint = torch.load(
                checkpoint_file,
                map_location="cpu",
                weights_only=False,
            )
            set_seed(
                int(entry["seed"]),
                deterministic=True,
                num_threads=int(training_config["num_threads"]),
            )
            encoder = GraphQuestionEncoder(
                vocabulary,
                embedding_dim=embedding_dim,
                dropout=float(model_config["encoder"]["dropout"]),
            )
            encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
            model = BaselineAnswerModel(embedding_dim)
            optimizer = torch.optim.AdamW(model.parameters())
            load_checkpoint(
                checkpoint_file,
                model=model,
                optimizer=optimizer,
                expected_config=checkpoint["config"],
                expected_seed=int(entry["seed"]),
                map_location="cpu",
            )
            model.eval()
            examples: list[dict[str, Any]] = []
            with torch.no_grad():
                for record in test:
                    qa_id = str(record["qa_id"])
                    retrieved = retrieve_subgraph(
                        graph,
                        record,
                        graph_id=graph_digest,
                        settings=settings,
                        example_id=qa_id,
                    )
                    candidates = tuple(retrieved["candidate_answer_ids"])[:max_candidates]
                    gold = set(record["accepted_answer_ids"])
                    if not candidates or set(gold).isdisjoint(set(candidates)):
                        status = "failure"
                    else:
                        encoded = encoder(retrieved)
                        memory = torch.cat(
                            (
                                encoded.context_embedding.unsqueeze(0),
                                encoded.node_embeddings,
                                encoded.edge_embeddings,
                            ),
                            dim=0,
                        )
                        memory_type_ids = torch.cat(
                            (
                                torch.zeros(1, dtype=torch.int64),
                                torch.ones(encoded.node_embeddings.shape[0], dtype=torch.int64),
                                torch.full((encoded.edge_embeddings.shape[0],), 2, dtype=torch.int64),
                            )
                        )
                        targets = torch.tensor(
                            [float(candidate in gold) for candidate in encoded.candidate_ids],
                            dtype=encoded.candidate_embeddings.dtype,
                        )
                        batch = collate_encoded_examples([{
                            "encoder_memory": memory,
                            "encoder_memory_type_ids": memory_type_ids,
                            "context_embeddings": encoded.context_embedding,
                            "candidate_embeddings": encoded.candidate_embeddings,
                            "answer_targets": targets,
                            "qa_id": qa_id,
                            "candidate_ids": encoded.candidate_ids,
                        }])
                        logits = model(batch)
                        probabilities = torch.sigmoid(logits)[0, :len(candidates)].tolist()
                        predicted = [
                            candidate
                            for candidate, score in zip(candidates, probabilities, strict=True)
                            if score >= 0.5
                        ]
                        if not predicted:
                            predicted = [candidates[int(torch.tensor(probabilities).argmax().item())]]
                        status = "success" if set(predicted) == set(gold) else "failure"
                    examples.append({
                        "qa_id": qa_id,
                        "status": status,
                        "utilization": {
                            "active_state_count": 0.0,
                            "active_state_fraction": 0.0,
                            "mean_state_norm": 0.0,
                            "state_variance": 0.0,
                            "effective_state_rank": 0.0,
                            "effective_state_rank_fraction": 0.0,
                            "step_norm_entropy": 0.0,
                            "adjacent_cosine_similarity": 0.0,
                            "mean_absolute_activation": 0.0,
                        },
                    })
            checkpoint_examples[checkpoint_id] = examples
            continue

        checkpoint_path = entry["path"]
        checkpoint_file = Path(checkpoint_path)
        if not checkpoint_file.is_absolute():
            checkpoint_file = root_path / checkpoint_file
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        set_seed(int(entry["seed"]), deterministic=True, num_threads=int(training_config["num_threads"]))
        encoder = GraphQuestionEncoder(
            vocabulary,
            embedding_dim=embedding_dim,
            dropout=float(model_config["encoder"]["dropout"]),
        )
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        model = SELRAnswerModel(
            embedding_dim,
            latent_dim,
            int(configuration["max_steps"]),
            bottleneck_enabled=bool(configuration["bottleneck_enabled"]),
        )
        optimizer = torch.optim.AdamW(model.parameters())
        load_checkpoint(
            checkpoint_file,
            model=model,
            optimizer=optimizer,
            expected_config=checkpoint["config"],
            expected_seed=int(entry["seed"]),
            map_location="cpu",
        )
        model.eval()

        examples: list[dict[str, Any]] = []
        with torch.no_grad():
            for record in test:
                qa_id = str(record["qa_id"])
                retrieved = retrieve_subgraph(
                    graph,
                    record,
                    graph_id=graph_digest,
                    settings=settings,
                    example_id=qa_id,
                )
                candidates = tuple(retrieved["candidate_answer_ids"])[:max_candidates]
                gold = set(record["accepted_answer_ids"])
                if not candidates or set(gold).isdisjoint(set(candidates)):
                    status = "failure"
                    utilization = latent_state_metrics(
                        torch.zeros((1, int(configuration["max_steps"]), latent_dim)),
                        torch.ones((1, int(configuration["max_steps"])), dtype=torch.bool),
                    )
                else:
                    encoded = encoder(retrieved)
                    memory = torch.cat(
                        (
                            encoded.context_embedding.unsqueeze(0),
                            encoded.node_embeddings,
                            encoded.edge_embeddings,
                        ),
                        dim=0,
                    )
                    memory_type_ids = torch.cat(
                        (
                            torch.zeros(1, dtype=torch.int64),
                            torch.ones(encoded.node_embeddings.shape[0], dtype=torch.int64),
                            torch.full((encoded.edge_embeddings.shape[0],), 2, dtype=torch.int64),
                        )
                    )
                    targets = torch.tensor(
                        [float(candidate in gold) for candidate in encoded.candidate_ids],
                        dtype=encoded.candidate_embeddings.dtype,
                    )
                    batch = collate_encoded_examples([{
                        "encoder_memory": memory,
                        "encoder_memory_type_ids": memory_type_ids,
                        "context_embeddings": encoded.context_embedding,
                        "candidate_embeddings": encoded.candidate_embeddings,
                        "answer_targets": targets,
                        "qa_id": qa_id,
                        "candidate_ids": encoded.candidate_ids,
                    }])
                    inputs = {
                        "encoder_memory": batch["encoder_memory"],
                        "encoder_memory_mask": batch["encoder_memory_mask"],
                    }
                    reasoned_states, reasoned_mask = model._reason(inputs)
                    utilization = latent_state_metrics(reasoned_states[0], reasoned_mask[0])
                    logits = model(batch)
                    probabilities = torch.sigmoid(logits)[0, :len(candidates)].tolist()
                    predicted = [
                        candidate
                        for candidate, score in zip(candidates, probabilities, strict=True)
                        if score >= 0.5
                    ]
                    if not predicted:
                        predicted = [candidates[int(torch.tensor(probabilities).argmax().item())]]
                    status = "success" if set(predicted) == set(gold) else "failure"
                examples.append({
                    "qa_id": qa_id,
                    "status": status,
                    "utilization": utilization,
                })
        checkpoint_examples[checkpoint_id] = examples

    report = build_task83_utilization_report(
        manifest,
        test,
        checkpoint_examples,
    )
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root_path / destination
    version_dir = destination / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    json_path = version_dir / "latent_state_utilization.json"
    checksum_path = version_dir / "latent_state_utilization.json.sha256"
    if json_path.exists() or checksum_path.exists():
        raise FileExistsError(f"Task 83 utilization artifact already exists: {json_path}")
    encoded = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with json_path.open("xb") as stream:
        stream.write(encoded)
    with checksum_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(hashlib.sha256(encoded).hexdigest() + "\n")
    return report


measure_latent_utilization = latent_state_metrics
analyze_task83_utilization = build_task83_utilization_report
build_latent_utilization_report = build_task83_utilization_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 83 latent-state utilization")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/task83_latent_utilization"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    report = run_task83_latent_utilization(
        freeze_manifest=args.freeze_manifest,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        root=args.root,
    )
    print(json.dumps({
        "status": report["status"],
        "task_id": 83,
        "checkpoint_count": report["checkpoint_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
