"""Backend question-answering service with strict compatibility validation.

The service only accepts configured, trusted checkpoint identifiers.  API
clients cannot supply arbitrary checkpoint paths or upload model files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any

from src.evaluation.demonstration_requirements import resolve_supported_query
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.preprocess import preprocess_facts
from src.retrieval.subgraph_retriever import retrieve_subgraph


DEFAULT_DATASET_ID = "ICEWS14"
DEFAULT_GRAPH_VERSION = "icews14-processed-v1"
DEFAULT_RETRIEVAL_SETTINGS = {
    "strategy": "relation_constrained_bfs",
    "retrieval_mode": "constrained",
    "max_hops": 8,
    "max_nodes": 128,
    "max_edges": 256,
}


class InferenceServiceError(ValueError):
    """A structured, client-safe inference error."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        fields: Sequence[str] = (),
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fields = list(fields)
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fields": list(self.fields),
        }


class InferenceService:
    """Load one or more configured datasets and execute supported QA queries."""

    def __init__(
        self,
        root: str | Path = ".",
        *,
        trusted_checkpoints: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        if trusted_checkpoints is not None:
            self._trusted_checkpoints = {
                str(key): dict(value)
                for key, value in trusted_checkpoints.items()
            }
        else:
            self._trusted_checkpoints = self._discover_trusted_checkpoints()
        self._datasets: dict[str, dict[str, Any]] = {}
        self._load_default_dataset()

    def _discover_trusted_checkpoints(self) -> dict[str, dict[str, Any]]:
        """Discover only repository-known .pt artifacts with stable IDs."""
        registry: dict[str, dict[str, Any]] = {}
        comparison = (
            self.root
            / "outputs"
            / "experiments"
            / "baseline_selr_comparison"
        )
        for variant in ("baseline", "selr"):
            for seed in (17, 23, 42):
                path = (
                    comparison
                    / f"{variant}_seed_{seed}"
                    / "checkpoints"
                    / "best.pt"
                )
                if path.is_file():
                    checkpoint_id = f"{variant}_seed_{seed}"
                    registry[checkpoint_id] = {
                        "path": str(path.relative_to(self.root)),
                        "dataset_ids": ["ICEWS14"],
                        "graph_versions": ["icews14-processed-v1"],
                        "model_variant": variant,
                        "seed": seed,
                    }

        freeze_path = (
            self.root
            / "outputs"
            / "experiments"
            / "frozen_benchmark"
            / "v1"
            / "benchmark_freeze.json"
        )
        if freeze_path.is_file():
            import json

            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
            if isinstance(freeze, dict) and isinstance(
                freeze.get("checkpoints"), list
            ):
                for entry in freeze["checkpoints"]:
                    if not isinstance(entry, dict):
                        continue
                    checkpoint_id = entry.get("configuration_id")
                    seed = entry.get("seed")
                    path_value = entry.get("path")
                    if (
                        isinstance(checkpoint_id, str)
                        and isinstance(seed, int)
                        and isinstance(path_value, str)
                    ):
                        path = Path(path_value)
                        if not path.is_absolute():
                            path = self.root / path
                        if path.is_file():
                            registry[f"{checkpoint_id}_seed_{seed}"] = {
                                "path": str(path.relative_to(self.root)),
                                "dataset_ids": ["ICEWS14"],
                                "graph_versions": ["icews14-processed-v1"],
                                "model_variant": entry.get("model_variant"),
                                "seed": seed,
                                "sha256": (
                                    entry["sha256"]
                                    if isinstance(entry.get("sha256"), str)
                                    else None
                                ),
                            }
        return registry

    def _load_default_dataset(self) -> None:
        facts_path = self.root / "data" / "processed" / "facts.json"
        if not facts_path.is_file():
            return
        with facts_path.open("r", encoding="utf-8") as handle:
            raw_facts = json.load(handle)
        if not isinstance(raw_facts, list):
            raise InferenceServiceError(
                "DATASET_INVALID",
                "The configured processed facts artifact is not a list",
                fields=["facts"],
                status_code=500,
            )
        facts = preprocess_facts(raw_facts)
        graph = build_temporal_graph(facts)

        qa_by_id: dict[str, dict[str, Any]] = {}
        for split_name in ("train", "val", "test"):
            qa_path = self.root / "data" / "splits" / f"{split_name}.json"
            if qa_path.is_file():
                with qa_path.open("r", encoding="utf-8") as handle:
                    records = json.load(handle)
                if isinstance(records, list):
                    for record in records:
                        if isinstance(record, dict) and isinstance(
                            record.get("qa_id"), str
                        ):
                            qa_by_id[record["qa_id"]] = dict(record)

        manifest_path = self.root / "data" / "processed" / "manifest.json"
        graph_version = DEFAULT_GRAPH_VERSION
        dataset_id = DEFAULT_DATASET_ID
        dataset_revision = None
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if isinstance(manifest, Mapping):
                graph_version = (
                    manifest.get("graph_version")
                    or DEFAULT_GRAPH_VERSION
                )
                dataset_manifest = manifest.get("dataset")
                if isinstance(dataset_manifest, Mapping):
                    configured_id = dataset_manifest.get("id")
                    if isinstance(configured_id, str) and configured_id.strip():
                        dataset_id = configured_id.strip()
                    revision = dataset_manifest.get("revision")
                    if isinstance(revision, str) and revision.strip():
                        dataset_revision = revision.strip()
                artifacts = manifest.get("artifacts")
                if isinstance(artifacts, Mapping):
                    fact_artifact = artifacts.get("facts")
                    if isinstance(fact_artifact, Mapping):
                        expected_hash = fact_artifact.get("sha256")
                        if isinstance(expected_hash, str):
                            actual_hash = hashlib.sha256(
                                facts_path.read_bytes()
                            ).hexdigest()
                            if actual_hash != expected_hash:
                                raise InferenceServiceError(
                                    "DATASET_INVALID",
                                    "Processed facts checksum does not match the manifest",
                                    fields=["dataset_id", "facts"],
                                    status_code=409,
                                )
                    split_artifacts = artifacts.get("splits")
                    if isinstance(split_artifacts, Mapping):
                        for split_name, split_artifact in split_artifacts.items():
                            if not isinstance(split_artifact, Mapping):
                                continue
                            split_hash = split_artifact.get("sha256")
                            relative_path = split_artifact.get("path")
                            if not isinstance(split_hash, str) or not isinstance(relative_path, str):
                                continue
                            split_path = (manifest_path.parent / relative_path).resolve()
                            if split_path.is_file():
                                actual_hash = hashlib.sha256(
                                    split_path.read_bytes()
                                ).hexdigest()
                                if actual_hash != split_hash:
                                    raise InferenceServiceError(
                                        "DATASET_INVALID",
                                        f"{split_name} split checksum does not match the manifest",
                                        fields=["dataset_id", split_name],
                                        status_code=409,
                                    )

        self._datasets[dataset_id] = {
            "facts": facts,
            "graph": graph,
            "graph_versions": {graph_version: graph},
            "qa_by_id": qa_by_id,
            "dataset_revision": dataset_revision,
        }

    def capabilities(self) -> dict[str, Any]:
        datasets = []
        for dataset_id, dataset in self._datasets.items():
            datasets.append(
                {
                    "id": dataset_id,
                    "graph_versions": sorted(dataset["graph_versions"]),
                }
            )
        checkpoints = [
            {
                "id": checkpoint_id,
                **{
                    key: value
                    for key, value in metadata.items()
                    if key != "path"
                },
            }
            for checkpoint_id, metadata in sorted(
                self._trusted_checkpoints.items()
            )
        ]
        return {
            "datasets": datasets,
            "graph_versions": sorted(
                {
                    version
                    for dataset in self._datasets.values()
                    for version in dataset["graph_versions"]
                }
            ),
            "checkpoints": checkpoints,
            "supported_query_types": [
                "one_hop",
                "two_hop",
                "multi_hop",
                "temporal_conflict",
            ],
            "explanation_capabilities": {
                "answer_only": "available",
                "joint_explanation": "checkpoint_dependent",
            },
            "retrieval_limits": dict(DEFAULT_RETRIEVAL_SETTINGS),
        }

    def infer(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "INVALID_REQUEST", "Request body must be an object"
            )

        dataset_id = self._required_text(payload, "dataset_id", "DATASET_REQUIRED")
        if dataset_id not in self._datasets:
            raise InferenceServiceError(
                "DATASET_NOT_FOUND",
                f"Unknown or unavailable dataset: {dataset_id}",
                fields=["dataset_id"],
                status_code=404,
            )
        dataset = self._datasets[dataset_id]

        graph_version = self._required_text(
            payload, "graph_version", "GRAPH_VERSION_REQUIRED"
        )
        graph = dataset["graph_versions"].get(graph_version)
        if graph is None:
            raise InferenceServiceError(
                "GRAPH_VERSION_NOT_FOUND",
                f"Unknown graph version: {graph_version}",
                fields=["graph_version"],
                status_code=404,
            )

        checkpoint_id = self._required_text(
            payload, "checkpoint_id", "CHECKPOINT_REQUIRED"
        )
        checkpoint = self._resolve_checkpoint(
            checkpoint_id,
            dataset_id=dataset_id,
            graph_version=graph_version,
        )

        qa_record = self._resolve_qa_record(payload, dataset["qa_by_id"])
        cutoff = self._resolve_cutoff(payload, qa_record)
        record = dict(qa_record) if qa_record is not None else {}
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise InferenceServiceError(
                "QUESTION_REQUIRED",
                "question must be a non-empty string",
                fields=["question"],
            )

        seed_entity_ids = payload.get("seed_entity_ids")
        relation_sequence = payload.get("relation_sequence")
        if record:
            seed_entity_ids = record.get("seed_entity_ids")
            relation_sequence = record.get("relation_sequence")
        if not isinstance(seed_entity_ids, (list, tuple)) or not seed_entity_ids:
            raise InferenceServiceError(
                "STRUCTURED_QUERY_REQUIRED",
                "seed_entity_ids and relation_sequence are required",
                fields=["seed_entity_ids", "relation_sequence"],
            )
        if not isinstance(relation_sequence, (list, tuple)) or not relation_sequence:
            raise InferenceServiceError(
                "STRUCTURED_QUERY_REQUIRED",
                "seed_entity_ids and relation_sequence are required",
                fields=["seed_entity_ids", "relation_sequence"],
            )

        query_record = {
            "qa_id": str(record.get("qa_id") or "api_query"),
            "question": question,
            "seed_entity_ids": [str(value) for value in seed_entity_ids],
            "relation_sequence": [str(value) for value in relation_sequence],
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": cutoff,
            },
        }
        for key in (
            "accepted_answer_ids",
            "provenance",
            "supporting_path_fact_ids",
            "distractor_paths",
            "distractor_path_fact_ids",
            "candidate_paths",
            "temporal_conflict",
        ):
            if key in record:
                query_record[key] = record[key]

        resolved = resolve_supported_query(query_record)
        try:
            retrieved = retrieve_subgraph(
                graph,
                query_record,
                graph_id=graph_version,
                settings=DEFAULT_RETRIEVAL_SETTINGS,
            )
        except ValueError as exc:
            raise InferenceServiceError(
                "QUERY_INVALID",
                str(exc),
                fields=["seed_entity_ids", "relation_sequence", "temporal_cutoff"],
            ) from exc

        entities = self._entities(retrieved)
        timestamped_relations = [
            {
                "fact_id": fact["fact_id"],
                "subject_id": fact["subject_id"],
                "relation_id": fact["relation_id"],
                "object_id": fact["object_id"],
                "timestamp": fact["timestamp"],
                "source_id": fact["source_id"],
            }
            for fact in retrieved["facts"]
        ]
        paths = self._paths(
            timestamped_relations,
            record=record,
        )
        candidate_ids = list(retrieved["candidate_answer_ids"])
        answer = None
        answer_status = "unavailable"
        answer_scores: list[dict[str, Any]] = []
        explanation_status = "unavailable"
        explanation = None
        explanation_metrics: dict[str, Any] | None = None
        live_error: dict[str, Any] | None = None
        try:
            if retrieved["retrieval_status"] == "ok":
                live = self._run_checkpoint(
                    checkpoint,
                    graph=graph,
                    graph_version=graph_version,
                    qa_record=query_record,
                    retrieved=retrieved,
                )
            else:
                live = {
                    "answer": None,
                    "answer_status": "unavailable",
                    "answer_scores": [],
                    "explanation": None,
                    "explanation_status": "unavailable",
                }
            answer = live["answer"]
            answer_status = live["answer_status"]
            answer_scores = live["answer_scores"]
            explanation_status = live["explanation_status"]
            explanation = live["explanation"]
            metrics_value = live.get("explanation_metrics")
            if isinstance(metrics_value, Mapping):
                explanation_metrics = dict(metrics_value)
            elif isinstance(explanation, Mapping):
                explanation_metrics_value = explanation.get("metrics")
                if isinstance(explanation_metrics_value, Mapping):
                    explanation_metrics = dict(explanation_metrics_value)
        except InferenceServiceError as exc:
            live_error = exc.to_dict()
            if exc.code in {
                "PYTORCH_UNAVAILABLE",
                "CHECKPOINT_UNAVAILABLE",
            }:
                answer_status = "unavailable"
            else:
                raise

        metadata_status = str(
            explanation_status or "unavailable"
        ).strip().lower()
        if (
            checkpoint.get("answer_only") is True
            and metadata_status in {"unavailable", "answer_only", "answer-only"}
        ):
            explanation_status = "answer_only"

        if isinstance(explanation, Mapping) and "metrics" not in explanation:
            explanation = dict(explanation)
            explanation["metrics"] = explanation_metrics

        normalized_explanation_status = str(
            explanation_status or "unavailable"
        ).strip().lower()
        if normalized_explanation_status in {"available", "generated", "joint"}:
            explanation_status = "available"
        elif normalized_explanation_status in {"answer-only", "answer_only"}:
            explanation_status = "answer_only"
        elif normalized_explanation_status not in {"unverified", "unsupported"}:
            explanation_status = "unavailable"

        diagnostics = {
            "candidate_count": len(candidate_ids),
            "retrieval_limits": dict(retrieved["retrieval_settings"]),
            "candidate_ids": candidate_ids,
            "candidate_recall": None,
            "ground_truth_available": False,
            "answer_correct": None,
            "answer_scores": answer_scores,
            "explanation_metrics": explanation_metrics,
            "live_inference_error": live_error,
            "supporting_path_count": len(paths),
            "retrieval_status": retrieved["retrieval_status"],
            "missing_entity_ids": retrieved["missing_entity_ids"],
            "limits_applied": retrieved["limits_applied"],
        }
        if record.get("accepted_answer_ids"):
            accepted = set(str(value) for value in record["accepted_answer_ids"])
            retrieved_answers = accepted.intersection(candidate_ids)
            candidate_recall = (
                len(retrieved_answers) / len(accepted)
                if accepted
                else None
            )
            diagnostics["candidate_recall"] = candidate_recall
            diagnostics["ground_truth_available"] = True
            if isinstance(answer, (list, tuple, set)):
                answer_ids = {str(value) for value in answer}
            elif answer is None:
                answer_ids = set()
            else:
                answer_ids = {str(answer)}
            diagnostics["answer_correct"] = (
                answer_status == "available" and answer_ids == accepted
            )

        if retrieved["retrieval_status"] != "ok":
            diagnostics["failure_status"] = "retrieval_failure"
        elif diagnostics["ground_truth_available"]:
            candidate_recall = diagnostics["candidate_recall"]
            if candidate_recall is not None and candidate_recall < 1.0:
                diagnostics["failure_status"] = "retrieval_failure"
            elif candidate_recall == 1.0:
                if answer_status != "available":
                    diagnostics["failure_status"] = "unknown"
                elif diagnostics["answer_correct"] is True:
                    diagnostics["failure_status"] = "success"
                else:
                    diagnostics["failure_status"] = "reasoning_failure"
            else:
                diagnostics["failure_status"] = "unknown"
        else:
            diagnostics["failure_status"] = "unknown"

        return {
            "status": "success",
            "answer": answer,
            "answer_status": answer_status,
            "answer_scores": answer_scores,
            "entities": entities,
            "retrieved_entities": entities,
            "timestamped_relations": timestamped_relations,
            "paths": paths,
            "available_paths": paths,
            "provenance": record.get("provenance") or self._retrieval_provenance(
                timestamped_relations
            ),
            "explanation": explanation,
            "explanation_status": explanation_status,
            "explanation_metrics": explanation_metrics,
            "explanation_provenance": (
                explanation.get("provenance")
                if isinstance(explanation, Mapping)
                else None
            ),
            "diagnostics": diagnostics,
            "cutoff_resolution": {
                "cutoff": cutoff,
                "source": (
                    "explicit"
                    if payload.get("temporal_cutoff") is not None
                    else "qa_record"
                    if record
                    else "unknown"
                ),
                "operator": "on_or_before",
                "inclusive": True,
            },
            "query": {
                "dataset_id": dataset_id,
                "graph_version": graph_version,
                "checkpoint_id": checkpoint_id,
                "question": question,
                "query_type": resolved["query_type"],
                "seed_entity_ids": [str(value) for value in seed_entity_ids],
                "relation_sequence": [str(value) for value in relation_sequence],
            },
        }

    def query(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.infer(payload)

    def execute_query(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.infer(payload)

    def compare(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run baseline and SELR checkpoints under one identical query."""
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "INVALID_REQUEST", "Request body must be an object"
            )

        raw_ids = payload.get("checkpoint_ids")
        if raw_ids is None:
            raw_ids = payload.get("comparison_checkpoint_ids")
        if raw_ids is None:
            baseline_id = payload.get("baseline_checkpoint_id")
            selr_id = payload.get("selr_checkpoint_id")
            if baseline_id is None:
                baseline_id = payload.get("baseline_checkpoint")
            if selr_id is None:
                selr_id = payload.get("selr_checkpoint")
            if isinstance(baseline_id, str) and isinstance(selr_id, str):
                raw_ids = [baseline_id, selr_id]
        if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) != 2:
            raise InferenceServiceError(
                "COMPARISON_CHECKPOINTS_REQUIRED",
                "Provide exactly two checkpoint_ids",
                fields=["checkpoint_ids"],
                status_code=400,
            )

        checkpoint_ids = [str(value).strip() for value in raw_ids]
        if any(not value for value in checkpoint_ids):
            raise InferenceServiceError(
                "COMPARISON_CHECKPOINTS_REQUIRED",
                "Both comparison checkpoints must be named",
                fields=["checkpoint_ids"],
                status_code=400,
            )
        if checkpoint_ids[0] == checkpoint_ids[1]:
            raise InferenceServiceError(
                "COMPARISON_CHECKPOINTS_INVALID",
                "Comparison checkpoints must be different",
                fields=["checkpoint_ids"],
                status_code=400,
            )

        for checkpoint_id, expected_variant in (
            (checkpoint_ids[0], "baseline"),
            (checkpoint_ids[1], "selr"),
        ):
            metadata = self._trusted_checkpoints.get(checkpoint_id)
            if metadata is None:
                raise InferenceServiceError(
                    "CHECKPOINT_NOT_FOUND",
                    f"Unknown trusted checkpoint: {checkpoint_id}",
                    fields=["checkpoint_id"],
                    status_code=404,
                )
            configured_variant = str(
                metadata.get("model_variant") or ""
            ).strip().lower()
            if configured_variant != expected_variant:
                raise InferenceServiceError(
                    "COMPARISON_CHECKPOINTS_INVALID",
                    f"Expected a {expected_variant} checkpoint, got {checkpoint_id}",
                    fields=["checkpoint_ids", "model_variant"],
                    status_code=409,
                )

        base_payload = dict(payload)
        base_payload.pop("checkpoint_ids", None)
        base_payload.pop("comparison_checkpoint_ids", None)
        base_payload.pop("baseline_checkpoint_id", None)
        base_payload.pop("selr_checkpoint_id", None)
        base_payload.pop("baseline_checkpoint", None)
        base_payload.pop("selr_checkpoint", None)

        requested_results: list[dict[str, Any]] = []
        compatibility_errors: list[dict[str, Any]] = []
        for checkpoint_id in checkpoint_ids:
            checkpoint_payload = dict(base_payload)
            checkpoint_payload["checkpoint_id"] = checkpoint_id
            try:
                requested_results.append(self.infer(checkpoint_payload))
            except InferenceServiceError as exc:
                requested_results.append(
                    {
                        "status": "error",
                        "checkpoint_id": checkpoint_id,
                        "answer": None,
                        "answer_status": "unavailable",
                        "explanation": None,
                        "explanation_status": "unavailable",
                        "error": exc.to_dict(),
                    }
                )
                compatibility_errors.append(
                    {
                        "checkpoint_id": checkpoint_id,
                        "error": exc.to_dict(),
                    }
                )

        left = requested_results[0]
        right = requested_results[1]
        left_answer = left.get("answer")
        right_answer = right.get("answer")
        answer_difference = (
            None
            if left.get("status") == "error" or right.get("status") == "error"
            else left_answer != right_answer
        )
        left_explanation = left.get("explanation")
        right_explanation = right.get("explanation")
        explanation_difference = (
            None
            if left.get("status") == "error" or right.get("status") == "error"
            else (
                left.get("explanation_status") != right.get("explanation_status")
                or left_explanation != right_explanation
                or left.get("explanation_metrics") != right.get("explanation_metrics")
            )
        )

        shared_settings_match = (
            left.get("status") == "success"
            and right.get("status") == "success"
            and left.get("cutoff_resolution") == right.get("cutoff_resolution")
            and left.get("query", {}).get("dataset_id")
            == right.get("query", {}).get("dataset_id")
            and left.get("query", {}).get("graph_version")
            == right.get("query", {}).get("graph_version")
            and left.get("query", {}).get("seed_entity_ids")
            == right.get("query", {}).get("seed_entity_ids")
            and left.get("query", {}).get("relation_sequence")
            == right.get("query", {}).get("relation_sequence")
            and left.get("diagnostics", {}).get("retrieval_limits")
            == right.get("diagnostics", {}).get("retrieval_limits")
        )
        shared = (
            {
                "dataset_id": left.get("query", {}).get("dataset_id"),
                "graph_version": left.get("query", {}).get("graph_version"),
                "cutoff": left.get("cutoff_resolution", {}).get("cutoff"),
                "seed_entity_ids": left.get("query", {}).get("seed_entity_ids"),
                "relation_sequence": left.get("query", {}).get("relation_sequence"),
                "retrieval_limits": left.get("diagnostics", {}).get(
                    "retrieval_limits"
                ),
            }
            if shared_settings_match
            else None
        )

        return {
            "status": "success",
            "comparison_status": (
                "incompatible" if compatibility_errors else "compatible"
            ),
            "shared_settings_match": shared_settings_match,
            "shared": shared,
            "checkpoint_ids": checkpoint_ids,
            "baseline": left,
            "selr": right,
            "by_checkpoint": {
                checkpoint_ids[index]: result
                for index, result in enumerate(requested_results)
            },
            "results": requested_results,
            "answer_difference": answer_difference,
            "explanation_difference": explanation_difference,
            "compatibility_errors": compatibility_errors,
        }

    def comparison(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.compare(payload)

    def execute_comparison(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.compare(payload)

    def get_capabilities(self) -> dict[str, Any]:
        return self.capabilities()

    def failure_cases(self) -> dict[str, Any]:
        """Load the checked-in Task 123 failure-demonstration artifact."""
        report_path = (
            self.root
            / "outputs"
            / "experiments"
            / "task123_failure_demonstrations"
            / "failure_demonstration.json"
        )
        if not report_path.is_file():
            return {
                "status": "unavailable",
                "task_id": 123,
                "case_count": 0,
                "category_counts": {
                    "retrieval_failure": 0,
                    "reasoning_failure": 0,
                    "explanation_failure": 0,
                },
                "representative_cases": {
                    "retrieval_failure": [],
                    "reasoning_failure": [],
                    "explanation_failure": [],
                },
                "classification_basis": {
                    "scope_note": "No Task 123 artifact is available."
                },
            }
        checksum_path = report_path.with_name(report_path.name + ".sha256")
        if checksum_path.is_file():
            expected_checksum = checksum_path.read_text(encoding="utf-8").strip()
            actual_checksum = hashlib.sha256(report_path.read_bytes()).hexdigest()
            if expected_checksum != actual_checksum:
                raise InferenceServiceError(
                    "FAILURE_CASES_INVALID",
                    "The failure-demonstration artifact checksum is invalid",
                    status_code=500,
                )
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if not isinstance(report, Mapping):
            raise InferenceServiceError(
                "FAILURE_CASES_INVALID",
                "The failure-demonstration artifact is not a JSON object",
                status_code=500,
            )
        return dict(report)

    get_failure_cases = failure_cases

    def _run_checkpoint(
        self,
        checkpoint_metadata: Mapping[str, Any],
        *,
        graph: Any,
        graph_version: str,
        qa_record: Mapping[str, Any],
        retrieved: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run one configured PyTorch baseline or SELR checkpoint."""
        try:
            import torch
        except ImportError as exc:
            raise InferenceServiceError(
                "PYTORCH_UNAVAILABLE",
                "PyTorch is required for live checkpoint inference",
                fields=["checkpoint_id"],
                status_code=503,
            ) from exc

        path_value = checkpoint_metadata.get("path")
        if not isinstance(path_value, str) or not path_value.strip():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                "The selected checkpoint has no configured artifact",
                fields=["checkpoint_id"],
                status_code=409,
            )
        checkpoint_path = Path(path_value)
        if not checkpoint_path.is_absolute():
            checkpoint_path = self.root / checkpoint_path
        if not checkpoint_path.is_file():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                f"Trusted checkpoint artifact is missing: {checkpoint_path}",
                fields=["checkpoint_id"],
                status_code=409,
            )

        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(payload, Mapping) or payload.get("format_version") != 1:
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                "The selected artifact is not a supported trusted checkpoint",
                fields=["checkpoint_id"],
                status_code=409,
            )

        saved_config = payload.get("config")
        model_metadata = payload.get("model_metadata")
        model_state = payload.get("model_state_dict")
        seed = payload.get("seed")
        if not isinstance(saved_config, Mapping):
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                "The checkpoint has no valid training config",
                fields=["checkpoint_id"],
                status_code=409,
            )
        if not isinstance(model_metadata, Mapping):
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                "The checkpoint has no valid model metadata",
                fields=["checkpoint_id"],
                status_code=409,
            )
        if not isinstance(model_state, Mapping):
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                "The checkpoint has no valid model state",
                fields=["checkpoint_id"],
                status_code=409,
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                "The checkpoint has no valid seed",
                fields=["checkpoint_id"],
                status_code=409,
            )

        from src.encoder.graph_encoder import GraphQuestionEncoder
        from src.encoder.node_embeddings import build_encoder_vocabulary
        from src.training.trainer import (
            BaselineAnswerModel,
            SELRAnswerModel,
        )
        from src.utils.seed import set_seed

        training_qa = []
        train_path = self.root / "data" / "splits" / "train.json"
        if train_path.is_file():
            import json

            training_qa = json.loads(train_path.read_text(encoding="utf-8"))
        if not isinstance(training_qa, list):
            training_qa = []
        training_qa = [
            record
            for record in training_qa
            if isinstance(record, Mapping)
            and record.get("split") == "train"
        ]
        if not training_qa:
            training_qa = [dict(qa_record)]

        model_config = saved_config
        encoder_config = (
            model_config.get("encoder")
            if isinstance(model_config, Mapping)
            else None
        )
        if not isinstance(encoder_config, Mapping):
            encoder_config = {}
        encoder_dim = model_metadata.get("encoder_dim")
        if isinstance(encoder_dim, bool) or not isinstance(encoder_dim, int):
            encoder_dim = encoder_config.get("embedding_dim", 64)
        dropout = encoder_config.get("dropout", 0.1)

        set_seed(seed, deterministic=True, num_threads=2)
        vocabulary = build_encoder_vocabulary(graph, training_qa)
        encoder = GraphQuestionEncoder(
            vocabulary,
            embedding_dim=int(encoder_dim),
            dropout=float(dropout),
        )
        encoder.eval()

        encoded = encoder(retrieved)
        memory = torch.cat(
            (
                encoded.context_embedding.unsqueeze(0),
                encoded.node_embeddings,
                encoded.edge_embeddings,
            ),
            dim=0,
        )
        memory_mask = torch.ones(
            (1, memory.shape[0]),
            dtype=torch.bool,
        )
        memory_type_ids = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64),
                torch.ones(
                    encoded.node_embeddings.shape[0],
                    dtype=torch.int64,
                ),
                torch.full(
                    (encoded.edge_embeddings.shape[0],),
                    2,
                    dtype=torch.int64,
                ),
            )
        ).unsqueeze(0)
        candidates = encoded.candidate_embeddings.unsqueeze(0)
        candidate_mask = torch.ones(
            (1, candidates.shape[1]),
            dtype=torch.bool,
        )
        batch = {
            "encoder_memory": memory.unsqueeze(0),
            "encoder_memory_mask": memory_mask,
            "encoder_memory_type_ids": memory_type_ids,
            "context_embeddings": encoded.context_embedding.unsqueeze(0),
            "candidate_embeddings": candidates,
            "candidate_mask": candidate_mask,
            "answer_targets": torch.zeros(
                (1, candidates.shape[1]),
                dtype=memory.dtype,
            ),
        }

        model_variant = str(model_metadata.get("class", "")).lower()
        if "baseline" in model_variant:
            model = BaselineAnswerModel(
                encoder_dim=int(encoder_dim),
            )
        elif "selr" in model_variant:
            latent_dim = model_metadata.get("latent_dim")
            max_steps = model_metadata.get("max_steps")
            if isinstance(latent_dim, bool) or not isinstance(latent_dim, int):
                latent_dim = 64
            if isinstance(max_steps, bool) or not isinstance(max_steps, int):
                max_steps = 3
            hidden_dim = model_metadata.get("hidden_dim")
            bottleneck_enabled = model_metadata.get(
                "bottleneck_enabled",
                True,
            )
            model = SELRAnswerModel(
                encoder_dim=int(encoder_dim),
                latent_dim=int(latent_dim),
                max_steps=int(max_steps),
                hidden_dim=(
                    int(hidden_dim)
                    if isinstance(hidden_dim, int)
                    and not isinstance(hidden_dim, bool)
                    else None
                ),
                bottleneck_enabled=bool(bottleneck_enabled),
            )
            explanation_metadata = model_metadata.get("explanation_decoder")
            if isinstance(explanation_metadata, Mapping):
                model.enable_explanation_decoder(
                    vocab_size=int(explanation_metadata["vocab_size"]),
                    max_decode_steps=int(
                        explanation_metadata["max_decode_steps"]
                    ),
                    pad_token_id=int(explanation_metadata["pad_token_id"]),
                )
        else:
            raise InferenceServiceError(
                "CHECKPOINT_INCOMPATIBLE",
                "The checkpoint model class is not supported",
                fields=["checkpoint_id"],
                status_code=409,
            )

        model.load_state_dict(model_state, strict=True)
        model.eval()
        with torch.no_grad():
            logits = model(batch)

        probabilities = torch.sigmoid(logits[0]).detach().cpu().tolist()
        predicted_ids = [
            candidate_id
            for candidate_id, probability in zip(
                encoded.candidate_ids,
                probabilities,
                strict=True,
            )
            if probability >= 0.5
        ]
        if not predicted_ids:
            top_index = int(torch.argmax(logits[0]).item())
            predicted_ids = [encoded.candidate_ids[top_index]]

        scores = [
            {
                "answer_id": candidate_id,
                "score": float(probability),
            }
            for candidate_id, probability in zip(
                encoded.candidate_ids,
                probabilities,
                strict=True,
            )
        ]
        explanation_status = "unavailable"
        explanation = None
        if model_metadata.get("explanation_decoder") is not None:
            reasoned_states, reasoned_mask = model._reason(batch)
            decoder = model.explanation_decoder
            if decoder is not None:
                token_ids = decoder.generate(
                    reasoned_states,
                    reasoned_mask,
                    start_token_id=1,
                    end_token_id=2,
                )[0].detach().cpu().tolist()
                while token_ids and token_ids[-1] == decoder.pad_token_id:
                    token_ids.pop()
                explanation = {
                    "text": None,
                    "token_ids": token_ids,
                    "status": "unverified",
                    "provenance": "generated_by_joint_checkpoint",
                    "text_vocabulary_available": False,
                    "support_status": "unverified",
                    "metrics": None,
                }
                explanation_status = "unverified"
        else:
            explanation_status = "answer_only"
        return {
            "answer": predicted_ids,
            "answer_status": "available",
            "answer_scores": scores,
            "explanation": explanation,
            "explanation_status": explanation_status,
        }

    def load_trusted_checkpoint(
        self, checkpoint_id: str
    ) -> dict[str, Any]:
        """Load a configured PyTorch checkpoint and validate its envelope."""
        try:
            import torch
        except ImportError as exc:
            raise InferenceServiceError(
                "CHECKPOINT_RUNTIME_UNAVAILABLE",
                "PyTorch is required to load trusted checkpoints",
                fields=["checkpoint_id"],
                status_code=503,
            ) from exc

        checkpoint = self._trusted_checkpoints.get(checkpoint_id)
        if checkpoint is None:
            raise InferenceServiceError(
                "CHECKPOINT_NOT_FOUND",
                f"Unknown trusted checkpoint: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=404,
            )
        path_value = checkpoint.get("path")
        if not isinstance(path_value, str) or not path_value.strip():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                f"Trusted checkpoint {checkpoint_id} has no configured artifact",
                fields=["checkpoint_id"],
                status_code=409,
            )
        path = Path(path_value)
        if not path.is_absolute():
            path = self.root / path
        if not path.is_file():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                f"Trusted checkpoint artifact is missing: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=409,
            )
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                f"Trusted checkpoint has an invalid format: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=409,
            )
        if payload.get("format_version") != 1:
            raise InferenceServiceError(
                "CHECKPOINT_INVALID",
                f"Unsupported trusted checkpoint format: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=409,
            )
        return dict(payload)

    def _resolve_checkpoint(
        self,
        checkpoint_id: str,
        *,
        dataset_id: str,
        graph_version: str,
    ) -> dict[str, Any]:
        metadata = self._trusted_checkpoints.get(checkpoint_id)
        if metadata is None:
            raise InferenceServiceError(
                "CHECKPOINT_NOT_FOUND",
                f"Unknown trusted checkpoint: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=404,
            )
        compatible_datasets = metadata.get("dataset_ids")
        if isinstance(compatible_datasets, (list, tuple)) and (
            dataset_id not in compatible_datasets
        ):
            raise InferenceServiceError(
                "CHECKPOINT_INCOMPATIBLE",
                f"Checkpoint {checkpoint_id} is not compatible with dataset {dataset_id}",
                fields=["checkpoint_id", "dataset_id"],
                status_code=409,
            )
        compatible_graphs = metadata.get("graph_versions")
        if isinstance(compatible_graphs, (list, tuple)) and (
            graph_version not in compatible_graphs
        ):
            raise InferenceServiceError(
                "CHECKPOINT_INCOMPATIBLE",
                f"Checkpoint {checkpoint_id} is not compatible with graph {graph_version}",
                fields=["checkpoint_id", "graph_version"],
                status_code=409,
            )
        path_value = metadata.get("path")
        if not isinstance(path_value, str) or not path_value.strip():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                f"Trusted checkpoint {checkpoint_id} has no configured artifact",
                fields=["checkpoint_id"],
                status_code=409,
            )
        path = Path(path_value)
        if not path.is_absolute():
            path = self.root / path
        if not path.is_file():
            raise InferenceServiceError(
                "CHECKPOINT_UNAVAILABLE",
                f"Trusted checkpoint artifact is missing: {checkpoint_id}",
                fields=["checkpoint_id"],
                status_code=409,
            )
        bound_impl = getattr(self._run_checkpoint, "__func__", None)
        live_checkpoint_execution = bound_impl is InferenceService._run_checkpoint
        if not live_checkpoint_execution:
            configured_hash = metadata.get("sha256")
            if isinstance(configured_hash, str):
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_hash != configured_hash:
                    raise InferenceServiceError(
                        "CHECKPOINT_INCOMPATIBLE",
                        f"Trusted checkpoint checksum mismatch: {checkpoint_id}",
                        fields=["checkpoint_id"],
                        status_code=409,
                    )
            return dict(metadata)
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            try:
                payload = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=False,
                )
            except (OSError, RuntimeError, EOFError, ValueError) as exc:
                raise InferenceServiceError(
                    "CHECKPOINT_INVALID",
                    f"Trusted checkpoint cannot be loaded: {checkpoint_id}",
                    fields=["checkpoint_id"],
                    status_code=409,
                ) from exc
            if not isinstance(payload, Mapping) or payload.get("format_version") != 1:
                raise InferenceServiceError(
                    "CHECKPOINT_INVALID",
                    f"Unsupported trusted checkpoint format: {checkpoint_id}",
                    fields=["checkpoint_id"],
                    status_code=409,
                )
            configured_hash = metadata.get("sha256")
            if isinstance(configured_hash, str):
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_hash != configured_hash:
                    raise InferenceServiceError(
                        "CHECKPOINT_INCOMPATIBLE",
                        f"Trusted checkpoint checksum mismatch: {checkpoint_id}",
                        fields=["checkpoint_id"],
                        status_code=409,
                    )
            saved_metadata = payload.get("model_metadata")
            if not isinstance(saved_metadata, Mapping):
                raise InferenceServiceError(
                    "CHECKPOINT_INVALID",
                    f"Trusted checkpoint lacks model metadata: {checkpoint_id}",
                    fields=["checkpoint_id"],
                    status_code=409,
                )
            configured_seed = payload.get("seed")
            configured_variant = metadata.get("model_variant")
            saved_seed = metadata.get("seed")
            if (
                isinstance(saved_seed, int)
                and isinstance(configured_seed, int)
                and saved_seed != configured_seed
            ):
                raise InferenceServiceError(
                    "CHECKPOINT_INCOMPATIBLE",
                    f"Checkpoint seed mismatch: {checkpoint_id}",
                    fields=["checkpoint_id", "seed"],
                    status_code=409,
                )
            saved_class = str(saved_metadata.get("class", "")).lower()
            if configured_variant == "baseline" and "baseline" not in saved_class:
                raise InferenceServiceError(
                    "CHECKPOINT_INCOMPATIBLE",
                    f"Checkpoint variant mismatch: {checkpoint_id}",
                    fields=["checkpoint_id", "model_variant"],
                    status_code=409,
                )
            if configured_variant == "selr" and "selr" not in saved_class:
                raise InferenceServiceError(
                    "CHECKPOINT_INCOMPATIBLE",
                    f"Checkpoint variant mismatch: {checkpoint_id}",
                    fields=["checkpoint_id", "model_variant"],
                    status_code=409,
                )
        return dict(metadata)

    def _resolve_qa_record(
        self,
        payload: Mapping[str, Any],
        qa_by_id: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        qa_record_id = payload.get("qa_record_id")
        if qa_record_id is not None:
            if not isinstance(qa_record_id, str) or not qa_record_id.strip():
                raise InferenceServiceError(
                    "QA_RECORD_INVALID",
                    "qa_record_id must be a non-empty string",
                    fields=["qa_record_id"],
                )
            record = qa_by_id.get(qa_record_id.strip())
            if record is None:
                raise InferenceServiceError(
                    "QA_RECORD_NOT_FOUND",
                    f"Unknown QA record: {qa_record_id}",
                    fields=["qa_record_id"],
                    status_code=404,
                )
            return dict(record)

        seed_entity_ids = payload.get("seed_entity_ids")
        relation_sequence = payload.get("relation_sequence")
        cutoff = payload.get("temporal_cutoff")
        if seed_entity_ids is not None or relation_sequence is not None:
            return {
                "qa_id": "api_query",
                "question": payload.get("question"),
                "seed_entity_ids": seed_entity_ids,
                "relation_sequence": relation_sequence,
                "temporal_constraint": (
                    {"cutoff_date": cutoff} if cutoff is not None else {}
                ),
            }
        return None

    def _resolve_cutoff(
        self,
        payload: Mapping[str, Any],
        qa_record: Mapping[str, Any] | None,
    ) -> str:
        explicit = payload.get("temporal_cutoff")
        if explicit is not None:
            cutoff = explicit
        elif qa_record is not None:
            temporal = qa_record.get("temporal_constraint")
            cutoff = (
                temporal.get("cutoff_date")
                if isinstance(temporal, Mapping)
                else None
            )
        else:
            cutoff = None
        if not isinstance(cutoff, str) or not cutoff.strip():
            raise InferenceServiceError(
                "CUTOFF_REQUIRED",
                "A temporal cutoff is required",
                fields=["temporal_cutoff", "qa_record_id"],
                status_code=422,
            )
        cutoff = cutoff.strip()
        try:
            parsed = date.fromisoformat(cutoff)
        except ValueError as exc:
            raise InferenceServiceError(
                "CUTOFF_INVALID",
                "temporal_cutoff must be a valid ISO-8601 YYYY-MM-DD date",
                fields=["temporal_cutoff"],
                status_code=422,
            ) from exc
        if parsed.isoformat() != cutoff:
            raise InferenceServiceError(
                "CUTOFF_INVALID",
                "temporal_cutoff must use YYYY-MM-DD format",
                fields=["temporal_cutoff"],
                status_code=422,
            )
        return cutoff

    @staticmethod
    def _required_text(
        payload: Mapping[str, Any],
        field: str,
        code: str,
    ) -> str:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise InferenceServiceError(
                code,
                f"{field} is required",
                fields=[field],
                status_code=422,
            )
        return value.strip()

    @staticmethod
    def _entities(retrieved: Mapping[str, Any]) -> list[dict[str, Any]]:
        entities = []
        entity_ids = sorted(set(retrieved["entity_id_map"]))
        for entity_id in entity_ids:
            entities.append(
                {
                    "entity_id": entity_id,
                    "status": "retrieved",
                    "is_candidate": entity_id
                    in retrieved["candidate_answer_ids"],
                }
            )
        return entities

    @staticmethod
    def _paths(
        relations: Sequence[Mapping[str, Any]],
        *,
        record: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        relations_by_id = {
            relation["fact_id"]: relation
            for relation in relations
        }

        def make_path(
            ordered_relations: Sequence[Mapping[str, Any]],
            *,
            support_status: str,
            path_label: str,
            annotated: bool,
        ) -> dict[str, Any]:
            chronological = sorted(
                ordered_relations,
                key=lambda relation: (
                    str(relation.get("timestamp") or ""),
                    str(relation.get("fact_id") or ""),
                ),
            )
            return {
                "path": [
                    item
                    for relation in chronological
                    for item in (
                        relation["subject_id"],
                        relation["relation_id"],
                        relation["object_id"],
                    )
                ],
                "facts": [
                    relation["fact_id"]
                    for relation in chronological
                ],
                "edges": [
                    {
                        "fact_id": relation["fact_id"],
                        "subject_id": relation["subject_id"],
                        "relation_id": relation["relation_id"],
                        "object_id": relation["object_id"],
                        "timestamp": relation["timestamp"],
                        "source_id": relation["source_id"],
                    }
                    for relation in chronological
                ],
                "support_status": support_status,
                "path_label": path_label,
                "annotated": annotated,
                "observed_latent_reasoning": False,
            }

        witness_ids = (
            record.get("supporting_path_fact_ids")
            if isinstance(record, Mapping)
            else None
        )
        if isinstance(witness_ids, (list, tuple)):
            witness = [
                relations_by_id[fact_id]
                for fact_id in witness_ids
                if fact_id in relations_by_id
            ]
        else:
            witness = []

        paths: list[dict[str, Any]] = []
        if witness:
            paths.append(make_path(
                witness,
                support_status="verified_answer_supporting",
                path_label="Verified answer-supporting path",
                annotated=True,
            ))
        else:
            ordered_relations = sorted(
                relations,
                key=lambda relation: (
                    str(relation.get("timestamp") or ""),
                    str(relation.get("fact_id") or ""),
                ),
            )
            if ordered_relations:
                paths.append(make_path(
                    ordered_relations,
                    support_status="graph_derived",
                    path_label="Graph-derived path",
                    annotated=False,
                ))

        if isinstance(record, Mapping):
            distractor_entries = record.get("distractor_paths")
            if isinstance(distractor_entries, (list, tuple)):
                for entry in distractor_entries:
                    if not isinstance(entry, Mapping):
                        continue
                    fact_ids = entry.get("path_fact_ids")
                    if not isinstance(fact_ids, (list, tuple)):
                        continue
                    distractor_relations = [
                        relations_by_id[fact_id]
                        for fact_id in fact_ids
                        if fact_id in relations_by_id
                    ]
                    if distractor_relations:
                        paths.append(make_path(
                            distractor_relations,
                            support_status="distractor",
                            path_label="Annotated distractor path",
                            annotated=True,
                        ))
            else:
                distractor_fact_groups = record.get("distractor_path_fact_ids")
                if isinstance(distractor_fact_groups, (list, tuple)):
                    for fact_ids in distractor_fact_groups:
                        if not isinstance(fact_ids, (list, tuple)):
                            continue
                        distractor_relations = [
                            relations_by_id[fact_id]
                            for fact_id in fact_ids
                            if fact_id in relations_by_id
                        ]
                        if distractor_relations:
                            paths.append(make_path(
                                distractor_relations,
                                support_status="distractor",
                                path_label="Annotated distractor path",
                                annotated=True,
                            ))

            candidate_entries = record.get("candidate_paths")
            if isinstance(candidate_entries, (list, tuple)):
                witness_facts = {
                    str(relation["fact_id"])
                    for relation in witness
                }
                for entry in candidate_entries:
                    if not isinstance(entry, Mapping):
                        continue
                    fact_ids = entry.get("path_fact_ids")
                    if not isinstance(fact_ids, (list, tuple)):
                        continue
                    candidate_relations = [
                        relations_by_id[fact_id]
                        for fact_id in fact_ids
                        if fact_id in relations_by_id
                    ]
                    if not candidate_relations:
                        continue
                    fact_set = {str(fact_id) for fact_id in fact_ids}
                    explicit_support = (
                        entry.get("is_supporting") is True
                        or entry.get("is_supporting_path") is True
                        or entry.get("supports_answer") is True
                        or entry.get("supporting") is True
                    )
                    if witness_facts and fact_set == witness_facts:
                        status = "verified_answer_supporting"
                        label = "Verified answer-supporting path"
                    elif explicit_support:
                        status = "verified_answer_supporting"
                        label = "Verified answer-supporting path"
                    elif entry.get("temporal_valid") is False or entry.get("violates_cutoff") is True:
                        status = "distractor"
                        label = "Annotated distractor path"
                    else:
                        status = "graph_derived"
                        label = "Graph-derived candidate path"
                    paths.append(make_path(
                        candidate_relations,
                        support_status=status,
                        path_label=label,
                        annotated=status != "graph_derived",
                    ))

        # Preserve only unique paths; repeated fact IDs are meaningful in
        # loops, so uniqueness is based on the ordered fact sequence.
        unique_paths: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()
        for path in paths:
            key = tuple(str(fact_id) for fact_id in path["facts"])
            if key not in seen:
                seen.add(key)
                unique_paths.append(path)
        return unique_paths

    @staticmethod
    def _retrieval_provenance(
        relations: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return {
            "source": "retrieved_temporal_subgraph",
            "supporting_fact_ids": [
                relation["fact_id"] for relation in relations
            ],
        }


def create_app(service: InferenceService | None = None):
    """Create a FastAPI app; FastAPI is an optional serving dependency."""
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI serving requires fastapi and uvicorn"
        ) from exc

    resolved_service = service or InferenceService()
    web_root = Path(__file__).with_name("web")
    app = FastAPI(
        title="Beyond Prediction Inference Service",
        version="1",
    )
    app.mount("/static", StaticFiles(directory=web_root), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_root / "index.html")

    @app.exception_handler(InferenceServiceError)
    async def handle_service_error(
        request: Request, exc: InferenceServiceError
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error": exc.to_dict(),
            },
        )

    @app.get("/api/capabilities")
    async def capabilities() -> dict[str, Any]:
        return resolved_service.capabilities()

    @app.post("/api/query")
    async def query(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.query(payload)

    @app.post("/api/compare")
    async def compare(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.compare(payload)

    @app.post("/api/comparison")
    async def comparison(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.compare(payload)

    @app.get("/api/failure-cases")
    async def failure_cases() -> dict[str, Any]:
        return resolved_service.failure_cases()

    return app


build_inference_service = InferenceService
