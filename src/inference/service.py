"""Backend question-answering service with strict compatibility validation.

The service only accepts configured, trusted checkpoint identifiers.  API
clients cannot supply arbitrary checkpoint paths or upload model files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
import base64
import binascii
import hashlib
import json
import math
import platform
import statistics
import tracemalloc
from pathlib import Path
from time import perf_counter_ns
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
        universal_runtime: Any | None = None,
        document_lifecycle: Any | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self._universal_runtime = universal_runtime
        if document_lifecycle is not None:
            self.document_lifecycle = document_lifecycle
        else:
            from src.ingestion.document_lifecycle import DocumentLifecycleManager
            self.document_lifecycle = DocumentLifecycleManager(self.root)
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
                        "path": path.relative_to(self.root).as_posix(),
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
                "model_variant": checkpoint.get("model_variant"),
                "seed": checkpoint.get("seed"),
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

    def task135_lifecycle(self) -> dict[str, Any]:
        """Report the active local-session artifact lifecycle model."""
        return {
            "schema_version": 1,
            "report": "task135_document_graph_lifecycle",
            "task_id": 135,
            "status": "complete",
            "ownership": {
                "model": "active_local_session",
                "authenticated_multi_user": False,
                "note": "Artifacts are owned by a local active-session lifecycle; no authenticated tenant isolation is implied.",
            },
            "sessions": self.document_lifecycle.list_sessions(),
        }

    document_lifecycle_status = task135_lifecycle

    def task135_create_session(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        try:
            return self.document_lifecycle.create_session(
                session_id=payload.get("session_id"),
                name=payload.get("name"),
                metadata=payload.get("metadata"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "DOCUMENT_SESSION_INVALID",
                str(exc),
                status_code=400,
            ) from exc

    create_document_session = task135_create_session

    def task135_restore_session(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise InferenceServiceError(
                "DOCUMENT_SESSION_REQUIRED",
                "session_id is required",
                fields=["session_id"],
                status_code=400,
            )
        try:
            return self.document_lifecycle.restore_session(session_id)
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "DOCUMENT_SESSION_NOT_FOUND",
                str(exc),
                fields=["session_id"],
                status_code=404,
            ) from exc

    restore_document_session = task135_restore_session

    def task135_persist_document(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("DOCUMENT_UPLOAD_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        content = payload.get("content")
        if not isinstance(session_id, str) or not session_id.strip():
            raise InferenceServiceError("DOCUMENT_SESSION_REQUIRED", "session_id is required", fields=["session_id"])
        if not isinstance(content, (str, bytes)):
            raise InferenceServiceError("DOCUMENT_CONTENT_REQUIRED", "content must be text or bytes", fields=["content"])
        try:
            return self.document_lifecycle.persist_document(
                session_id,
                content,
                filename=payload.get("filename"),
                media_type=payload.get("media_type"),
                provenance=payload.get("provenance"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("DOCUMENT_UPLOAD_FAILED", str(exc), status_code=422) from exc

    upload_document = task135_persist_document

    def task135_persist_extraction(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("EXTRACTION_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        document_id = payload.get("document_id")
        extraction = payload.get("extraction")
        if not isinstance(session_id, str) or not isinstance(document_id, str):
            raise InferenceServiceError("EXTRACTION_SCOPE_REQUIRED", "session_id and document_id are required")
        if not isinstance(extraction, (Mapping, list)):
            raise InferenceServiceError("EXTRACTION_REQUIRED", "extraction must be an object or array")
        try:
            return self.document_lifecycle.persist_extraction(
                session_id,
                document_id,
                extraction,
                version=payload.get("version", 1),
                provenance=payload.get("provenance"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("EXTRACTION_PERSIST_FAILED", str(exc), status_code=422) from exc

    persist_extraction_artifact = task135_persist_extraction

    def task135_persist_graph(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("GRAPH_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        graph = payload.get("graph")
        if not isinstance(session_id, str) or not isinstance(graph, Mapping):
            raise InferenceServiceError("GRAPH_REQUIRED", "session_id and graph are required")
        try:
            return self.document_lifecycle.persist_graph(
                session_id,
                graph,
                document_ids=payload.get("document_ids", []),
                graph_id=payload.get("graph_id"),
                version=payload.get("version", 1),
                provenance=payload.get("provenance"),
                schema=payload.get("schema", "temporal_knowledge_graph"),
                compatibility=payload.get("compatibility"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("GRAPH_PERSIST_FAILED", str(exc), status_code=422) from exc

    persist_graph_artifact = task135_persist_graph

    def task136_graph_registry(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Report active graph registration for the local session lifecycle."""
        payload = payload if isinstance(payload, Mapping) else {}
        session_id = payload.get("session_id")
        sessions = self.document_lifecycle.list_sessions()
        if session_id is not None:
            if not isinstance(session_id, str) or not session_id.strip():
                raise InferenceServiceError(
                    "GRAPH_REGISTRY_SESSION_INVALID",
                    "session_id must be a non-empty string",
                    fields=["session_id"],
                    status_code=400,
                )
            try:
                session = self.document_lifecycle.restore_session(session_id)
            except (TypeError, ValueError) as exc:
                raise InferenceServiceError(
                    "GRAPH_REGISTRY_SESSION_NOT_FOUND",
                    str(exc),
                    fields=["session_id"],
                    status_code=404,
                ) from exc
            sessions = [session]
        return {
            "schema_version": 1,
            "report": "task136_active_graph_registry",
            "task_id": 136,
            "status": "complete",
            "sessions": sessions,
        }

    active_graph_registry = task136_graph_registry

    def task136_register_graph(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("GRAPH_REGISTRATION_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        graph = payload.get("graph")
        if not isinstance(session_id, str) or not isinstance(graph, Mapping):
            raise InferenceServiceError(
                "GRAPH_REGISTRATION_REQUIRED",
                "session_id and graph are required",
                fields=["session_id", "graph"],
            )
        try:
            descriptor = self.document_lifecycle.register_graph(
                session_id,
                graph,
                document_ids=payload.get("document_ids", []),
                graph_id=payload.get("graph_id"),
                version=payload.get("version", 1),
                provenance=payload.get("provenance"),
                schema=payload.get("schema", "temporal_knowledge_graph"),
                compatibility=payload.get("compatibility"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "GRAPH_REGISTRATION_REJECTED",
                str(exc),
                fields=["graph", "compatibility", "schema"],
                status_code=422,
            ) from exc
        return {
            "schema_version": 1,
            "report": "task136_graph_registration",
            "task_id": 136,
            "status": "registered",
            "registered": True,
            "registration": descriptor,
        }

    register_active_graph = task136_register_graph

    def task136_list_graphs(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("GRAPH_REGISTRY_LOOKUP_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise InferenceServiceError(
                "GRAPH_REGISTRY_SESSION_REQUIRED",
                "session_id is required",
                fields=["session_id"],
            )
        try:
            graphs = self.document_lifecycle.list_registered_graphs(session_id)
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("GRAPH_REGISTRY_NOT_FOUND", str(exc), status_code=404) from exc
        return {
            "schema_version": 1,
            "session_id": session_id,
            "task_id": 136,
            "status": "complete",
            "graphs": graphs,
        }

    list_active_graphs = task136_list_graphs

    def task136_lookup_graph(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("GRAPH_REGISTRY_LOOKUP_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        graph_id = payload.get("graph_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise InferenceServiceError(
                "GRAPH_REGISTRY_LOOKUP_REQUIRED",
                "session_id is required",
                fields=["session_id"],
            )
        if graph_id is not None and not isinstance(graph_id, str):
            raise InferenceServiceError(
                "GRAPH_REGISTRY_LOOKUP_INVALID",
                "graph_id must be a string when provided",
                fields=["graph_id"],
            )
        try:
            return self.document_lifecycle.resolve_active_graph(
                session_id,
                graph_id if isinstance(graph_id, str) else None,
                payload.get("version"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("GRAPH_NOT_REGISTERED", str(exc), status_code=404) from exc

    lookup_active_graph = task136_lookup_graph

    task136_status = task136_graph_registry
    task136_register_active_graph = task136_register_graph
    task136_list_registered_graphs = task136_list_graphs
    task136_get_graph = task136_lookup_graph

    def task137_benchmark_spec(
        self,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create the preregistered, mutually exclusive compatibility benchmark."""
        payload = payload if isinstance(payload, Mapping) else {}
        from src.evaluation.document_compatibility import (
            build_compatibility_benchmark_spec,
        )
        try:
            spec = build_compatibility_benchmark_spec(
                benchmark_id=payload.get(
                    "benchmark_id",
                    "document_reasoning_compatibility_v1",
                ),
                training_collections=payload.get("training_collections", []),
                development_collections=payload.get("development_collections", []),
                sealed_holdout_collections=payload.get(
                    "sealed_holdout_collections",
                    [],
                ),
                thresholds=payload.get("thresholds"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "TASK137_BENCHMARK_INVALID",
                str(exc),
                status_code=422,
            ) from exc
        return {
            "schema_version": 1,
            "report": "task137_compatibility_benchmark_spec",
            "task_id": 137,
            "status": "complete",
            "benchmark": spec,
        }

    compatibility_benchmark_spec = task137_benchmark_spec

    def task137_evaluate(
        self,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Evaluate development or an explicitly unlocked sealed holdout."""
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "TASK137_EVALUATION_INVALID",
                "Request body must be an object",
                status_code=400,
            )
        qa_records = payload.get("qa_records")
        predictions = payload.get("predictions")
        if not isinstance(qa_records, list) or not isinstance(predictions, list):
            raise InferenceServiceError(
                "TASK137_EVALUATION_REQUIRED",
                "qa_records and predictions are required arrays",
                fields=["qa_records", "predictions"],
                status_code=422,
            )
        from src.evaluation.document_compatibility import (
            evaluate_document_compatibility,
        )
        try:
            report = evaluate_document_compatibility(
                qa_records,
                predictions,
                benchmark_spec=payload.get("benchmark_spec"),
                partition=payload.get("partition", "development"),
                collection_ids=payload.get("collection_ids"),
                holdout_unlocked=bool(payload.get("holdout_unlocked", False)),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "TASK137_EVALUATION_FAILED",
                str(exc),
                status_code=422,
            ) from exc
        return {
            "schema_version": 1,
            "report": "task137_compatibility_evaluation",
            "task_id": 137,
            "status": "complete",
            "evaluation": report,
        }

    evaluate_document_compatibility = task137_evaluate

    def task137_architecture_decision(
        self,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Select exactly one model strategy and one runtime architecture."""
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "TASK137_DECISION_INVALID",
                "Request body must be an object",
                status_code=400,
            )
        from src.evaluation.document_compatibility import (
            attribute_failures,
            build_architecture_memorandum,
            select_model_strategy,
            select_runtime_architecture,
        )
        try:
            failure_records = payload.get("failure_attribution", [])
            failures = attribute_failures(failure_records)
            development_passed = bool(payload.get("development_passed", False))
            holdout_passed = payload.get("holdout_passed")
            if not isinstance(holdout_passed, bool):
                raise InferenceServiceError(
                    "TASK137_HOLDOUT_REQUIRED",
                    "A sealed-holdout pass/fail result is required for architecture selection",
                    fields=["holdout_passed"],
                    status_code=422,
                )
            model_strategy = payload.get(
                "model_strategy",
                select_model_strategy(
                    failures,
                    development_passed,
                    holdout_passed=holdout_passed,
                ),
            )
            graph_passes = bool(payload.get("graph_passes", development_passed))
            development_report = payload.get("development_report", {})
            runtime_architecture = payload.get(
                "runtime_architecture",
                select_runtime_architecture(
                    development_report,
                    graph_passes=graph_passes,
                    holdout_passed=holdout_passed,
                ),
            )
            memorandum = build_architecture_memorandum(
                model_strategy=model_strategy,
                runtime_architecture=runtime_architecture,
                benchmark_spec=payload.get("benchmark_spec", {}),
                development_report=development_report,
                sealed_holdout_report=payload.get("sealed_holdout_report"),
                failure_attribution=failures,
                limitations=payload.get("limitations", []),
                alternatives=payload.get("alternatives_considered", []),
                approval=payload.get("approval"),
            )
            approval = payload.get("approval")
            status = (
                "complete"
                if development_passed
                and holdout_passed
                and approval == "approved"
                else "blocked"
            )
        except InferenceServiceError:
            raise
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "TASK137_DECISION_INVALID",
                str(exc),
                status_code=422,
            ) from exc
        return {
            "schema_version": 1,
            "report": "task137_architecture_decision",
            "task_id": 137,
            "status": status,
            "blocking_condition": {
                "passed": status == "complete",
                "development_passed": development_passed,
                "sealed_holdout_passed": holdout_passed,
                "approval": approval,
            },
            "failure_attribution": failures,
            "selected_model_strategy": model_strategy,
            "selected_runtime_architecture": runtime_architecture,
            "architecture_memorandum": memorandum,
        }

    task137_decision = task137_architecture_decision
    select_document_compatibility_architecture = task137_architecture_decision

    def task137_report(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Build and persist the complete Task 137 compatibility artifacts."""
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "TASK137_REPORT_INVALID",
                "Request body must be an object",
                status_code=400,
            )
        from src.evaluation.document_compatibility import (
            build_task137_report,
            run_document_compatibility_benchmark,
        )
        try:
            benchmark_spec = payload.get("benchmark_spec")
            development_report = payload.get("development_report")
            sealed_holdout_report = payload.get("sealed_holdout_report")
            failure_attribution = payload.get(
                "failure_attribution",
                {"total": 0, "counts": {}, "rates": {}, "attributions": []},
            )
            if not isinstance(benchmark_spec, Mapping):
                raise ValueError("benchmark_spec must be a mapping")
            if not isinstance(development_report, Mapping):
                raise ValueError("development_report must be a mapping")
            if sealed_holdout_report is not None and not isinstance(
                sealed_holdout_report,
                Mapping,
            ):
                raise ValueError("sealed_holdout_report must be a mapping")
            if not isinstance(failure_attribution, Mapping):
                raise ValueError("failure_attribution must be a mapping")
            report = build_task137_report(
                benchmark_spec=benchmark_spec,
                development_report=development_report,
                sealed_holdout_report=sealed_holdout_report,
                failure_attribution=failure_attribution,
                model_strategy=payload.get("model_strategy"),
                runtime_architecture=payload.get("runtime_architecture"),
                approval=payload.get("approval"),
                limitations=payload.get("limitations", []),
                alternatives=payload.get("alternatives_considered", []),
            )
            output_dir = payload.get("output_dir")
            destination = (
                Path(output_dir)
                if isinstance(output_dir, str) and output_dir.strip()
                else self.root / "outputs" / "task137"
            )
            if not destination.is_absolute():
                destination = self.root / destination
            paths = run_document_compatibility_benchmark(
                output_dir=destination,
                report=report,
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "TASK137_REPORT_INVALID",
                str(exc),
                status_code=422,
            ) from exc
        return {
            "schema_version": 1,
            "report": "task137_compatibility_report",
            "task_id": 137,
            "status": report["status"],
            "blocking_condition": report["blocking_condition"],
            "compatibility_report": report,
            "paths": paths,
        }

    task137_finalize = task137_report
    generate_task137_report = task137_report

    def task137_run(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run development and explicitly unlocked holdout compatibility evaluation."""
        if not isinstance(payload, Mapping):
            raise InferenceServiceError(
                "TASK137_RUN_INVALID",
                "Request body must be an object",
                status_code=400,
            )
        benchmark_spec = payload.get("benchmark_spec")
        if not isinstance(benchmark_spec, Mapping):
            raise InferenceServiceError(
                "TASK137_RUN_INVALID",
                "benchmark_spec must be a mapping",
                fields=["benchmark_spec"],
                status_code=422,
            )
        from src.evaluation.document_compatibility import (
            run_task137_compatibility_benchmark,
        )
        try:
            result = run_task137_compatibility_benchmark(
                output_dir=payload.get("output_dir", self.root / "outputs" / "task137"),
                benchmark_spec=benchmark_spec,
                development_qa_records=payload.get("development_qa_records", []),
                development_predictions=payload.get("development_predictions", []),
                sealed_holdout_qa_records=payload.get("sealed_holdout_qa_records", []),
                sealed_holdout_predictions=payload.get("sealed_holdout_predictions", []),
                holdout_unlocked=bool(payload.get("holdout_unlocked", False)),
                model_strategy=payload.get("model_strategy"),
                runtime_architecture=payload.get("runtime_architecture"),
                failure_attribution=payload.get("failure_attribution", []),
                approval=payload.get("approval"),
                limitations=payload.get("limitations", []),
                alternatives=payload.get("alternatives_considered", []),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "TASK137_RUN_FAILED",
                str(exc),
                status_code=422,
            ) from exc
        report = result["report"]
        return {
            "schema_version": 1,
            "report": "task137_compatibility_run",
            "task_id": 137,
            "status": report["status"],
            "blocking_condition": report["blocking_condition"],
            "compatibility_report": report,
            "paths": result["paths"],
        }

    task137_run_benchmark = task137_run

    def task137_status(self) -> dict[str, Any]:
        """Report the Task 137 compatibility-governance implementation."""
        report_path = self.root / "outputs" / "task137" / "document_compatibility.json"
        persisted_status = None
        persisted_blocking = None
        if report_path.exists():
            try:
                persisted = json.loads(report_path.read_text(encoding="utf-8"))
                persisted_status = persisted.get("status")
                persisted_blocking = persisted.get("blocking_condition")
            except (json.JSONDecodeError, OSError):
                persisted_status = "invalid_artifact"
        return {
            "schema_version": 1,
            "report": "task137_reasoning_compatibility",
            "task_id": 137,
            "status": persisted_status or "blocked",
            "blocking_condition": persisted_blocking or {
                "passed": False,
                "reasons": ["compatibility benchmark and sealed holdout have not been completed"],
            },
            "model_strategies": [
                "retain_existing_checkpoint",
                "fine_tune",
                "retrain",
            ],
            "runtime_architectures": [
                "existing_selr_graph_pipeline",
                "hybrid_graph_document_retrieval",
                "alternate_qa_architecture",
            ],
            "holdout_rule": "sealed until implementation and thresholds are locked",
        }

    document_reasoning_compatibility_status = task137_status

    def task135_get_graph(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InferenceServiceError("GRAPH_LOOKUP_INVALID", "Request body must be an object")
        session_id = payload.get("session_id")
        graph_id = payload.get("graph_id")
        if not isinstance(session_id, str) or not isinstance(graph_id, str):
            raise InferenceServiceError("GRAPH_LOOKUP_REQUIRED", "session_id and graph_id are required")
        try:
            return self.document_lifecycle.get_graph(
                session_id,
                graph_id,
                payload.get("version"),
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError("GRAPH_NOT_FOUND", str(exc), status_code=404) from exc

    def task135_cleanup(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        session_ids = payload.get("session_ids")
        if session_ids is not None and not isinstance(session_ids, list):
            raise InferenceServiceError(
                "DOCUMENT_CLEANUP_INVALID",
                "session_ids must be an array",
                fields=["session_ids"],
                status_code=400,
            )
        result = self.document_lifecycle.cleanup(
            session_ids=session_ids if session_ids is not None else None
        )
        return {
            "schema_version": 1,
            "report": "task135_document_lifecycle_cleanup",
            "task_id": 135,
            "status": "complete",
            **result,
        }

    def universal_framework_workflows(self) -> dict[str, Any]:
        """List reproducible Task 134 workflow sessions when they are saved."""
        candidates = (
            self.root / "outputs" / "experiments" / "task134_universal_framework",
            self.root / "examples" / "reproduction",
        )
        sessions: list[dict[str, Any]] = []
        for directory in candidates:
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.json")):
                if "task134" not in path.name.lower() and "workflow" not in path.name.lower():
                    continue
                try:
                    from src.evaluation.universal_framework import load_workflow_session
                    report = load_workflow_session(path)
                    sessions.append({
                        "session_id": report["session"]["session_id"],
                        "name": report["session"]["name"],
                        "path": str(path.relative_to(self.root)),
                        "status": report["status"],
                    })
                except (ValueError, KeyError, OSError, json.JSONDecodeError):
                    continue
        return {
            "schema_version": 1,
            "report": "task134_universal_framework_workflows",
            "task_id": 134,
            "status": "complete" if sessions else "unavailable",
            "sessions": sessions,
        }

    universal_framework = universal_framework_workflows
    task134_workflows = universal_framework_workflows

    def task134_scenarios(self) -> dict[str, Any]:
        """List checked-in and saved Task 134 reproducible scenarios."""
        scenario_paths = (
            self.root / "examples" / "reproduction" / "task134_scenario.json",
            self.root / "examples" / "reproduction" / "task134_scenarios.json",
        )
        scenarios: list[dict[str, Any]] = []
        for path in scenario_paths:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, Mapping):
                candidates = data.get("scenarios") if isinstance(data.get("scenarios"), list) else [data]
            elif isinstance(data, list):
                candidates = data
            else:
                continue
            for scenario in candidates:
                if isinstance(scenario, Mapping):
                    scenarios.append(dict(scenario))
        return {
            "schema_version": 1,
            "report": "task134_universal_framework_scenarios",
            "task_id": 134,
            "status": "complete" if scenarios else "unavailable",
            "scenarios": scenarios,
        }

    universal_framework_scenarios = task134_scenarios

    def build_universal_framework_report(
        self,
        pipeline_report: Mapping[str, Any],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Convert a raw-source Task 109 report into a Task 134 session."""
        from src.evaluation.universal_framework import build_task134_workflow_report
        try:
            return build_task134_workflow_report(
                pipeline_report,
                name=name,
                description=description,
            )
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "UNIVERSAL_WORKFLOW_INVALID",
                str(exc),
                status_code=400,
            ) from exc

    def universal_framework_report(
        self,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        pipeline_report = payload.get("pipeline_report")
        if not isinstance(pipeline_report, Mapping) and payload.get("pipeline") == "task109_raw_source_to_selr":
            pipeline_report = payload
        if not isinstance(pipeline_report, Mapping):
            raise InferenceServiceError(
                "UNIVERSAL_WORKFLOW_INPUT_REQUIRED",
                "A Task 109 pipeline report is required",
                fields=["pipeline_report"],
                status_code=400,
            )
        name = payload.get("name") if isinstance(payload.get("name"), str) else None
        description = payload.get("description") if isinstance(payload.get("description"), str) else None
        return self.build_universal_framework_report(
            pipeline_report,
            name=name,
            description=description,
        )

    task134_report = universal_framework_report

    def execute_universal_framework_workflow(
        self,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an unseen-source Task 134 workflow and persist the session."""
        payload = payload if isinstance(payload, Mapping) else {}
        if self._universal_runtime is None:
            raise InferenceServiceError(
                "UNIVERSAL_WORKFLOW_RUNTIME_UNAVAILABLE",
                "A deployed SELR runtime is unavailable for Task 134 execution.",
                status_code=503,
            )

        ingestion_value = payload.get("ingestion_config")
        questions_value = payload.get("questions")
        scenario_name = payload.get("scenario")

        if not isinstance(ingestion_value, str) or not ingestion_value.strip():
            scenario = next(
                (
                    item
                    for item in self.task134_scenarios()["scenarios"]
                    if scenario_name is None
                    or item.get("name") == scenario_name
                    or item.get("scenario_id") == scenario_name
                ),
                None,
            )
            if scenario is None:
                raise InferenceServiceError(
                    "UNIVERSAL_WORKFLOW_SCENARIO_INVALID",
                    "A valid scenario or ingestion_config is required.",
                    fields=["scenario", "ingestion_config"],
                    status_code=400,
                )
            ingestion_value = scenario.get("ingestion_config")
            if questions_value is None:
                questions_value = scenario.get("questions")

        def resolve_repo_path(value: Any, field: str) -> Path:
            if not isinstance(value, str) or not value.strip():
                raise InferenceServiceError(
                    "UNIVERSAL_WORKFLOW_INPUT_INVALID",
                    f"{field} must be a repository-relative path.",
                    fields=[field],
                    status_code=400,
                )
            candidate = Path(value)
            resolved = candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()
            if resolved != self.root and self.root not in resolved.parents:
                raise InferenceServiceError(
                    "UNIVERSAL_WORKFLOW_PATH_OUTSIDE_REPOSITORY",
                    f"{field} must remain inside the repository.",
                    fields=[field],
                    status_code=400,
                )
            if not resolved.is_file():
                raise InferenceServiceError(
                    "UNIVERSAL_WORKFLOW_INPUT_NOT_FOUND",
                    f"{field} was not found: {value}",
                    fields=[field],
                    status_code=404,
                )
            return resolved

        ingestion_config = resolve_repo_path(ingestion_value, "ingestion_config")
        if isinstance(questions_value, list):
            questions: Any = questions_value
        else:
            questions = resolve_repo_path(questions_value, "questions")

        explain = payload.get("explain")
        if not isinstance(explain, bool):
            explain = True
        name = payload.get("name") if isinstance(payload.get("name"), str) else None
        description = payload.get("description") if isinstance(payload.get("description"), str) else None

        from src.evaluation.universal_framework import execute_task134_workflow
        try:
            report = execute_task134_workflow(
                ingestion_config,
                questions,
                self._universal_runtime,
                explain=explain,
                name=name,
                description=description,
            )
        except (OSError, TypeError, ValueError, ImportError, json.JSONDecodeError) as exc:
            raise InferenceServiceError(
                "UNIVERSAL_WORKFLOW_EXECUTION_FAILED",
                str(exc),
                status_code=422,
            ) from exc

        destination = (
            self.root
            / "outputs"
            / "experiments"
            / "task134_universal_framework"
            / f"{report['session']['session_id']}.json"
        )
        from src.evaluation.universal_framework import save_workflow_session
        save_workflow_session(report, destination)
        report["session"]["path"] = destination.relative_to(self.root).as_posix()
        return report

    universal_workflow_execute = execute_universal_framework_workflow
    task134_execute = execute_universal_framework_workflow

    def save_universal_framework_session(
        self,
        payload: Mapping[str, Any],
        *,
        session_name: str | None = None,
    ) -> dict[str, Any]:
        report = self.universal_framework_report(payload)
        destination = (
            self.root
            / "outputs"
            / "experiments"
            / "task134_universal_framework"
            / f"{report['session']['session_id']}.json"
        )
        from src.evaluation.universal_framework import save_workflow_session
        save_workflow_session(report, destination)
        report["session"]["path"] = destination.relative_to(self.root).as_posix()
        return report

    def ingestion_capabilities(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "task_id": 125,
            "status": "complete",
            "supported_source_types": [
                "txt", "pdf", "docx", "csv", "json", "document", "extracted_text"
            ],
            "supported_adapters": [
                {"source_type": kind, "pdf_aware": kind == "pdf"}
                for kind in ("txt", "pdf", "docx", "csv", "json", "document", "extracted_text")
            ],
        }

    def ingest_raw_sources(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Persist a browser/API source bundle and run the Phase 11 ingestion pipeline."""
        from src.ingestion.source_adapters import resolve_source_type

        payload = payload if isinstance(payload, Mapping) else {}
        sources = payload.get("sources")
        if not isinstance(sources, list) or not sources:
            raise InferenceServiceError(
                "INGESTION_SOURCES_REQUIRED",
                "Provide at least one source document.",
                fields=["sources"],
                status_code=400,
            )

        output_dir = self.root / "outputs" / "experiments" / "task125_ingestion"
        output_dir.mkdir(parents=True, exist_ok=True)
        bundle_id = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()[:20]
        upload_dir = output_dir / bundle_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        config_sources: list[dict[str, Any]] = []

        suffixes = {
            "txt": ".txt", "pdf": ".pdf", "docx": ".docx", "document": ".docx",
            "csv": ".csv", "json": ".json", "extracted_text": ".txt", "news": ".json",
        }
        for index, source in enumerate(sources):
            if not isinstance(source, Mapping):
                raise InferenceServiceError("INGESTION_SOURCE_INVALID", f"sources[{index}] must be an object.")
            name = source.get("name") or source.get("source_name") or f"source_{index + 1}"
            if not isinstance(name, str) or not name.strip():
                raise InferenceServiceError("INGESTION_SOURCE_INVALID", f"sources[{index}] has an invalid name.")
            requested_kind = source.get("source_type") or source.get("type")
            if requested_kind:
                kind = str(requested_kind).lower()
            elif Path(name).suffix:
                try:
                    kind = resolve_source_type(Path(name))
                except ValueError as exc:
                    raise InferenceServiceError(
                        "INGESTION_SOURCE_TYPE_UNSUPPORTED",
                        str(exc),
                        fields=["source_type"],
                        status_code=400,
                    ) from exc
            else:
                kind = "txt"
            if kind == "docx":
                kind = "document"
            if kind not in suffixes:
                raise InferenceServiceError(
                    "INGESTION_SOURCE_TYPE_UNSUPPORTED",
                    f"Unsupported source type: {kind}",
                    fields=["source_type"],
                    status_code=400,
                )
            safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name).strip("._") or f"source_{index + 1}"
            path = upload_dir / f"{index + 1}_{safe_name}"
            expected_suffix = suffixes[kind]
            current_suffix = path.suffix.lower()
            compatible = (
                (kind in ("json", "news") and current_suffix in (".json", ".jsonl"))
                or (kind == "csv" and current_suffix == ".csv")
                or (kind == "txt" and current_suffix in (".txt", ".text", ".md"))
                or (kind == "extracted_text" and current_suffix in (".txt", ".text", ".md"))
                or (kind == "pdf" and current_suffix == ".pdf")
                or (kind == "document" and current_suffix in (".docx", ".md", ".pdf"))
                or (kind == "docx" and current_suffix == ".docx")
            )
            if not compatible:
                path = path.with_suffix(expected_suffix)

            content = source.get("content")
            encoded = source.get("base64")
            try:
                if isinstance(encoded, str):
                    path.write_bytes(base64.b64decode(encoded, validate=True))
                elif isinstance(content, str):
                    path.write_text(content, encoding="utf-8")
                else:
                    raise InferenceServiceError(
                        "INGESTION_SOURCE_CONTENT_REQUIRED",
                        f"sources[{index}] requires text content or base64 data.",
                        fields=["content", "base64"],
                    )
            except (binascii.Error, UnicodeEncodeError) as exc:
                raise InferenceServiceError("INGESTION_SOURCE_CONTENT_INVALID", str(exc)) from exc

            item: dict[str, Any] = {
                "path": str(path.resolve()).replace("\\", "/"),
                "source_type": kind,
                "source_name": name,
            }
            for field in ("anchor_date", "original_source_id"):
                if source.get(field) is not None:
                    item[field] = source[field]
            config_sources.append(item)

        config = {
            "schema_version": 1,
            "sources": config_sources,
            "entity_catalog": payload.get("entity_catalog", {}) if isinstance(payload.get("entity_catalog"), Mapping) else {},
            "default_anchor_date": payload.get("default_anchor_date"),
            "allow_generated_entities": payload.get("allow_generated_entities", True),
            "on_failure": payload.get("on_failure", "continue"),
            "stop_after": payload.get("stop_after", "graph"),
        }
        config_path = upload_dir / "ingestion_config.json"
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        from src.ingestion.ingestion_pipeline import run_ingestion_config
        requested_session_id = payload.get("session_id")
        if requested_session_id is not None and (
            not isinstance(requested_session_id, str) or not requested_session_id.strip()
        ):
            raise InferenceServiceError(
                "INGESTION_SESSION_INVALID",
                "session_id must be a non-empty string.",
                fields=["session_id"],
                status_code=400,
            )
        session_id = requested_session_id.strip() if isinstance(requested_session_id, str) else None
        if session_id is None:
            session_id = self.document_lifecycle.create_session(
                name=f"Ingestion session {bundle_id}",
            )["session_id"]
        else:
            try:
                self.document_lifecycle.restore_session(session_id)
            except (TypeError, ValueError):
                self.document_lifecycle.create_session(session_id=session_id)
        try:
            report = run_ingestion_config(
                config_path,
                document_lifecycle=self.document_lifecycle,
                session_id=session_id,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise InferenceServiceError("INGESTION_EXECUTION_FAILED", str(exc), status_code=422) from exc
        report["task_id"] = 125
        report["report"] = "task125_ingestion_workspace"
        report["bundle_id"] = bundle_id
        report["config_path"] = str(config_path.relative_to(self.root)).replace("\\", "/")
        canonical = json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")
        report["sha256"] = hashlib.sha256(canonical).hexdigest()
        return report

    def pipeline_explorer_report(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        report = payload.get("pipeline_report")
        if not isinstance(report, Mapping):
            report = payload if payload.get("pipeline") == "task109_raw_source_to_selr" else None
        if not isinstance(report, Mapping):
            raise InferenceServiceError(
                "PIPELINE_REPORT_REQUIRED",
                "A raw-source Task 109 pipeline report is required.",
                fields=["pipeline_report"],
                status_code=400,
            )
        ingestion = report.get("ingestion") if isinstance(report.get("ingestion"), Mapping) else {}
        execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
        stages = [
            "raw_source", "extraction", "temporal_normalization", "graph_construction",
            "retrieval", "encoder", "selr", "answer", "explanation",
        ]
        return {
            "schema_version": 1,
            "task_id": 129,
            "report": "task129_pipeline_explorer",
            "status": "complete" if ingestion and execution else "partial",
            "stages": stages,
            "source_documents": ingestion.get("sources", []) if isinstance(ingestion.get("sources"), list) else [],
            "ingestion": ingestion,
            "execution": execution,
            "graph_visualization": ingestion.get("graph_visualization", {}),
            "queries": report.get("queries", []) if isinstance(report.get("queries"), list) else [],
            "provenance": report.get("provenance", {}),
            "provenance_drilldown": report.get("provenance_drilldown", {}),
            "explanation_audit": self.explanation_audit_report(report),
        }

    def provenance_drilldown_report(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        report = payload.get("pipeline_report")
        if not isinstance(report, Mapping):
            report = payload.get("source_pipeline")
        if not isinstance(report, Mapping):
            raise InferenceServiceError("PROVENANCE_REPORT_REQUIRED", "A pipeline report is required.", status_code=400)
        drilldown = report.get("provenance_drilldown")
        if not isinstance(drilldown, Mapping):
            from src.pipeline_provenance import build_provenance_drilldown
            try:
                drilldown = build_provenance_drilldown(report)
            except (KeyError, TypeError, ValueError) as exc:
                raise InferenceServiceError("PROVENANCE_NOT_AVAILABLE", str(exc), status_code=404) from exc
        qa_id = payload.get("qa_id")
        return {
            "schema_version": 1,
            "task_id": 127,
            "report": "task127_provenance_drilldown",
            "status": "complete",
            "qa_id": qa_id,
            "drilldown": drilldown,
        }

    def explanation_audit_report(self, report: Mapping[str, Any] | None = None) -> dict[str, Any]:
        report = report if isinstance(report, Mapping) else {}
        rows = report.get("queries") if isinstance(report.get("queries"), list) else []
        explanations: list[Mapping[str, Any]] = []
        for row in rows:
            if isinstance(row, Mapping) and isinstance(row.get("explanation"), Mapping):
                explanations.append(row["explanation"])
        statuses = {str(item.get("status", "unavailable")) for item in explanations}
        metrics = [
            item.get("evaluation")
            for item in explanations
            if isinstance(item.get("evaluation"), Mapping)
        ]
        aggregate = {}
        for field in ("factual_edge_support", "temporal_consistency", "supporting_path_validity"):
            values = [
                metric[field] for metric in metrics
                if isinstance(metric, Mapping) and isinstance(metric.get(field), (int, float))
            ]
            aggregate[field] = sum(values) / len(values) if values else None
        return {
            "schema_version": 1,
            "task_id": 130,
            "report": "task130_explanation_audit",
            "status": "evaluated" if metrics else ("unavailable" if not explanations else "unverified"),
            "explanation_states": sorted(statuses),
            "claim_evidence": [
                {
                    "qa_id": row.get("qa_id"),
                    "explanation": row.get("explanation"),
                    "retrieval": row.get("retrieval"),
                }
                for row in rows if isinstance(row, Mapping)
            ],
            "metrics": aggregate,
        }

    def extraction_quality_report(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        ingestion = payload.get("ingestion")
        if not isinstance(ingestion, Mapping):
            report = payload.get("pipeline_report")
            ingestion = report.get("ingestion") if isinstance(report, Mapping) else None
        if not isinstance(ingestion, Mapping):
            raise InferenceServiceError(
                "EXTRACTION_REPORT_REQUIRED",
                "An ingestion report is required.",
                fields=["ingestion"],
                status_code=400,
            )
        records = ingestion.get("extraction_records")
        records = records if isinstance(records, list) else []
        failures = ingestion.get("failures")
        failures = failures if isinstance(failures, list) else []
        stages = ingestion.get("stages")
        stages = stages if isinstance(stages, Mapping) else {}
        confidences = [
            record.get("confidence")
            for record in records
            if isinstance(record, Mapping) and isinstance(record.get("confidence"), (int, float))
        ]
        return {
            "schema_version": 1,
            "task_id": 128,
            "report": "task128_extraction_quality",
            "status": "complete",
            "accepted_record_count": len(records),
            "failure_count": len(failures),
            "failure_categories": dict(sorted({
                key: sum(
                    1 for failure in failures
                    if isinstance(failure, Mapping)
                    and f"{failure.get('stage')}:{failure.get('reason')}" == key
                )
                for key in {
                    f"{failure.get('stage')}:{failure.get('reason')}"
                    for failure in failures if isinstance(failure, Mapping)
                }
            }.items())),
            "confidence": {
                "count": len(confidences),
                "minimum": min(confidences) if confidences else None,
                "maximum": max(confidences) if confidences else None,
                "mean": sum(confidences) / len(confidences) if confidences else None,
            },
            "graph_statistics": {
                "node_count": ingestion.get("node_count"),
                "edge_count": ingestion.get("edge_count"),
                "fact_count": ingestion.get("fact_count"),
                "temporal_coverage": ingestion.get("temporal_coverage"),
                "duplicate_resolution": ingestion.get("duplicate_resolution"),
            },
            "stages": dict(stages),
            "quality_separated_from_qa": True,
        }

    def source_agnostic_report(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        reports = payload.get("reports")
        if not isinstance(reports, list):
            report = payload.get("pipeline_report")
            ingestion = report.get("ingestion") if isinstance(report, Mapping) else payload.get("ingestion")
            ingestion = ingestion if isinstance(ingestion, Mapping) else {}
            sources = ingestion.get("sources") if isinstance(ingestion.get("sources"), list) else []
            reports = [
                {
                    "source_name": source.get("source_name"),
                    "source_type": source.get("source_type"),
                    "requested_source_type": source.get("requested_source_type"),
                    "validation": source.get("validation"),
                    "status": source.get("validation", {}).get("status") if isinstance(source.get("validation"), Mapping) else "unknown",
                }
                for source in sources if isinstance(source, Mapping)
            ]
        return {
            "schema_version": 1,
            "task_id": 131,
            "report": "task131_source_agnostic_processing",
            "status": "complete" if reports else "unavailable",
            "source_reports": reports,
            "supported_source_types": self.ingestion_capabilities()["supported_source_types"],
            "heterogeneous": len({
                report.get("source_type") for report in reports if isinstance(report, Mapping)
            }) > 1,
        }

    def gold_extracted_comparison_report(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, Mapping) else {}
        comparison = payload.get("task132_comparison")
        report = payload.get("comparison_report")
        if not isinstance(comparison, Mapping) and isinstance(report, Mapping):
            comparison = report.get("task132_comparison")
        if not isinstance(comparison, Mapping):
            candidates = (
                self.root / "outputs" / "experiments" / "extracted_graph_qa" / "report.json",
                self.root / "outputs" / "experiments" / "task132_gold_extracted" / "report.json",
            )
            source_report = None
            for path in candidates:
                if path.is_file():
                    try:
                        source_report = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if isinstance(source_report, Mapping):
                        comparison = source_report.get("task132_comparison")
                        break
        if not isinstance(comparison, Mapping):
            return {
                "schema_version": 1,
                "task_id": 132,
                "report": "task132_gold_extracted_comparison",
                "status": "unavailable",
                "comparison": None,
            }
        return {
            "schema_version": 1,
            "task_id": 132,
            "report": "task132_gold_extracted_comparison",
            "status": "complete",
            "comparison": comparison,
        }

    def system_benchmark_report(self) -> dict[str, Any]:
        """Load the checked-in Task 112 pipeline benchmark for Task 133."""
        candidates = (
            self.root / "outputs" / "experiments" / "task112_pipeline_benchmark" / "report.json",
            self.root / "outputs" / "experiments" / "pipeline_benchmark" / "report.json",
        )
        for report_path in candidates:
            if not report_path.is_file():
                continue
            checksum_path = report_path.with_name(report_path.name + ".sha256")
            if checksum_path.is_file():
                expected = checksum_path.read_text(encoding="utf-8").strip()
                actual = hashlib.sha256(report_path.read_bytes()).hexdigest()
                if expected != actual:
                    raise InferenceServiceError(
                        "SYSTEM_BENCHMARK_INVALID",
                        "The system-benchmark artifact checksum is invalid",
                        status_code=500,
                    )
            with report_path.open("r", encoding="utf-8") as handle:
                pipeline_report = json.load(handle)
            from src.evaluation.system_benchmark import build_system_benchmark_report
            if not isinstance(pipeline_report, Mapping):
                raise InferenceServiceError(
                    "SYSTEM_BENCHMARK_INVALID",
                    "The system-benchmark artifact is not a JSON object",
                    status_code=500,
                )
            try:
                return build_system_benchmark_report(pipeline_report)
            except ValueError as exc:
                raise InferenceServiceError(
                    "SYSTEM_BENCHMARK_INVALID", str(exc), status_code=500,
                ) from exc
        return {
            "status": "unavailable",
            "schema_version": 1,
            "report": "task133_system_benchmark_dashboard",
            "task_id": 133,
            "task133_benchmark": {
                "schema_version": 1, "task_id": 133, "status": "unavailable",
                "source": {"kind": "stored_artifact", "is_live": False, "label": "Stored benchmark artifact"},
                "latency": {}, "memory": {"stages": {}, "process_peak_rss_bytes": None},
                "throughput": {}, "cache": {}, "cache_statistics": {},
                "host": {}, "workload": {}, "measurement_scope": {},
                "model_provenance": {}, "input_sha256": {},
            },
        }

    system_benchmark = system_benchmark_report
    get_system_benchmark = system_benchmark_report

    def live_system_benchmark(
        self,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a real, bounded retrieval benchmark against a loaded graph."""
        payload = payload if isinstance(payload, Mapping) else {}
        dataset_id = str(payload.get("dataset_id") or DEFAULT_DATASET_ID)
        if dataset_id not in self._datasets:
            raise InferenceServiceError(
                "LIVE_BENCHMARK_DATASET_UNAVAILABLE",
                "No live benchmark dataset is loaded",
                fields=["dataset_id"],
                status_code=409,
            )

        dataset = self._datasets[dataset_id]
        graph_version = str(
            payload.get("graph_version")
            or next(iter(sorted(dataset["graph_versions"])))
        )
        graph = dataset["graph_versions"].get(graph_version)
        if graph is None:
            raise InferenceServiceError(
                "LIVE_BENCHMARK_GRAPH_UNAVAILABLE",
                "No live benchmark graph is loaded for the requested version",
                fields=["graph_version"],
                status_code=409,
            )

        qa_records = list(dataset["qa_by_id"].values())
        qa_limit = payload.get("max_queries", 100)
        if isinstance(qa_limit, bool) or not isinstance(qa_limit, int):
            raise InferenceServiceError(
                "LIVE_BENCHMARK_INVALID",
                "max_queries must be a positive integer",
                fields=["max_queries"],
                status_code=400,
            )
        if qa_limit < 1 or qa_limit > 100:
            raise InferenceServiceError(
                "LIVE_BENCHMARK_INVALID",
                "max_queries must be between 1 and 100",
                fields=["max_queries"],
                status_code=400,
            )
        qa_records = qa_records[:qa_limit]
        if not qa_records:
            raise InferenceServiceError(
                "LIVE_BENCHMARK_QUERIES_UNAVAILABLE",
                "The selected dataset has no QA records to measure",
                status_code=409,
            )

        retrieval_samples: list[float] = []
        overall_samples: list[float] = []
        cache_keys: set[str] = set()
        cache_hits = 0
        tracemalloc.start()
        try:
            from src.retrieval.retrieval_utils import retrieval_cache_key

            before_heap, _ = tracemalloc.get_traced_memory()
            for qa_record in qa_records:
                overall_start = perf_counter_ns()
                qa_split = qa_record.get("split")
                split = qa_split if qa_split in {"train", "validation", "test"} else "test"
                cache_key = retrieval_cache_key(
                    dataset_id,
                    graph_version,
                    split,
                    qa_record,
                    settings=DEFAULT_RETRIEVAL_SETTINGS,
                )
                if cache_key in cache_keys:
                    cache_hits += 1
                else:
                    cache_keys.add(cache_key)

                retrieval_start = perf_counter_ns()
                retrieve_subgraph(
                    graph,
                    qa_record,
                    graph_id=graph_version,
                    settings=DEFAULT_RETRIEVAL_SETTINGS,
                )
                retrieval_samples.append(
                    (perf_counter_ns() - retrieval_start) / 1_000_000
                )
                overall_samples.append(
                    (perf_counter_ns() - overall_start) / 1_000_000
                )
            _, peak_heap = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        def latency(values: list[float]) -> dict[str, Any]:
            observed = sorted(values)
            if not observed:
                return {"median_ms": None, "p95_ms": None, "samples_ms": []}
            return {
                "median_ms": statistics.median(observed),
                "p95_ms": observed[math.ceil(0.95 * len(observed)) - 1],
                "samples_ms": values,
            }

        stages: dict[str, dict[str, Any]] = {
            name: {"median_ms": None, "p95_ms": None, "samples_ms": []}
            for name in (
                "extraction",
                "graph_construction",
                "retrieval",
                "reasoning",
                "explanation",
            )
        }
        stages["retrieval"] = latency(retrieval_samples)
        median_overall = statistics.median(overall_samples)
        cache_statistics = {
            "available": True,
            "kind": "retrieval_key_observation",
            "enabled": False,
            "hits": cache_hits,
            "misses": len(cache_keys),
            "size": 0,
            "evictions": 0,
            "note": "Retrieval executed without a runtime cache; cache keys measure repeated live queries.",
        }
        from src.evaluation.system_benchmark import build_live_system_benchmark_report

        return build_live_system_benchmark_report(
            stages=stages,
            overall_latency=latency(overall_samples),
            memory={
                "process_peak_rss_bytes": None,
                "stages": {
                    "retrieval": {
                        "python_heap_peak_increment_bytes": max(
                            0, peak_heap - before_heap
                        ),
                    }
                },
            },
            throughput={
                "queries_per_second": (
                    len(qa_records) / (median_overall / 1000)
                    if median_overall > 0 else None
                ),
                "answered_queries": 0,
                "queries": len(qa_records),
                "repetitions": 1,
            },
            cache_statistics=cache_statistics,
            host={
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
                "device": "cpu",
            },
            workload={
                "warmups": 0,
                "repetitions": 1,
                "queries": len(qa_records),
                "answered_queries": 0,
                "dataset_id": dataset_id,
                "graph_version": graph_version,
            },
            measurement_scope={
                "live": "Real retrieval and wall-clock retrieval latency for loaded graph data.",
                "extraction": "Not measured because the graph is already loaded.",
                "graph_construction": "Not measured because the graph is already loaded.",
                "reasoning": "Not measured in the live retrieval-only benchmark.",
                "explanation": "Not measured in the live retrieval-only benchmark.",
            },
        )

    get_live_system_benchmark = live_system_benchmark

    def export_system_benchmark_report(
        self,
        export_format: str = "diagnostic",
    ) -> dict[str, Any]:
        if export_format not in {"summary", "diagnostic"}:
            raise InferenceServiceError(
                "SYSTEM_BENCHMARK_EXPORT_FORMAT_INVALID",
                "format must be summary or diagnostic",
                fields=["format"],
                status_code=400,
            )
        report = self.system_benchmark_report()
        if report.get("status") == "unavailable":
            return dict(report)
        from src.evaluation.system_benchmark import (
            build_system_benchmark_diagnostic_report,
            build_system_benchmark_summary,
        )

        builder = (
            build_system_benchmark_summary
            if export_format == "summary"
            else build_system_benchmark_diagnostic_report
        )
        try:
            return builder(report)
        except ValueError as exc:
            raise InferenceServiceError(
                "SYSTEM_BENCHMARK_INVALID",
                str(exc),
                status_code=500,
            ) from exc

    export_system_benchmark = export_system_benchmark_report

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

    @app.get("/api/ingestion/capabilities")
    @app.get("/api/source-adapters")
    async def ingestion_capabilities() -> dict[str, Any]:
        return resolved_service.ingestion_capabilities()

    @app.post("/api/ingestion")
    @app.post("/api/ingestion/run")
    async def ingestion(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.ingest_raw_sources(payload)

    @app.post("/api/pipeline/explorer")
    @app.post("/api/pipeline-explorer")
    async def pipeline_explorer(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.pipeline_explorer_report(payload)

    @app.post("/api/provenance")
    @app.post("/api/provenance/drilldown")
    async def provenance(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.provenance_drilldown_report(payload)

    @app.post("/api/extraction-quality")
    async def extraction_quality(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.extraction_quality_report(payload)

    @app.post("/api/explanation-audit")
    async def explanation_audit(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        report = payload.get("pipeline_report") or payload
        return resolved_service.explanation_audit_report(report)

    @app.post("/api/source-agnostic")
    @app.get("/api/source-agnostic")
    async def source_agnostic(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.source_agnostic_report(payload)

    @app.post("/api/gold-extracted-comparison")
    @app.get("/api/gold-extracted-comparison")
    async def gold_extracted(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.gold_extracted_comparison_report(payload)

    @app.get("/api/universal-workflow")
    @app.get("/api/universal-framework")
    @app.get("/api/task134")
    async def universal_workflows() -> dict[str, Any]:
        return resolved_service.universal_framework_workflows()

    @app.post("/api/universal-workflow")
    @app.post("/api/universal-framework")
    @app.post("/api/task134")
    async def universal_workflow(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.save_universal_framework_session(payload or {})

    @app.post("/api/universal-workflow/report")
    @app.post("/api/universal-framework/report")
    async def universal_workflow_report(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.universal_framework_report(payload)

    @app.post("/api/universal-workflow/execute")
    @app.post("/api/universal-framework/execute")
    @app.post("/api/task134/execute")
    async def universal_workflow_execute(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.execute_universal_framework_workflow(payload)
    @app.get("/api/universal-workflow/scenarios")
    @app.get("/api/universal-framework/scenarios")
    @app.get("/api/task134/scenarios")
    async def universal_workflow_scenarios() -> dict[str, Any]:
        return resolved_service.task134_scenarios()

    @app.get("/api/document-lifecycle")
    @app.get("/api/task135")
    async def document_lifecycle_status() -> dict[str, Any]:
        return resolved_service.task135_lifecycle()

    @app.post("/api/document-lifecycle/session")
    @app.post("/api/task135/session")
    async def document_lifecycle_create(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.task135_create_session(payload)

    @app.post("/api/document-lifecycle/session/restore")
    @app.post("/api/task135/session/restore")
    async def document_lifecycle_restore(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task135_restore_session(payload)

    @app.post("/api/document-lifecycle/document")
    @app.post("/api/task135/document")
    async def document_lifecycle_document(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task135_persist_document(payload)

    @app.post("/api/document-lifecycle/extraction")
    @app.post("/api/task135/extraction")
    async def document_lifecycle_extraction(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task135_persist_extraction(payload)

    @app.post("/api/document-lifecycle/graph")
    @app.post("/api/task135/graph")
    async def document_lifecycle_graph(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task135_persist_graph(payload)

    @app.post("/api/document-lifecycle/graph/get")
    @app.post("/api/task135/graph/get")
    async def document_lifecycle_get_graph(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task135_get_graph(payload)

    @app.post("/api/document-lifecycle/cleanup")
    @app.post("/api/task135/cleanup")
    async def document_lifecycle_cleanup(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.task135_cleanup(payload)

    @app.get("/api/active-graphs")
    @app.get("/api/task136")
    async def active_graph_registry(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.task136_graph_registry(payload)

    @app.post("/api/active-graphs/register")
    @app.post("/api/task136/register")
    async def active_graph_register(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task136_register_graph(payload)

    @app.post("/api/active-graphs")
    @app.post("/api/active-graphs/list")
    @app.post("/api/task136/list")
    async def active_graph_list(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task136_list_graphs(payload)

    @app.post("/api/active-graphs/get")
    @app.post("/api/task136/get")
    async def active_graph_get(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task136_lookup_graph(payload)

    @app.get("/api/document-compatibility")
    @app.get("/api/task137")
    async def task137_status() -> dict[str, Any]:
        return resolved_service.task137_status()

    @app.post("/api/document-compatibility/spec")
    @app.post("/api/task137/spec")
    async def task137_benchmark_spec(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.task137_benchmark_spec(payload)

    @app.post("/api/document-compatibility/evaluate")
    @app.post("/api/task137/evaluate")
    async def task137_evaluate(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task137_evaluate(payload)

    @app.post("/api/document-compatibility/decision")
    @app.post("/api/task137/decision")
    async def task137_decision(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task137_architecture_decision(payload)

    @app.post("/api/document-compatibility/report")
    @app.post("/api/task137/report")
    async def task137_report(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task137_report(payload)

    @app.post("/api/task137/run")
    async def task137_run(payload: dict[str, Any]) -> dict[str, Any]:
        return resolved_service.task137_run(payload)

    @app.get("/api/system-benchmark")
    @app.get("/api/benchmark")
    @app.get("/api/benchmarks")
    async def system_benchmark() -> dict[str, Any]:
        return resolved_service.system_benchmark_report()

    @app.post("/api/system-benchmark/live")
    @app.post("/api/benchmark/live")
    async def live_system_benchmark(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return resolved_service.live_system_benchmark(payload)

    @app.get("/api/system-benchmark/export")
    @app.get("/api/benchmark/export")
    async def export_system_benchmark(format: str = "diagnostic") -> dict[str, Any]:
        return resolved_service.export_system_benchmark_report(format)

    return app


build_inference_service = InferenceService
