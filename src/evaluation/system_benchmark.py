"""Versioned system-benchmark dashboard report helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


_STAGES = ("extraction", "graph_construction", "retrieval", "reasoning", "explanation")


def build_system_benchmark_report(
    pipeline_report: Mapping[str, Any],
    *,
    source_kind: str = "stored_artifact",
) -> dict[str, Any]:
    """Adapt a Task 112 pipeline benchmark into a Task 133 dashboard report."""
    if pipeline_report.get("schema_version") != 1:
        raise ValueError("Unsupported pipeline benchmark schema")
    if pipeline_report.get("report") != "task112_pipeline_benchmark":
        raise ValueError("Expected a Task 112 pipeline benchmark report")
    if source_kind not in {"live_measurement", "stored_artifact"}:
        raise ValueError("source_kind must be live_measurement or stored_artifact")

    stages = pipeline_report.get("stages")
    if not isinstance(stages, Mapping):
        raise ValueError("Pipeline benchmark stages are missing")

    latency: dict[str, Any] = {}
    memory: dict[str, Any] = {}
    for name in _STAGES:
        row = stages.get(name)
        if not isinstance(row, Mapping):
            row = {}
        latency[name] = {
            "median_ms": row.get("median_ms"),
            "p95_ms": row.get("p95_ms"),
            "samples_ms": row.get("samples_ms") if isinstance(row.get("samples_ms"), list) else [],
            "calls_per_run": row.get("calls_per_run") if isinstance(row.get("calls_per_run"), list) else [],
        }
        memory[name] = {
            "python_heap_peak_increment_bytes": row.get("python_heap_peak_increment_bytes"),
        }

    workload = pipeline_report.get("workload")
    workload = dict(workload) if isinstance(workload, Mapping) else {}
    overall = pipeline_report.get("overall_latency")
    overall = dict(overall) if isinstance(overall, Mapping) else {}
    repetitions = workload.get("repetitions")
    queries = workload.get("queries")
    median_ms = overall.get("median_ms")
    throughput = None
    if isinstance(repetitions, int) and repetitions > 0 and isinstance(queries, int):
        if isinstance(median_ms, (int, float)) and median_ms > 0:
            throughput = queries / (median_ms / 1000.0)

    return {
        "schema_version": 1,
        "report": "task133_system_benchmark_dashboard",
        "task_id": 133,
        "status": "complete",
        "task133_benchmark": {
            "schema_version": 1,
            "task_id": 133,
            "status": "complete",
            "source": {
                "kind": source_kind,
                "is_live": source_kind == "live_measurement",
                "label": (
                    "Live measurement"
                    if source_kind == "live_measurement"
                    else "Stored benchmark artifact"
                ),
            },
            "latency": latency,
            "overall_latency": overall,
            "memory": {
                "stages": memory,
                "process_peak_rss_bytes": pipeline_report.get("process_peak_rss_bytes"),
            },
            "throughput": {
                "queries_per_second": throughput,
                "answered_queries": workload.get("answered_queries"),
                "queries": queries,
                "repetitions": repetitions,
            },
            "cache": pipeline_report.get("cache_statistics") if isinstance(
                pipeline_report.get("cache_statistics"), Mapping
            ) else {},
            "cache_statistics": pipeline_report.get("cache_statistics") if isinstance(
                pipeline_report.get("cache_statistics"), Mapping
            ) else {},
            "host": pipeline_report.get("host") if isinstance(pipeline_report.get("host"), Mapping) else {},
            "workload": workload,
            "measurement_scope": pipeline_report.get("measurement_scope")
            if isinstance(pipeline_report.get("measurement_scope"), Mapping) else {},
            "model_provenance": pipeline_report.get("model_provenance")
            if isinstance(pipeline_report.get("model_provenance"), Mapping) else {},
            "input_sha256": pipeline_report.get("input_sha256")
            if isinstance(pipeline_report.get("input_sha256"), Mapping) else {},
        },
    }


build_benchmark_dashboard_report = build_system_benchmark_report


def _task133_payload(report: Mapping[str, Any]) -> Mapping[str, Any]:
    benchmark = report.get("task133_benchmark")
    if isinstance(benchmark, Mapping):
        return benchmark
    if report.get("report") == "task112_pipeline_benchmark":
        return build_system_benchmark_report(report)["task133_benchmark"]
    raise ValueError("Expected a Task 112 or Task 133 benchmark report")


def build_system_benchmark_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Create a compact, portable Task 133 benchmark summary."""
    benchmark = _task133_payload(report)
    return {
        "schema_version": 1,
        "report": "task133_benchmark_summary",
        "task_id": 133,
        "status": benchmark.get("status", "complete"),
        "source": benchmark.get("source", {}),
        "latency": benchmark.get("latency", {}),
        "overall_latency": benchmark.get("overall_latency", {}),
        "memory": benchmark.get("memory", {}),
        "throughput": benchmark.get("throughput", {}),
        "cache_statistics": benchmark.get(
            "cache_statistics",
            benchmark.get("cache", {}),
        ),
    }


def build_system_benchmark_diagnostic_report(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Create a full Task 133 diagnostic export with measurement provenance."""
    benchmark = _task133_payload(report)
    summary = build_system_benchmark_summary(report)
    return {
        **summary,
        "report": "task133_benchmark_diagnostic",
        "diagnostics": {
            "host": benchmark.get("host", {}),
            "workload": benchmark.get("workload", {}),
            "measurement_scope": benchmark.get("measurement_scope", {}),
            "model_provenance": benchmark.get("model_provenance", {}),
            "input_sha256": benchmark.get("input_sha256", {}),
        },
        "source_report": dict(report),
    }


def build_live_system_benchmark_report(
    *,
    stages: Mapping[str, Mapping[str, Any]],
    overall_latency: Mapping[str, Any],
    memory: Mapping[str, Any] | None = None,
    throughput: Mapping[str, Any] | None = None,
    cache_statistics: Mapping[str, Any] | None = None,
    host: Mapping[str, Any] | None = None,
    workload: Mapping[str, Any] | None = None,
    measurement_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Task 133 live-report shape from actual service measurements."""
    pipeline_report: dict[str, Any] = {
        "schema_version": 1,
        "report": "task112_pipeline_benchmark",
        "stages": dict(stages),
        "overall_latency": dict(overall_latency),
        "process_peak_rss_bytes": (memory or {}).get("process_peak_rss_bytes"),
        "cache_statistics": dict(cache_statistics or {}),
        "host": dict(host or {}),
        "workload": dict(workload or {}),
        "measurement_scope": dict(measurement_scope or {}),
    }
    report = build_system_benchmark_report(
        pipeline_report,
        source_kind="live_measurement",
    )
    benchmark = report["task133_benchmark"]
    benchmark["throughput"] = dict(throughput or benchmark["throughput"])
    benchmark["memory"]["stages"] = {
        name: {
            "python_heap_peak_increment_bytes": (
                (memory or {}).get("stages", {}).get(name, {})
                .get("python_heap_peak_increment_bytes")
            )
        }
        for name in _STAGES
    }
    benchmark["memory"]["process_peak_rss_bytes"] = (
        (memory or {}).get("process_peak_rss_bytes")
    )
    return report


def load_system_benchmark_report(
    report_path: str | Path,
) -> dict[str, Any]:
    path = Path(report_path)
    if not path.is_file():
        return {
            "status": "unavailable",
            "schema_version": 1,
            "report": "task133_system_benchmark_dashboard",
            "task_id": 133,
        }
    pipeline_report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pipeline_report, Mapping):
        raise ValueError("Pipeline benchmark report must be a JSON object")
    return build_system_benchmark_report(pipeline_report)
