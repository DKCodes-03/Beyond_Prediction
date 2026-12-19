from src.evaluation.system_benchmark import (
    build_system_benchmark_diagnostic_report,
    build_system_benchmark_report,
    build_system_benchmark_summary,
)


def test_system_benchmark_dashboard_adapts_task112_report():
    report = build_system_benchmark_report({
        "schema_version": 1,
        "report": "task112_pipeline_benchmark",
        "host": {"device": "cpu"},
        "workload": {"queries": 2, "answered_queries": 1, "repetitions": 25},
        "stages": {
            "extraction": {"median_ms": 10.0, "p95_ms": 12.0, "samples_ms": [10.0, 11.0], "python_heap_peak_increment_bytes": 100},
            "graph_construction": {"median_ms": 5.0, "p95_ms": 6.0, "samples_ms": [5.0, 6.0]},
            "retrieval": {"median_ms": 7.0, "p95_ms": 8.0, "samples_ms": [7.0, 8.0]},
            "reasoning": {"median_ms": 20.0, "p95_ms": 22.0, "samples_ms": [20.0, 22.0]},
            "explanation": {"median_ms": 9.0, "p95_ms": 10.0, "samples_ms": [9.0, 10.0]},
        },
        "overall_latency": {"median_ms": 51.0, "p95_ms": 55.0, "samples_ms": [51.0, 55.0]},
        "process_peak_rss_bytes": 1234,
    })

    benchmark = report["task133_benchmark"]
    assert benchmark["task_id"] == 133
    assert benchmark["source"]["kind"] == "stored_artifact"
    assert benchmark["source"]["is_live"] is False
    assert benchmark["latency"]["extraction"]["median_ms"] == 10.0
    assert benchmark["memory"]["process_peak_rss_bytes"] == 1234
    assert benchmark["throughput"]["queries_per_second"] > 0


def test_system_benchmark_live_report_keeps_unmeasured_stages_unavailable():
    from src.evaluation.system_benchmark import build_live_system_benchmark_report

    unavailable = {
        name: {"median_ms": None, "p95_ms": None, "samples_ms": []}
        for name in (
            "extraction",
            "graph_construction",
            "retrieval",
            "reasoning",
            "explanation",
        )
    }
    unavailable["retrieval"] = {
        "median_ms": 4.0,
        "p95_ms": 5.0,
        "samples_ms": [4.0, 5.0],
    }
    report = build_live_system_benchmark_report(
        stages=unavailable,
        overall_latency={"median_ms": 6.0, "p95_ms": 7.0, "samples_ms": [6.0, 7.0]},
        cache_statistics={"available": True, "enabled": False, "hits": 0, "misses": 2},
        throughput={"queries_per_second": 333.0, "queries": 2, "repetitions": 1},
    )

    benchmark = report["task133_benchmark"]
    assert benchmark["source"]["kind"] == "live_measurement"
    assert benchmark["source"]["is_live"] is True
    assert benchmark["latency"]["retrieval"]["median_ms"] == 4.0
    assert benchmark["latency"]["extraction"]["median_ms"] is None
    assert benchmark["cache"]["enabled"] is False


def test_system_benchmark_exports_separate_summary_from_diagnostics():
    pipeline_report = {
        "schema_version": 1,
        "report": "task112_pipeline_benchmark",
        "host": {"device": "cpu"},
        "workload": {"queries": 2, "repetitions": 3},
        "measurement_scope": {"latency": "per-run median"},
        "model_provenance": {"checkpoint_sha256": "abc"},
        "input_sha256": {"questions": "def"},
        "stages": {
            "extraction": {"median_ms": 10.0},
            "graph_construction": {"median_ms": 5.0},
            "retrieval": {"median_ms": 7.0},
            "reasoning": {"median_ms": 20.0},
            "explanation": {"median_ms": 9.0},
        },
        "overall_latency": {"median_ms": 51.0},
        "cache_statistics": {"available": False, "enabled": False},
    }

    summary = build_system_benchmark_summary(pipeline_report)
    diagnostic = build_system_benchmark_diagnostic_report(pipeline_report)

    assert summary["report"] == "task133_benchmark_summary"
    assert summary["latency"]["explanation"]["median_ms"] == 9.0
    assert summary["cache_statistics"]["available"] is False
    assert "diagnostics" not in summary
    assert diagnostic["report"] == "task133_benchmark_diagnostic"
    assert diagnostic["diagnostics"]["measurement_scope"]["latency"] == "per-run median"
    assert diagnostic["diagnostics"]["input_sha256"]["questions"] == "def"
    assert diagnostic["source_report"] == pipeline_report
