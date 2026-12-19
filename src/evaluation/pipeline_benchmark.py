"""Measure CPU latency and Python allocation peaks for each pipeline stage."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import torch

from src.ingestion.artifact_store import _atomic_write
from src.ingestion.ingestion_pipeline import ingest_sources
from src.pipeline import SELRInference, answer_temporal_queries, load_selr_inference


_STAGES = ("extraction", "graph_construction", "retrieval", "reasoning", "explanation")


def _process_peak_rss() -> int | None:
    system = platform.system()
    if system == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                process,
                ctypes.byref(counters),
                counters.cb,
            ):
                return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError):
            return None
        return None
    if system in ("Darwin", "Linux"):
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value * (1024 if system == "Linux" else 1))
    return None


def benchmark_pipeline(
    config: str | Path,
    questions: list[dict[str, Any]],
    runtime: SELRInference,
    *,
    warmups: int = 5,
    repetitions: int = 25,
) -> dict[str, Any]:
    """Benchmark one fixture with checkpoint initialization outside the measurements."""
    if type(warmups) is not int or warmups < 0 or type(repetitions) is not int or repetitions < 1:
        raise ValueError("warmups must be nonnegative and repetitions must be positive")
    if next(runtime.model.parameters()).device.type != "cpu" or next(runtime.encoder.parameters()).device.type != "cpu":
        raise ValueError("this benchmark measures CPU execution only")
    if runtime.model.explanation_decoder is None or runtime.explanation_vocabulary is None:
        raise ValueError("benchmark requires an enabled explanation decoder and its vocabulary")
    if tracemalloc.is_tracing():
        raise ValueError("benchmark requires exclusive use of tracemalloc")

    def run(scope=None):
        ingestion, graph = ingest_sources(config, stage_scope=scope)
        if graph is None:
            raise ValueError("benchmark requires a completed ingestion graph")
        rows = answer_temporal_queries(graph, questions, runtime, explain=True, stage_scope=scope)
        return ingestion, rows

    for _ in range(warmups):
        run()

    durations = {name: [] for name in _STAGES}
    calls = {name: [] for name in _STAGES}
    overall = []
    for _ in range(repetitions):
        elapsed: dict[str, list[float]] = defaultdict(list)

        @contextmanager
        def time_stage(name):
            start = perf_counter_ns()
            yield
            elapsed[name].append((perf_counter_ns() - start) / 1_000_000)

        started = perf_counter_ns()
        ingestion, rows = run(time_stage)
        overall.append((perf_counter_ns() - started) / 1_000_000)
        for name in _STAGES:
            durations[name].append(sum(elapsed[name]) if elapsed[name] else None)
            calls[name].append(len(elapsed[name]))

    heap_peaks: dict[str, list[int]] = defaultdict(list)

    @contextmanager
    def trace_stage(name):
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        yield
        _, peak = tracemalloc.get_traced_memory()
        heap_peaks[name].append(max(0, peak - before))

    tracemalloc.start()
    try:
        run(trace_stage)
    finally:
        tracemalloc.stop()

    def latency(values):
        observed = sorted(value for value in values if value is not None)
        return {
            "median_ms": statistics.median(observed) if observed else None,
            "p95_ms": observed[math.ceil(0.95 * len(observed)) - 1] if observed else None,
            "samples_ms": values,
        }

    return {
        "schema_version": 1, "report": "task112_pipeline_benchmark",
        "host": {
            "platform": platform.platform(), "architecture": platform.machine(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "device": "cpu", "torch_threads": torch.get_num_threads(),
        },
        "workload": {
            "warmups": warmups, "repetitions": repetitions, "memory_passes": 1,
            "sources": len(ingestion["sources"]), "facts": ingestion["fact_count"],
            "queries": len(rows),
            "answered_queries": sum(row["prediction"]["status"] == "ok" for row in rows),
        },
        "model_provenance": runtime.provenance,
        "measurement_scope": {
            "latency": "Sum of calls within each stage per run. p95 uses the nearest rank.",
            "memory": "Largest positive Python allocation peak above stage-entry heap across individual calls in a separate traced pass.",
            "process_rss": "Process-lifetime high-water mark, including model loading and warmup. Native PyTorch allocations are outside the per-stage Python heap measurement.",
            "extraction": "Source I/O, event parsing, normalization, and entity resolution.",
            "graph_construction": "Fact canonicalization, graph and evidence indexing.",
            "reasoning": "Subgraph encoding, latent reasoning, candidate scoring, and answer decoding.",
            "explanation": "Greedy generation, path parsing, and evidence checking.",
            "overall": "Ingestion and QA only. Checkpoint loading, provenance replay, and artifact export are outside the measured run.",
        },
        "stages": {
            name: {
                **latency(durations[name]),
                "calls_per_run": calls[name],
                "python_heap_peak_increment_bytes": max(heap_peaks[name], default=None),
            }
            for name in _STAGES
        },
        "overall_latency": latency(overall),
        "process_peak_rss_bytes": _process_peak_rss(),
        "cache_statistics": {
            "available": False,
            "kind": "runtime_cache",
            "enabled": False,
            "hits": 0,
            "misses": 0,
            "size": 0,
            "evictions": 0,
            "note": "No runtime retrieval cache is enabled in this benchmark.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Task 112 pipeline stages.")
    for flag in ("ingestion-config", "questions", "comparison", "training-facts", "training-questions", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=25)
    args = parser.parse_args()
    inputs = {
        "ingestion_config": args.ingestion_config, "questions": args.questions,
        "comparison": args.comparison, "training_facts": args.training_facts,
        "training_questions": args.training_questions,
    }
    runtime = load_selr_inference(
        args.comparison, args.training_facts, args.training_questions,
        model_config_path=Path("configs/model_config.yaml"),
        retrieval_config_path=Path("configs/retrieval_config.yaml"),
    )
    config = json.loads(args.ingestion_config.read_text(encoding="utf-8"))
    for source in config["sources"]:
        path = args.ingestion_config.parent / source["path"]
        inputs[f"source:{path}"] = path
    protected = {*inputs.values(), Path(runtime.provenance["checkpoint_path"]), Path(runtime.provenance["vocabulary_path"])}
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("output must differ from input paths")
    report = benchmark_pipeline(
        args.ingestion_config, json.loads(args.questions.read_text(encoding="utf-8")),
        runtime, warmups=args.warmups, repetitions=args.repetitions,
    )
    report["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in inputs.items()
    }
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
