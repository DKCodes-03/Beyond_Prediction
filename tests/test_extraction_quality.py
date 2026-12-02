import hashlib
from pathlib import Path

import pytest

from src.evaluation.extraction_quality import (
    _confidence_distribution,
    build_extraction_quality_report,
)


_MANIFEST = Path("tests/fixtures/extraction_quality_manifest.json")


def test_report_is_reproducible_and_includes_extraction_quality_metrics():
    report = build_extraction_quality_report(_MANIFEST)

    assert report == build_extraction_quality_report(_MANIFEST)
    assert report["schema_version"] == 1
    assert report["input_sha256"][_MANIFEST.as_posix()] == hashlib.sha256(
        _MANIFEST.read_bytes()
    ).hexdigest()
    assert "tests/fixtures/entity_extraction/bulletin.md" in report["input_sha256"]
    assert report["metrics"]["entities"]["f1"] == 0.9375
    assert report["metrics"]["relations"]["recall"] == pytest.approx(8 / 9)
    assert report["metrics"]["timestamps"]["normalization_accuracy"] == pytest.approx(11 / 12)
    assert report["metrics"]["entity_resolution"]["decision_accuracy"] == pytest.approx(6 / 7)

    graph = report["graph_extraction"]
    assert graph["accepted_extraction_records"] == 3
    assert graph["unique_graph_facts"] == 2
    assert graph["duplicate_extraction_records"] == 1
    assert graph["duplicate_rate"] == pytest.approx(1 / 3)
    assert graph["confidence_distribution"]["unscored_records"] == 3
    assert graph["confidence_distribution"]["mean_score"] is None
    assert graph["failure_counts"] == {
        "event:unsupported_event_record": 1,
        "event:unsupported_relation": 1,
        "timestamp:missing_timestamp": 1,
    }


def test_confidence_buckets_separate_scored_zero_from_missing_scores():
    report = _confidence_distribution([None, 0, 0.25, 0.5, 0.75, 1])

    assert report["scored_records"] == 5
    assert report["unscored_records"] == 1
    assert report["mean_score"] == 0.5
    assert list(report["bins"].values()) == [1, 1, 1, 2]
