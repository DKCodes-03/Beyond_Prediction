import hashlib
import json
import zipfile

import pytest

from reproduction.phase6.compare_replay import compare
from reproduction.phase6.prepare_replay import (
    EXPANDED_FREEZE,
    prepare_replay,
    safe_relative_path,
    verify_checksums,
)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", r"a\b"])
def test_replay_rejects_unsafe_paths(name):
    with pytest.raises(ValueError, match="unsafe package path"):
        safe_relative_path(name)


def test_package_checksums_detect_tampering_and_missing_entries(tmp_path):
    (tmp_path / "artifacts.zip").write_bytes(b"data")
    (tmp_path / "expanded_source.zip").write_bytes(b"expanded")
    (tmp_path / "frozen_source.zip").write_bytes(b"source")
    files = ("artifacts.zip", "expanded_source.zip", "frozen_source.zip")
    lines = [
        f"{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}  {name}\n"
        for name in files
    ]
    (tmp_path / "checksums.sha256").write_text("".join(lines), encoding="ascii")
    verify_checksums(tmp_path)
    (tmp_path / "artifacts.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(tmp_path)
    (tmp_path / "checksums.sha256").write_text("".join(lines[1:]), encoding="ascii")
    with pytest.raises(ValueError, match="does not match"):
        verify_checksums(tmp_path)


def test_replay_comparison_detects_changed_decisions(tmp_path):
    report = {"test_example_count": 1, "aggregate_statistics": {}, "paired_seed_statistics": {}}
    prediction = {
        "qa_id": "q1",
        "candidate_answer_ids": ["a"],
        "predicted_answer_ids": ["a"],
        "retrieved_fact_ids": ["f"],
        "status": "ok",
    }
    original = tmp_path / "original"
    replay = tmp_path / "replay"
    for path in (original, replay):
        (path / "predictions").mkdir(parents=True)
        (path / "held_out_evaluation.json").write_text(json.dumps(report), encoding="utf-8")
        (path / "predictions" / "run.json").write_text(json.dumps([prediction]), encoding="utf-8")
    assert compare(original, replay) == 1
    prediction["predicted_answer_ids"] = []
    (replay / "predictions" / "run.json").write_text(json.dumps([prediction]), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction differs"):
        compare(original, replay)


def test_expanded_replay_uses_derived_source_snapshot(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    root = tmp_path / "root"
    (root / "src").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "src" / "marker.py").write_text("current", encoding="utf-8")
    source = b"expanded source"
    manifest = {
        "code": {"source_files": [
            {"path": "src/marker.py", "sha256": hashlib.sha256(source).hexdigest()}
        ]},
        "data_and_manifests": [],
        "checkpoints": [],
    }
    with zipfile.ZipFile(package / "artifacts.zip", "w") as archive:
        archive.writestr(EXPANDED_FREEZE, json.dumps(manifest))
    with zipfile.ZipFile(package / "expanded_source.zip", "w") as archive:
        archive.writestr("src/marker.py", source)
    with zipfile.ZipFile(package / "frozen_source.zip", "w"):
        pass
    names = ("artifacts.zip", "expanded_source.zip", "frozen_source.zip")
    (package / "checksums.sha256").write_text(
        "".join(
            f"{hashlib.sha256((package / name).read_bytes()).hexdigest()}  {name}\n"
            for name in names
        ),
        encoding="ascii",
    )
    destination = tmp_path / "replay"
    prepare_replay(destination, package=package, root=root, expanded=True)
    assert (destination / "src" / "marker.py").read_bytes() == source
