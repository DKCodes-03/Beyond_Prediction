import hashlib
import json
import zipfile
from pathlib import Path

from src.evaluation.deployment import (
    archive_task124_release_package,
    build_task124_deployment_report,
    write_task124_deployment_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_task124_builds_verifiable_deployment_report(tmp_path):
    report = build_task124_deployment_report(
        root=PROJECT_ROOT,
        output_dir=tmp_path,
        run_smoke_test=True,
    )

    assert report["task_id"] == 124
    assert report["setup_verification"]["status"] == "verified"
    assert report["demonstration_verification"]["status"] == "verified"
    assert report["checkpoint_loading"]["trusted_only"] is True
    assert report["licensing"]["redistribution"] == "not_claimed"

    paths = write_task124_deployment_report(report, output_dir=tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == report
    assert "Task 124" in paths["markdown"].read_text(encoding="utf-8")
    assert len(paths["sha256"].read_text().strip()) == 64


def test_task124_release_archive_excludes_restricted_data(tmp_path):
    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "data" / "raw").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    (root / "README.md").write_text(
        "python -m venv .venv\n"
        "python -m pip install -r requirements.txt\n"
        "python -m uvicorn src.inference.service:create_app --factory\n",
        encoding="utf-8",
    )
    (root / "configs" / "dataset.yaml").write_text("dataset: test\n", encoding="utf-8")
    (root / "src" / "safe.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "data" / "raw" / "restricted.json").write_text("{}", encoding="utf-8")
    (root / "checkpoints" / "model.pt").write_bytes(b"restricted")

    archive = tmp_path / "release.zip"
    manifest = archive_task124_release_package(
        root=root,
        archive_path=archive,
        report={"task_id": 124, "status": "verified"},
    )

    assert archive.is_file()
    assert len(manifest["sha256"]) == 64
    assert manifest["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text().strip() == manifest["sha256"]
    assert "data/raw/restricted.json" not in manifest["copied_files"]
    assert "checkpoints/model.pt" not in manifest["copied_files"]
    with zipfile.ZipFile(archive, "r") as package:
        names = set(package.namelist())
        assert "release_manifest.json" in names
        assert "MANIFEST.json" in names
        assert "deployment_report.json" in names
        inside = json.loads(package.read("release_manifest.json"))
        assert inside["licensing"]["raw_data_included"] is False
        assert inside["licensing"]["checkpoints_included"] is False
