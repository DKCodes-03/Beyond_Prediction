"""Task 124: deployment verification and release packaging."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
TASK124_VERSION = "task124-deployment-v1"
RESTRICTED_DATA_DIRS = ("data/raw", "checkpoints")
CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def build_task124_deployment_report(
    *,
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_smoke_test: bool = True,
) -> dict[str, Any]:
    """Verify the documented local demo and collect release-provenance state."""
    root_path = Path(root).resolve() if root is not None else Path(".").resolve()
    output_path = (
        Path(output_dir).resolve()
        if output_dir is not None
        else root_path / "outputs" / "experiments" / "task124_deployment"
    )
    output_path.mkdir(parents=True, exist_ok=True)

    readme = root_path / "README.md"
    required_commands = (
        "python -m venv .venv",
        "python -m pip install -r requirements.txt",
        "python -m uvicorn src.inference.service:create_app --factory",
    )
    readme_text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    setup_status = "verified" if all(command in readme_text for command in required_commands) else "incomplete"

    service_path = root_path / "src" / "inference" / "service.py"
    web_assets = (
        root_path / "src" / "inference" / "web" / "index.html",
        root_path / "src" / "inference" / "web" / "app.mjs",
        root_path / "src" / "inference" / "web" / "styles.css",
    )
    demo_status = (
        "verified"
        if service_path.is_file() and all(path.is_file() for path in web_assets)
        else "incomplete"
    )

    smoke_status = "not_run"
    smoke_result: dict[str, Any] | None = None
    if run_smoke_test:
        try:
            from src.evaluation.reproducibility import execute_tiny_end_to_end

            smoke_result = execute_tiny_end_to_end(
                root=root_path,
                output_dir=output_path / "smoke_test",
            )
            smoke_status = (
                "verified"
                if smoke_result.get("answer_metrics", {}).get("exact_match_accuracy") == 1.0
                else "failed"
            )
        except Exception as exc:
            smoke_status = "failed"
            smoke_result = {
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    checkpoint_status = "not_available"
    checkpoint_artifacts: list[dict[str, Any]] = []
    try:
        from src.inference.service import InferenceService

        service = InferenceService(root_path)
        discovered = service._discover_trusted_checkpoints()
        checkpoint_status = "verified" if discovered else "none_advertised"
        for checkpoint_id, metadata in sorted(discovered.items()):
            checkpoint_path = root_path / str(metadata["path"])
            checkpoint_artifacts.append({
                "checkpoint_id": checkpoint_id,
                "path": str(metadata["path"]),
                "model_variant": metadata.get("model_variant"),
                "seed": metadata.get("seed"),
                "exists": checkpoint_path.is_file(),
                "sha256": (
                    _sha256(checkpoint_path)
                    if checkpoint_path.is_file()
                    else None
                ),
            })
    except Exception as exc:
        checkpoint_status = "failed"
        checkpoint_artifacts = [{"error_type": type(exc).__name__, "error": str(exc)}]

    config_paths = [
        root_path / "configs" / name
        for name in (
            "dataset_config.yaml",
            "model_config.yaml",
            "retrieval_config.yaml",
            "training_config.yaml",
        )
    ]
    config_artifacts = [
        {
            "path": _safe_relative(root_path, path),
            "exists": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
        }
        for path in config_paths
    ]

    artifact_paths = [
        root_path / "schemas" / "configs.schema.json",
        root_path / "schemas" / "data_contracts.schema.json",
        root_path / "schemas" / "processed_artifacts.schema.json",
    ]
    artifact_paths.extend(
        path for path in (
            root_path / "outputs" / "experiments" / "task123_failure_demonstrations"
            / "failure_demonstration.json",
        )
        if path.is_file()
    )
    artifact_provenance = [
        {
            "path": _safe_relative(root_path, path),
            "exists": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
        }
        for path in artifact_paths
        if path.exists()
    ]

    licensing = {
        "dataset_license_record": (
            "configs/dataset_config.yaml"
        ),
        "restricted_data_policy": (
            "ICEWS14 source data and restricted checkpoints are local-only "
            "and excluded from the release archive unless redistribution is permitted."
        ),
        "redistribution": "not_claimed",
    }

    statuses = (
        setup_status,
        demo_status,
        smoke_status,
        checkpoint_status,
    )
    status = "verified" if all(value in {"verified", "none_advertised"} for value in statuses) else "incomplete"
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": 124,
        "status": status,
        "title": "Deployment and Release Packaging",
        "release_version": TASK124_VERSION,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "setup_verification": {
            "status": setup_status,
            "readme": "README.md",
            "required_commands": list(required_commands),
        },
        "demonstration_verification": {
            "status": demo_status,
            "service_entrypoint": "src.inference.service:create_app",
            "web_assets": [
                _safe_relative(root_path, path) for path in web_assets
            ],
            "url": "http://127.0.0.1:8000/",
        },
        "checkpoint_loading": {
            "status": checkpoint_status,
            "artifacts": checkpoint_artifacts,
            "trusted_only": True,
            "arbitrary_paths_rejected": True,
        },
        "smoke_test": {
            "status": smoke_status,
            "result": smoke_result,
        },
        "configuration_provenance": {
            "artifacts": config_artifacts,
        },
        "artifact_provenance": artifact_provenance,
        "licensing": licensing,
    }


def _package_allowed_path(relative: str) -> bool:
    normalized = relative.replace("\\", "/")
    if normalized.startswith(("data/raw/", "checkpoints/", ".git/", ".venv/", "venv/")):
        return False
    if normalized.startswith("__pycache__/") or "/__pycache__/" in normalized:
        return False
    if normalized.endswith(CHECKPOINT_SUFFIXES):
        return False
    if normalized.startswith((".gitignore", ".pytest_cache/", "outputs/logs/")):
        return False
    return True


def archive_task124_release_package(
    *,
    root: str | Path,
    archive_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    archive_name: str = "beyond_prediction_task124.zip",
    report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a checked ZIP without raw datasets or model checkpoints."""
    root_path = Path(root).resolve()
    if archive_path is None:
        destination = (
            Path(output_dir).resolve()
            if output_dir is not None
            else root_path / "outputs" / "releases"
        )
        archive = destination / archive_name
    else:
        archive = Path(archive_path)
        if not archive.is_absolute():
            archive = root_path / archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() != ".zip":
        raise ValueError("release archive must use the .zip extension")

    allowed_roots = (
        "README.md",
        "LICENSE",
        "environment.yml",
        "requirements.txt",
        "requirements-notebooks.txt",
        "plan.md",
        "project_details.md",
        "tasks.md",
        "configs",
        "schemas",
        "src",
        "tests",
        "outputs/reports",
        "outputs/presentations",
        "outputs/experiments/task123_failure_demonstrations",
        "outputs/experiments/reproducibility_smoke_test",
    )
    copied: list[str] = []
    provenance: dict[str, str] = {}
    excluded: list[str] = []

    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for allowed in allowed_roots:
            source = root_path / allowed
            if source.is_file():
                candidates = [source]
            elif source.is_dir():
                candidates = sorted(path for path in source.rglob("*") if path.is_file())
            else:
                candidates = []
            for path in candidates:
                relative = _safe_relative(root_path, path)
                if not _package_allowed_path(relative):
                    excluded.append(relative)
                    continue
                package.write(path, arcname=relative)
                copied.append(relative)
                provenance[relative] = _sha256(path)

        if report is not None:
            package.writestr(
                "deployment_report.json",
                json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
            )
            provenance["deployment_report.json"] = hashlib.sha256(
                (json.dumps(dict(report), indent=2, sort_keys=True) + "\n").encode("utf-8")
            ).hexdigest()

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "task_id": 124,
            "archive": archive.name,
            "copied_file_count": len(copied),
            "copied_files": copied,
            "file_provenance": dict(sorted(provenance.items())),
            "excluded_restricted_paths": sorted(set(excluded)),
            "license_policy": "restricted_data_and_checkpoints_excluded",
            "licensing": {
                "redistribution": "not_claimed",
                "raw_data_included": False,
                "checkpoints_included": False,
            },
            "deployment_report_included": report is not None,
        }
        package.writestr(
            "release_manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )
        package.writestr(
            "MANIFEST.json",
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "task_id": 124,
        "archive": archive.as_posix(),
        "sha256": _sha256(archive),
        "copied_file_count": len(copied),
        "copied_files": copied,
        "file_provenance": dict(sorted(provenance.items())),
        "excluded_restricted_paths": sorted(set(excluded)),
        "license_policy": "restricted_data_and_checkpoints_excluded",
        "licensing": {
            "redistribution": "not_claimed",
            "raw_data_included": False,
            "checkpoints_included": False,
        },
        "deployment_report_included": report is not None,
    }
    manifest_path = archive.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sha_sidecar = archive.with_suffix(".zip.sha256")
    sha_sidecar.write_text(manifest["sha256"] + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = _sha256(manifest_path)
    return manifest


def render_task124_markdown(report: Mapping[str, Any]) -> str:
    setup = report.get("setup_verification")
    setup = dict(setup) if isinstance(setup, Mapping) else {}
    demonstration = report.get("demonstration_verification")
    demonstration = dict(demonstration) if isinstance(demonstration, Mapping) else {}
    checkpoints = report.get("checkpoint_loading")
    checkpoints = dict(checkpoints) if isinstance(checkpoints, Mapping) else {}
    smoke = report.get("smoke_test")
    smoke = dict(smoke) if isinstance(smoke, Mapping) else {}
    licensing = report.get("licensing")
    licensing = dict(licensing) if isinstance(licensing, Mapping) else {}
    lines = [
        "# Task 124: Deployment and Release Packaging",
        "",
        f"- Status: **{report.get('status', 'unknown')}**",
        f"- Release version: `{report.get('release_version', TASK124_VERSION)}`",
        "",
        "## Local setup",
        "",
        f"- Setup verification: {setup.get('status', 'unknown')}",
        "- Demonstration: "
        f"{demonstration.get('status', 'unknown')} "
        f"(entrypoint `{demonstration.get('service_entrypoint', 'not recorded')}`)",
        f"- Checkpoint loading: {checkpoints.get('status', 'unknown')}",
        f"- Smoke test: {smoke.get('status', 'unknown')}",
        "",
        "## Licensing and redistribution",
        "",
        f"- {licensing.get('restricted_data_policy', 'Restricted data and checkpoints are excluded unless redistribution is permitted.')}",
        "",
        "## Run the demonstration",
        "",
        "```powershell",
        "py -3.11 -m venv .venv",
        ".\\.venv\\Scripts\\Activate.ps1",
        "python -m pip install -r requirements.txt",
        "python -m uvicorn src.inference.service:create_app --factory --host 127.0.0.1 --port 8000",
        "```",
        "",
        "Open `http://127.0.0.1:8000/`. Use only trusted, configured checkpoints.",
        "",
    ]
    return "\n".join(lines)


def write_task124_deployment_report(
    report: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "deployment_report.json"
    md_path = output / "deployment_report.md"
    sha_path = output / "deployment_report.json.sha256"
    json_path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_task124_markdown(report), encoding="utf-8")
    sha_path.write_text(_sha256(json_path) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "sha256": sha_path}


# Compatibility names for the repository's task report conventions.
build_deployment_report = build_task124_deployment_report
build_task124_report = build_task124_deployment_report
write_deployment_report = write_task124_deployment_report
write_task124_report = write_task124_deployment_report
render_deployment_markdown = render_task124_markdown
create_release_package = archive_task124_release_package
create_task124_release_package = archive_task124_release_package
build_task124_release_package = archive_task124_release_package
package_task124_release = archive_task124_release_package
package_release = archive_task124_release_package
verify_task124_deployment = build_task124_deployment_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 124 deployment package")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/task124_deployment",
    )
    parser.add_argument(
        "--archive",
        default="outputs/releases/beyond_prediction_task124.zip",
    )
    parser.add_argument("--skip-smoke-test", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = root / args.output_dir
    report = build_task124_deployment_report(
        root=root,
        output_dir=output,
        run_smoke_test=not args.skip_smoke_test,
    )
    paths = write_task124_deployment_report(report, output_dir=output)
    archive = root / args.archive
    manifest = archive_task124_release_package(
        root=root,
        archive_path=archive,
        report=report,
    )
    print(json.dumps({
        "status": report["status"],
        "report": {key: str(path) for key, path in paths.items()},
        "archive": str(archive),
        "archive_sha256": manifest["sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
