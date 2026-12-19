"""Persistent lifecycle management for uploaded document QA artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ingestion.artifact_store import _atomic_write


LIFECYCLE_SCHEMA_VERSION = 1


class DocumentLifecycleError(ValueError):
    """A lifecycle validation or integrity failure."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _text(value: Any, field: str, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DocumentLifecycleError(f"{field} must be a non-empty string")
    return value.strip()


def _canonical_bytes(content: str | bytes | bytearray) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, bytearray):
        return bytes(content)
    if isinstance(content, str):
        return content.encode("utf-8")
    raise DocumentLifecycleError("document content must be text or bytes")


def _graph_payload(graph: Any) -> dict[str, Any]:
    if isinstance(graph, Mapping):
        payload = dict(graph)
    elif hasattr(graph, "facts"):
        facts = [dict(fact) for fact in graph.facts]
        payload = {"facts": facts, "statistics": {
            "node_count": len(graph.entity_ids),
            "edge_count": getattr(graph, "fact_count", len(facts)),
            "temporal_coverage": (
                {"start": min((f["timestamp"] for f in facts), default=None),
                 "end": max((f["timestamp"] for f in facts), default=None)}
                if facts else {"start": None, "end": None}
            ),
        }}
    else:
        raise DocumentLifecycleError("graph must be a mapping or TemporalGraph")

    facts = payload.get("facts")
    if not isinstance(facts, list):
        raise DocumentLifecycleError("graph.facts must be a list")
    for index, fact in enumerate(facts):
        if not isinstance(fact, Mapping):
            raise DocumentLifecycleError(f"graph.facts[{index}] must be an object")
        required = ("fact_id", "subject_id", "relation_id", "object_id", "timestamp")
        missing = [field for field in required if not isinstance(fact.get(field), str) or not fact[field].strip()]
        if missing:
            raise DocumentLifecycleError(
                f"graph.facts[{index}] missing required fields: {sorted(missing)!r}"
            )
    fact_ids = [fact["fact_id"] for fact in facts]
    if len(fact_ids) != len(set(fact_ids)):
        raise DocumentLifecycleError("graph.facts contains duplicate fact_id values")

    timestamps = [fact["timestamp"] for fact in facts]
    subject_object_ids = {
        fact[field]
        for fact in facts
        for field in ("subject_id", "object_id")
    }
    derived_statistics = {
        "node_count": len(subject_object_ids),
        "edge_count": len(facts),
        "fact_count": len(facts),
        "temporal_coverage": (
            {"start": min(timestamps), "end": max(timestamps)}
            if timestamps else {"start": None, "end": None}
        ),
    }
    statistics = payload.get("statistics")
    if statistics is not None:
        if not isinstance(statistics, Mapping):
            raise DocumentLifecycleError("graph.statistics must be an object")
        for field in ("node_count", "edge_count", "fact_count"):
            if field in statistics:
                value = statistics[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise DocumentLifecycleError(f"graph.statistics.{field} must be a non-negative integer")
        normalized_statistics = dict(derived_statistics)
        normalized_statistics.update(dict(statistics))
        if "temporal_coverage" not in normalized_statistics:
            normalized_statistics["temporal_coverage"] = derived_statistics["temporal_coverage"]
        payload["statistics"] = normalized_statistics
    else:
        payload["statistics"] = derived_statistics
    return payload


class DocumentLifecycleManager:
    """Own the persistent session, document, extraction, and graph lifecycle."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_sessions: int = 100,
        max_documents_per_session: int = 100,
        max_artifacts_per_session: int = 500,
        max_age_days: int | None = 30,
    ) -> None:
        for name, value in (
            ("max_sessions", max_sessions),
            ("max_documents_per_session", max_documents_per_session),
            ("max_artifacts_per_session", max_artifacts_per_session),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DocumentLifecycleError(f"{name} must be a positive integer")
        if max_age_days is not None and (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, int)
            or max_age_days < 1
        ):
            raise DocumentLifecycleError("max_age_days must be a positive integer or None")

        self.root = Path(root).resolve() / "document_sessions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_sessions = max_sessions
        self.max_documents_per_session = max_documents_per_session
        self.max_artifacts_per_session = max_artifacts_per_session
        self.max_age_days = max_age_days

    def create_session(
        self,
        *,
        session_id: str | None = None,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if session_id is not None:
            session_id = _text(session_id, "session_id")
            if "/" in session_id or "\\" in session_id or session_id in {".", ".."}:
                raise DocumentLifecycleError("session_id must be a safe single path component")
        else:
            session_id = uuid.uuid4().hex
        session_dir = self.root / session_id
        if session_dir.exists():
            raise DocumentLifecycleError(f"session already exists: {session_id}")
        extra = dict(metadata) if isinstance(metadata, Mapping) else {}
        if metadata is not None and not isinstance(metadata, Mapping):
            raise DocumentLifecycleError("metadata must be an object")
        now = _utc_now()
        session = {
            "schema_version": LIFECYCLE_SCHEMA_VERSION,
            "session_id": session_id,
            "name": name.strip() if isinstance(name, str) and name.strip() else "Document QA session",
            "ownership": {
                "model": "active_local_session",
                "authenticated_multi_user": False,
                "session_boundary": "all artifacts are owned by this active local session",
            },
            "created_at": now,
            "updated_at": now,
            "metadata": extra,
            "documents": {},
            "extractions": {},
            "graphs": {},
            "graph_registry": {},
            "active_document_ids": [],
            "active_graph_ids": [],
            "recovery": {"status": "healthy", "failures": []},
        }
        session_dir.mkdir(parents=True)
        self._write_session(session)
        self.cleanup()
        return self._public_session(session)

    def restore_session(self, session_id: str) -> dict[str, Any]:
        session_id = _text(session_id, "session_id")
        session = self._read_session(session_id)
        self._verify_session(session)
        return self._public_session(session)

    load_session = restore_session

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions = []
        for session_dir in sorted(self.root.glob("*"), key=lambda path: path.name):
            if not session_dir.is_dir():
                continue
            try:
                session = self._read_session(session_dir.name)
                self._verify_session(session)
            except (DocumentLifecycleError, json.JSONDecodeError, OSError):
                continue
            sessions.append(self._public_session(session))
        return sorted(sessions, key=lambda item: (item["created_at"], item["session_id"]))

    def persist_document(
        self,
        session_id: str,
        content: str | bytes | bytearray,
        *,
        filename: str | None = None,
        media_type: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self._read_session(session_id)
        if len(session["documents"]) >= self.max_documents_per_session:
            raise DocumentLifecycleError(
                "document retention limit reached for this session"
            )
        raw = _canonical_bytes(content)
        checksum = _sha256_bytes(raw)
        document_id = f"document-{checksum[:20]}"
        now = _utc_now()
        if document_id in session["documents"]:
            session["active_document_ids"] = list(dict.fromkeys(
                session["active_document_ids"] + [document_id]
            ))
            session["updated_at"] = now
            self._write_session(session)
            return dict(session["documents"][document_id])

        document_dir = self.root / session_id / "documents" / document_id
        document_dir.mkdir(parents=True, exist_ok=True)
        content_path = document_dir / ("document.bin" if isinstance(content, (bytes, bytearray)) else "document.txt")
        content_path.write_bytes(raw)
        document = {
            "document_id": document_id,
            "artifact_type": "document",
            "filename": _text(filename, "filename", allow_none=True) if filename is not None else None,
            "media_type": _text(media_type, "media_type", allow_none=True) if media_type is not None else None,
            "version": 1,
            "sha256": checksum,
            "byte_count": len(raw),
            "created_at": now,
            "provenance": dict(provenance) if isinstance(provenance, Mapping) else {},
            "path": content_path.relative_to(self.root).as_posix(),
        }
        session["documents"][document_id] = document
        session["active_document_ids"] = list(dict.fromkeys(
            session["active_document_ids"] + [document_id]
        ))
        session["updated_at"] = now
        self._write_session(session)
        return dict(document)

    def persist_extraction(
        self,
        session_id: str,
        document_id: str,
        extraction: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        version: str | int = 1,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self._read_session(session_id)
        if document_id not in session["documents"]:
            raise DocumentLifecycleError(f"unknown document_id: {document_id}")
        if isinstance(extraction, Mapping):
            payload: dict[str, Any] = dict(extraction)
        elif isinstance(extraction, Sequence) and not isinstance(extraction, (str, bytes)):
            payload = {"records": [dict(record) for record in extraction]}
        else:
            raise DocumentLifecycleError("extraction must be an object or sequence of objects")

        version_text = str(version).strip()
        if not version_text:
            raise DocumentLifecycleError("version must be non-empty")
        extraction_id = f"extraction-{_sha256_text({'document_id': document_id, 'payload': payload, 'version': version_text})[:20]}"
        existing = session["extractions"].get(extraction_id)
        if existing is not None:
            return dict(existing)
        count = len(session["extractions"]) + sum(
            len(entry.get("versions", {})) for entry in session["graphs"].values()
        )
        if count + 1 > self.max_artifacts_per_session:
            raise DocumentLifecycleError(
                "artifact retention limit reached for this session"
            )
        payload_bytes = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        artifact_dir = self.root / session_id / "extractions" / extraction_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / f"extraction-{version_text}.json"
        file_text = payload_bytes.decode("utf-8") + "\n"
        _atomic_write(path, file_text)
        checksum = _sha256_bytes(file_text.encode("utf-8"))
        artifact = {
            "extraction_id": extraction_id,
            "artifact_type": "extraction",
            "document_id": document_id,
            "version": version_text,
            "sha256": checksum,
            "created_at": _utc_now(),
            "provenance": dict(provenance) if isinstance(provenance, Mapping) else {},
            "path": path.relative_to(self.root).as_posix(),
        }
        session["extractions"][extraction_id] = artifact
        session["updated_at"] = artifact["created_at"]
        self._enforce_artifact_limit(session)
        self._write_session(session)
        return dict(artifact)

    def persist_graph(
        self,
        session_id: str,
        graph: Any,
        *,
        document_ids: Iterable[str] = (),
        graph_id: str | None = None,
        version: str | int = 1,
        provenance: Mapping[str, Any] | None = None,
        schema: str = "temporal_knowledge_graph",
        compatibility: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self._read_session(session_id)
        document_ids_list = list(dict.fromkeys(str(value) for value in document_ids))
        unknown = [value for value in document_ids_list if value not in session["documents"]]
        if unknown:
            raise DocumentLifecycleError(f"unknown document_id values: {unknown!r}")
        payload = _graph_payload(graph)
        schema = _text(schema, "schema")
        if schema not in {
            "temporal_knowledge_graph",
            "temporal_graph",
            "document_derived_temporal_graph",
        }:
            raise DocumentLifecycleError(f"unsupported graph schema: {schema}")
        if compatibility is not None and not isinstance(compatibility, Mapping):
            raise DocumentLifecycleError("compatibility must be an object")
        compatibility_payload = dict(compatibility) if compatibility is not None else {}
        if compatibility_payload.get("status") not in (None, "compatible"):
            raise DocumentLifecycleError("graph compatibility status must be 'compatible'")
        compatibility_payload.setdefault("status", "compatible")
        compatibility_payload.setdefault("schema", schema)
        version_text = str(version).strip()
        if not version_text:
            raise DocumentLifecycleError("version must be non-empty")
        checksum = _sha256_text(payload)
        existing_versions = len(session["graphs"].get(graph_id, {}).get("versions", {})) if graph_id is not None else 0
        count = len(session["extractions"]) + sum(
            len(entry.get("versions", {})) for entry in session["graphs"].values()
        )
        if graph_id not in session["graphs"] or existing_versions == 0:
            count += 1
        elif str(version).strip() not in session["graphs"][graph_id]["versions"]:
            count += 1
        if count > self.max_artifacts_per_session:
            raise DocumentLifecycleError(
                "artifact retention limit reached for this session"
            )
        if graph_id is None:
            graph_id = f"graph-{_sha256_text({'session_id': session_id, 'document_ids': document_ids_list, 'payload': payload})[:20]}"
        graph_id = _text(graph_id, "graph_id")
        artifact_dir = self.root / session_id / "graphs" / graph_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / f"{version_text}.json"
        metadata = {
            "graph_id": graph_id,
            "artifact_type": "graph",
            "document_ids": document_ids_list,
            "version": version_text,
            "schema": schema,
            "sha256": checksum,
            "created_at": _utc_now(),
            "statistics": payload.get("statistics") or {
                "node_count": len(payload.get("nodes", [])),
                "edge_count": len(payload.get("edges", [])),
                "fact_count": len(payload.get("facts", [])),
            },
            "provenance": dict(provenance) if isinstance(provenance, Mapping) else {},
            "compatibility": compatibility_payload,
            "source_summaries": [
                {
                    "document_id": document_id,
                    "filename": session["documents"][document_id].get("filename"),
                    "media_type": session["documents"][document_id].get("media_type"),
                    "sha256": session["documents"][document_id].get("sha256"),
                    "provenance": session["documents"][document_id].get("provenance", {}),
                }
                for document_id in document_ids_list
            ],
            "path": path.relative_to(self.root).as_posix(),
        }
        envelope = {"schema_version": LIFECYCLE_SCHEMA_VERSION, "graph": payload, "artifact": metadata}
        _atomic_write(path, json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
        if graph_id in session["graphs"]:
            old = session["graphs"][graph_id]
            versions = old.get("versions", {})
            versions[version_text] = metadata
            old["versions"] = versions
            old["active_version"] = version_text
        else:
            session["graphs"][graph_id] = {
                "graph_id": graph_id,
                "artifact_type": "graph",
                "active_version": version_text,
                "versions": {version_text: metadata},
            }
        registry = session.setdefault("graph_registry", {})
        registry_entry = registry.setdefault(graph_id, {
            "graph_id": graph_id,
            "registered_at": metadata["created_at"],
            "active_version": version_text,
            "versions": {},
        })
        registry_entry["active_version"] = version_text
        registry_entry["versions"][version_text] = dict(metadata)
        session["active_graph_ids"] = list(dict.fromkeys(session["active_graph_ids"] + [graph_id]))
        session["updated_at"] = metadata["created_at"]
        self._enforce_artifact_limit(session)
        self._write_session(session)
        return dict(metadata)

    def get_graph(self, session_id: str, graph_id: str, version: str | None = None) -> dict[str, Any]:
        session = self._read_session(session_id)
        entry = session["graphs"].get(graph_id)
        if entry is None:
            raise DocumentLifecycleError(f"unknown graph_id: {graph_id}")
        selected = version or entry["active_version"]
        metadata = entry["versions"].get(str(selected))
        if metadata is None:
            raise DocumentLifecycleError(f"unknown graph version: {selected}")
        path = self.root / metadata["path"]
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if envelope.get("artifact", {}).get("sha256") != metadata["sha256"]:
            raise DocumentLifecycleError("graph artifact checksum mismatch")
        actual_payload_checksum = _sha256_text(envelope["graph"])
        if actual_payload_checksum != metadata["sha256"]:
            raise DocumentLifecycleError("graph payload checksum mismatch")
        return {
            "artifact": dict(metadata),
            "graph": dict(envelope["graph"]),
        }

    def register_graph(
        self,
        session_id: str,
        graph: Any,
        *,
        document_ids: Iterable[str] = (),
        graph_id: str | None = None,
        version: str | int = 1,
        provenance: Mapping[str, Any] | None = None,
        schema: str = "temporal_knowledge_graph",
        compatibility: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist and immediately add a compatible graph to the active session."""
        return self.persist_graph(
            session_id,
            graph,
            document_ids=document_ids,
            graph_id=graph_id,
            version=version,
            provenance=provenance,
            schema=schema,
            compatibility=compatibility,
        )

    def list_registered_graphs(self, session_id: str) -> list[dict[str, Any]]:
        session = self._read_session(session_id)
        self._verify_session(session)
        registry = session.setdefault("graph_registry", {})
        active: list[dict[str, Any]] = []
        for graph_id in session.get("active_graph_ids", []):
            entry = registry.get(graph_id)
            if entry is None:
                continue
            active_version = entry["active_version"]
            active.append(dict(entry["versions"][active_version]))
        return active

    def get_registered_graph(
        self,
        session_id: str,
        graph_id: str,
        version: str | None = None,
    ) -> dict[str, Any]:
        session = self._read_session(session_id)
        self._verify_session(session)
        entry = session.setdefault("graph_registry", {}).get(graph_id)
        if entry is None or graph_id not in session.get("active_graph_ids", []):
            raise DocumentLifecycleError(f"graph is not registered in the active session: {graph_id}")
        selected = str(version or entry["active_version"])
        descriptor = entry["versions"].get(selected)
        if descriptor is None:
            raise DocumentLifecycleError(f"unknown graph version: {selected}")
        return self.get_graph(session_id, graph_id, selected)

    def resolve_active_graph(
        self,
        session_id: str,
        graph_id: str | None = None,
        version: str | None = None,
    ) -> dict[str, Any]:
        """Resolve an explicit graph or the latest graph active in the session."""
        session = self._read_session(session_id)
        self._verify_session(session)
        if graph_id is None:
            active_ids = session.get("active_graph_ids", [])
            if not active_ids:
                raise DocumentLifecycleError("session has no active registered graph")
            graph_id = active_ids[-1]
        return self.get_registered_graph(session_id, graph_id, version)

    list_active_graphs = list_registered_graphs
    get_active_graph = get_registered_graph
    lookup_graph = get_registered_graph

    def cleanup(self, *, session_ids: Iterable[str] | None = None) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        removed: list[str] = []
        selected = list(session_ids) if session_ids is not None else None
        candidates = []
        for path in sorted(self.root.glob("*"), key=lambda item: item.name):
            if not path.is_dir():
                continue
            if selected is not None and path.name not in selected:
                continue
            try:
                session = self._read_session(path.name)
            except (DocumentLifecycleError, json.JSONDecodeError, OSError):
                continue
            candidates.append((session, path))

        for session, path in candidates:
            created = datetime.fromisoformat(session["created_at"].replace("Z", "+00:00"))
            expired = self.max_age_days is not None and (now - created).days >= self.max_age_days
            if expired:
                shutil.rmtree(path)
                removed.append(session["session_id"])

        remaining = [path for path in self.root.iterdir() if path.is_dir()]
        if len(remaining) > self.max_sessions:
            valid = []
            for path in remaining:
                try:
                    session = self._read_session(path.name)
                    valid.append((session["created_at"], path))
                except (DocumentLifecycleError, json.JSONDecodeError, OSError):
                    continue
            for _, path in sorted(valid)[:-self.max_sessions]:
                shutil.rmtree(path)
                removed.append(path.name)
        return {"removed_session_ids": removed, "retained_session_count": len([p for p in self.root.iterdir() if p.is_dir()])}

    def delete_session(self, session_id: str) -> bool:
        session_id = _text(session_id, "session_id")
        path = self.root / session_id
        if not path.is_dir():
            return False
        shutil.rmtree(path)
        return True

    def _session_path(self, session_id: str) -> Path:
        session_id = _text(session_id, "session_id")
        if "/" in session_id or "\\" in session_id or session_id in {".", ".."}:
            raise DocumentLifecycleError("session_id must be a safe single path component")
        return self.root / session_id

    def _read_session(self, session_id: str) -> dict[str, Any]:
        path = self._session_path(session_id) / "session.json"
        if not path.is_file():
            raise DocumentLifecycleError(f"unknown session_id: {session_id}")
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DocumentLifecycleError(f"session manifest is corrupt: {session_id}") from exc
        if not isinstance(session, dict):
            raise DocumentLifecycleError(f"session manifest is invalid: {session_id}")
        if "graph_registry" not in session:
            session["graph_registry"] = {}
        registry = session["graph_registry"]
        for graph_id, entry in session.get("graphs", {}).items():
            if graph_id not in registry:
                versions = entry.get("versions", {})
                active_version = entry.get("active_version")
                if not versions or not active_version:
                    continue
                registry[graph_id] = {
                    "graph_id": graph_id,
                    "registered_at": versions[active_version].get("created_at", _utc_now()),
                    "active_version": active_version,
                    "versions": {str(version): dict(metadata) for version, metadata in versions.items()},
                }
        return session

    def _write_session(self, session: Mapping[str, Any]) -> None:
        session_id = str(session["session_id"])
        path = self._session_path(session_id) / "session.json"
        _atomic_write(path, json.dumps(session, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")

    def _verify_session(self, session: Mapping[str, Any]) -> None:
        if session.get("schema_version") != LIFECYCLE_SCHEMA_VERSION:
            raise DocumentLifecycleError("unsupported document lifecycle schema version")
        if session.get("ownership", {}).get("authenticated_multi_user") is not False:
            raise DocumentLifecycleError("lifecycle ownership model must not imply authenticated isolation")
        active_graph_ids = session.get("active_graph_ids", [])
        if not isinstance(active_graph_ids, list) or any(not isinstance(value, str) for value in active_graph_ids):
            raise DocumentLifecycleError("active_graph_ids must be an array of graph IDs")
        for document_id, document in session.get("documents", {}).items():
            path = self.root / document["path"]
            if not path.is_file():
                raise DocumentLifecycleError(f"missing document artifact: {document_id}")
            if _sha256_bytes(path.read_bytes()) != document["sha256"]:
                raise DocumentLifecycleError(f"document checksum mismatch: {document_id}")
        for extraction_id, extraction in session.get("extractions", {}).items():
            path = self.root / extraction["path"]
            if not path.is_file():
                raise DocumentLifecycleError(f"missing extraction artifact: {extraction_id}")
            if _sha256_bytes(path.read_bytes()) != extraction["sha256"]:
                raise DocumentLifecycleError(f"extraction checksum mismatch: {extraction_id}")
        for graph_id, graph_entry in session.get("graphs", {}).items():
            for version, metadata in graph_entry.get("versions", {}).items():
                path = self.root / metadata["path"]
                if not path.is_file():
                    raise DocumentLifecycleError(f"missing graph artifact: {graph_id}:{version}")
                envelope = json.loads(path.read_text(encoding="utf-8"))
                if _sha256_text(envelope["graph"]) != metadata["sha256"]:
                    raise DocumentLifecycleError(f"graph checksum mismatch: {graph_id}:{version}")
        registry = session.get("graph_registry", {})
        if not isinstance(registry, dict):
            raise DocumentLifecycleError("graph_registry must be an object")
        for graph_id in active_graph_ids:
            if graph_id not in session.get("graphs", {}):
                raise DocumentLifecycleError(f"active graph is missing from lifecycle: {graph_id}")
            if graph_id not in registry:
                raise DocumentLifecycleError(f"active graph is not registered: {graph_id}")

    def _enforce_artifact_limit(self, session: dict[str, Any]) -> None:
        count = len(session["extractions"]) + sum(
            len(entry.get("versions", {})) for entry in session["graphs"].values()
        )
        if count > self.max_artifacts_per_session:
            raise DocumentLifecycleError(
                "artifact retention limit reached for this session"
            )

    def _public_session(self, session: Mapping[str, Any]) -> dict[str, Any]:
        public = dict(session)
        public["document_count"] = len(session["documents"])
        public["extraction_count"] = len(session["extractions"])
        public["graph_count"] = len(session["graphs"])
        registry = session.setdefault("graph_registry", {})
        public["graph_registry"] = {
            graph_id: dict(entry)
            for graph_id, entry in registry.items()
        }
        public["active_graphs"] = []
        for graph_id in session.get("active_graph_ids", []):
            entry = registry.get(graph_id)
            if entry is not None:
                public["active_graphs"].append(dict(entry["versions"][entry["active_version"]]))
        public["retention"] = {
            "max_sessions": self.max_sessions,
            "max_documents_per_session": self.max_documents_per_session,
            "max_artifacts_per_session": self.max_artifacts_per_session,
            "max_age_days": self.max_age_days,
        }
        return public


def create_document_session(root: str | Path, **kwargs: Any) -> dict[str, Any]:
    return DocumentLifecycleManager(root).create_session(**kwargs)


def restore_document_session(root: str | Path, session_id: str) -> dict[str, Any]:
    return DocumentLifecycleManager(root).restore_session(session_id)

