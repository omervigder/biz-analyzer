"""Shared context artifact store — file-based data passing between agents.

Agents save large datasets (DataFrames, JSON results, scraped content) as artifacts
and pass only the artifact_id + metadata in the LangGraph state. This prevents
context window bloat and enables efficient cross-agent data sharing.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .settings import settings

logger = logging.getLogger(__name__)

# Artifact storage root (inside the mounted state volume)
ARTIFACTS_ROOT = Path(settings.langgraph_state_path).parent / "artifacts"


@dataclass
class ArtifactMetadata:
    """Metadata for a stored artifact."""
    artifact_id: str
    session_id: str
    created_by: str  # Node name that created this artifact
    artifact_type: str  # "dataframe", "json", "text", "model_output"
    description: str
    file_path: str
    row_count: int = 0
    byte_size: int = 0
    schema: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ArtifactMetadata:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class SharedContext:
    """File-based artifact store for inter-agent data sharing.

    Usage:
        ctx = SharedContext(session_id="abc123")
        artifact_id = ctx.save_json(data, created_by="data_engineer", description="Store locations")
        data = ctx.load_json(artifact_id)
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.base_path = ARTIFACTS_ROOT / session_id
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.base_path / "manifest.json"
        self._manifest: dict[str, ArtifactMetadata] = self._load_manifest()

    def _load_manifest(self) -> dict[str, ArtifactMetadata]:
        """Load existing artifact manifest from disk."""
        if self._manifest_path.exists():
            try:
                with open(self._manifest_path) as f:
                    raw = json.load(f)
                return {k: ArtifactMetadata.from_dict(v) for k, v in raw.items()}
            except (json.JSONDecodeError, KeyError):
                return {}
        return {}

    def _save_manifest(self):
        """Persist manifest to disk."""
        raw = {k: v.to_dict() for k, v in self._manifest.items()}
        with open(self._manifest_path, "w") as f:
            json.dump(raw, f, indent=2)

    def save_json(
        self,
        data: Any,
        created_by: str,
        description: str,
        tags: list[str] | None = None,
        schema: dict[str, str] | None = None,
    ) -> str:
        """Save JSON-serializable data as an artifact.

        Returns:
            artifact_id for referencing this data later.
        """
        artifact_id = str(uuid.uuid4())[:12]
        file_name = f"{artifact_id}.json"
        file_path = self.base_path / file_name

        # Serialize
        serialized = json.dumps(data, default=str)
        with open(file_path, "w") as f:
            f.write(serialized)

        # Compute metadata
        byte_size = file_path.stat().st_size
        row_count = len(data) if isinstance(data, (list, dict)) else 1

        metadata = ArtifactMetadata(
            artifact_id=artifact_id,
            session_id=self.session_id,
            created_by=created_by,
            artifact_type="json",
            description=description,
            file_path=str(file_path),
            row_count=row_count,
            byte_size=byte_size,
            schema=schema or {},
            tags=tags or [],
        )

        self._manifest[artifact_id] = metadata
        self._save_manifest()

        logger.info(
            f"[{self.session_id}] Artifact saved: {artifact_id} "
            f"({description}, {byte_size} bytes, {row_count} rows)"
        )
        return artifact_id

    def save_text(
        self,
        text: str,
        created_by: str,
        description: str,
        tags: list[str] | None = None,
    ) -> str:
        """Save raw text as an artifact."""
        artifact_id = str(uuid.uuid4())[:12]
        file_name = f"{artifact_id}.txt"
        file_path = self.base_path / file_name

        with open(file_path, "w") as f:
            f.write(text)

        byte_size = file_path.stat().st_size

        metadata = ArtifactMetadata(
            artifact_id=artifact_id,
            session_id=self.session_id,
            created_by=created_by,
            artifact_type="text",
            description=description,
            file_path=str(file_path),
            row_count=1,
            byte_size=byte_size,
            tags=tags or [],
        )

        self._manifest[artifact_id] = metadata
        self._save_manifest()

        logger.info(f"[{self.session_id}] Text artifact saved: {artifact_id} ({byte_size} bytes)")
        return artifact_id

    def load_json(self, artifact_id: str) -> Any:
        """Load a JSON artifact by ID."""
        metadata = self._manifest.get(artifact_id)
        if not metadata:
            raise KeyError(f"Artifact not found: {artifact_id}")

        file_path = Path(metadata.file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Artifact file missing: {file_path}")

        with open(file_path) as f:
            return json.load(f)

    def load_text(self, artifact_id: str) -> str:
        """Load a text artifact by ID."""
        metadata = self._manifest.get(artifact_id)
        if not metadata:
            raise KeyError(f"Artifact not found: {artifact_id}")

        file_path = Path(metadata.file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Artifact file missing: {file_path}")

        with open(file_path) as f:
            return f.read()

    def get_metadata(self, artifact_id: str) -> ArtifactMetadata | None:
        """Get metadata for an artifact without loading data."""
        return self._manifest.get(artifact_id)

    def list_artifacts(
        self,
        created_by: str | None = None,
        tags: list[str] | None = None,
    ) -> list[ArtifactMetadata]:
        """List artifacts, optionally filtered by creator or tags."""
        results = list(self._manifest.values())

        if created_by:
            results = [a for a in results if a.created_by == created_by]

        if tags:
            results = [
                a for a in results
                if any(t in a.tags for t in tags)
            ]

        return sorted(results, key=lambda a: a.created_at)

    def get_summary(self) -> dict[str, Any]:
        """Get a compact summary of all artifacts (for passing in state)."""
        return {
            "session_id": self.session_id,
            "artifact_count": len(self._manifest),
            "artifacts": [
                {
                    "id": m.artifact_id,
                    "type": m.artifact_type,
                    "created_by": m.created_by,
                    "description": m.description,
                    "row_count": m.row_count,
                    "byte_size": m.byte_size,
                    "tags": m.tags,
                }
                for m in sorted(self._manifest.values(), key=lambda x: x.created_at)
            ],
        }

    def cleanup(self):
        """Remove all artifacts for this session."""
        import shutil
        if self.base_path.exists():
            shutil.rmtree(self.base_path)
        self._manifest.clear()
        logger.info(f"[{self.session_id}] Artifacts cleaned up")
