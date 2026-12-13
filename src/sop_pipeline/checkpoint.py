"""Atomic JSON checkpointing, hash lineage, and stale-checkpoint detection."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from sop_pipeline.config import PROMPT_VERSION, SCHEMA_VERSION
from sop_pipeline.models import ChapterCheckpoint, ChapterLifecycleState, RunState


def compute_chapter_input_hash(
    chapter_id: str,
    static_manifest_hash: str,
    rag_corpus_hash: str,
    prompt_version: str = PROMPT_VERSION,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute SHA-256 lineage hash for one chapter's inputs."""
    payload = json.dumps(
        {
            "chapter_id": chapter_id,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
            "static_manifest_hash": static_manifest_hash,
            "rag_corpus_hash": rag_corpus_hash,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_checkpoint_fresh(cp: ChapterCheckpoint, expected_input_hash: str) -> bool:
    """Return True if checkpoint exists, completed generation/static load, and matches current hashes."""
    if cp.lifecycle_state not in {ChapterLifecycleState.ACCEPTED, ChapterLifecycleState.STATIC}:
        return False
    return cp.input_hash == expected_input_hash and cp.chapter_content is not None


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


class CheckpointStore:
    """Manages per-run state and per-chapter checkpoint files."""

    def __init__(self, output_dir: Path, run_id: str) -> None:
        self.run_dir = output_dir / run_id
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.artifacts_dir = self.run_dir / "artifacts"
        self.state_path = self.run_dir / "run_state.json"

    def save_run_state(self, state: RunState) -> None:
        atomic_write_text(self.state_path, state.model_dump_json(indent=2))
        for cid, cp in state.chapters.items():
            atomic_write_text(self.checkpoints_dir / f"{cid}.json", cp.model_dump_json(indent=2))

    def load_run_state(self) -> RunState:
        if not self.state_path.exists():
            raise FileNotFoundError(f"No run_state.json found at {self.state_path}")
        return RunState.model_validate_json(self.state_path.read_text(encoding="utf-8"))
