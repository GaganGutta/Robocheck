"""Download LeRobot datasets from the Hugging Face Hub and record their revisions."""

from __future__ import annotations

import json
from pathlib import Path

from robocheck.config import DatasetSpec


def local_root(data_root: Path, repo_id: str) -> Path:
    return data_root / repo_id


def download(spec: DatasetSpec, data_root: Path) -> dict[str, str]:
    """Snapshot every repo in `spec` and return {repo_id: commit sha}."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    revisions: dict[str, str] = {}
    for repo in spec.repos:
        sha = api.dataset_info(repo).sha or "unknown"
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            revision=sha,
            local_dir=local_root(data_root, repo),
        )
        revisions[repo] = sha
        print(f"downloaded {repo} @ {sha[:10]}", flush=True)
    path = data_root / "revisions.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing.update(revisions)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=1, sort_keys=True), encoding="utf-8")
    return revisions


def read_revisions(data_root: Path) -> dict[str, str]:
    path = data_root / "revisions.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
