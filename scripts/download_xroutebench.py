"""Reproducible downloader & SHA256 verifier for ulab-ai/xRouteBench Parquet files."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/main"
FILES = [
    "README.md",
    "llm_candidates/train.parquet",
    "llmrouter_generic/train.parquet",
    "llmrouter_generic/test.parquet",
    "memory_locomo/train.parquet",
    "memory_locomo/test.parquet",
    "memory_longmemeval/train.parquet",
    "memory_longmemeval/test.parquet",
    "timeseries/train.parquet",
    "timeseries/test.parquet",
    "multimodal_mathvista/train.parquet",
    "multimodal_mathvista/test.parquet",
    "multimodal_geometry3k/train.parquet",
    "multimodal_geometry3k/test.parquet",
]


def download_all(root: Path = Path("data/xroutebench")) -> None:
    manifest_path = root / "manifest.json"
    expected = json.loads(manifest_path.read_text())["files"] if manifest_path.exists() else {}
    manifest = {"dataset": "ulab-ai/xRouteBench", "source": BASE, "files": {}}
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            print(f"Downloading {rel}...")
            urllib.request.urlretrieve(f"{BASE}/{rel}", dst)
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        if rel in expected and expected[rel]["sha256"] != h:
            raise ValueError(f"Checksum mismatch for {rel}: expected {expected[rel]['sha256']}, got {h}")
        manifest["files"][rel] = {"bytes": dst.stat().st_size, "sha256": h}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Verified {len(FILES)} xRouteBench files in {root}")


if __name__ == "__main__":
    download_all()
