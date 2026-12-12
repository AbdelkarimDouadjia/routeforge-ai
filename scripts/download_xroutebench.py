"""Reproducible downloader & SHA256 verifier for ulab-ai/xRouteBench Parquet files.

Usage:
  python scripts/download_xroutebench.py                   # download & verify (updates manifest if absent)
  python scripts/download_xroutebench.py --strict-manifest # CI mode: require manifest.json & verify exact SHA256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/main"  # recorded manifest source, unchanged
# Immutable upstream commit whose files match every manifest SHA-256 (checked 2026-12-12).
REVISION = "ea4b6e1b29d9a734f55f0a637baf326bad6aa681"
DOWNLOAD_BASE = f"https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/{REVISION}"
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_retry(url: str, dst: Path, retries: int = 4, timeout: float = 60.0) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RouteForge-AI/0.3"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
            tmp.replace(dst)
            return
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                sleep_s = 2.0 ** (attempt - 1)
                print(f"Retry {attempt}/{retries} for {url} after error: {exc} (sleeping {sleep_s:.1f}s)")
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def download_all(root: Path = Path("data/xroutebench"), strict_manifest: bool = False) -> None:
    manifest_path = root / "manifest.json"
    if strict_manifest and not manifest_path.exists():
        raise FileNotFoundError(f"--strict-manifest requires existing {manifest_path}")

    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"] if manifest_path.exists() else {}
    manifest = {"dataset": "ulab-ai/xRouteBench", "source": BASE, "files": {}}

    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        need_download = not dst.exists()
        if not need_download and rel in expected:
            if _sha256_file(dst) != expected[rel]["sha256"]:
                print(f"Existing {rel} failed checksum; re-downloading...")
                need_download = True
        if need_download:
            print(f"Downloading {rel}...")
            _download_with_retry(f"{DOWNLOAD_BASE}/{rel}", dst)
        h = _sha256_file(dst)
        if rel in expected and expected[rel]["sha256"] != h:
            dst.unlink(missing_ok=True)
            raise ValueError(f"Checksum mismatch for {rel}: expected {expected[rel]['sha256']}, got {h}")
        if strict_manifest and rel not in expected:
            raise ValueError(f"File {rel} missing from manifest {manifest_path}")
        manifest["files"][rel] = {"bytes": dst.stat().st_size, "sha256": h}

    if not strict_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified {len(FILES)} xRouteBench files in {root} (strict_manifest={strict_manifest})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and SHA256-verify ulab-ai/xRouteBench.")
    parser.add_argument("--root", type=Path, default=Path("data/xroutebench"))
    parser.add_argument("--strict-manifest", action="store_true")
    args = parser.parse_args()
    download_all(root=args.root, strict_manifest=args.strict_manifest)


if __name__ == "__main__":
    main()
