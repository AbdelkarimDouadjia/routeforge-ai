"""Reproducible downloader & SHA256 verifier for withmartian/routerbench (0-shot)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/withmartian/routerbench/resolve/main"  # recorded manifest source, unchanged
# Immutable upstream commit whose files match every manifest SHA-256 (checked 2026-12-12).
REVISION = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
DOWNLOAD_BASE = f"https://huggingface.co/datasets/withmartian/routerbench/resolve/{REVISION}"
FILES = ["routerbench_0shot.pkl"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_routerbench(root: Path = Path("data/routerbench"), strict_manifest: bool = False) -> None:
    manifest_path = root / "manifest.json"
    if strict_manifest and not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"] if manifest_path.exists() else {}
    manifest = {"dataset": "withmartian/routerbench", "source": BASE, "files": {}}

    if strict_manifest and set(expected) != set(FILES):
        raise ValueError("RouterBench manifest does not match required files")
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            tmp = dst.with_suffix(".pkl.part")
            for attempt in range(1, 4):
                try:
                    req = urllib.request.Request(f"{DOWNLOAD_BASE}/{rel}", headers={"User-Agent": "RouteForge-AI/0.3"})
                    with urllib.request.urlopen(req, timeout=120.0) as resp, tmp.open("wb") as out:
                        while True:
                            buf = resp.read(1 << 20)
                            if not buf:
                                break
                            out.write(buf)
                    tmp.replace(dst)
                    break
                except Exception as exc:
                    tmp.unlink(missing_ok=True)
                    if attempt == 3:
                        raise RuntimeError(f"Failed downloading {rel}: {exc}") from exc
                    time.sleep(2.0 ** attempt)
        h = _sha256_file(dst)
        if rel in expected and expected[rel]["sha256"] != h:
            raise ValueError(f"Checksum mismatch for {rel}: expected {expected[rel]['sha256']}, got {h}")
        manifest["files"][rel] = {"bytes": dst.stat().st_size, "sha256": h}

    if not strict_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified RouterBench in {root}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/routerbench"))
    p.add_argument("--strict-manifest", action="store_true")
    a = p.parse_args()
    download_routerbench(a.root, strict_manifest=a.strict_manifest)
