"""Run directories are write-once. Hash actual imported project code, even when dirty."""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [Path(sys.argv[0]).resolve().relative_to(Path.cwd()), Path("scripts/m2_provenance.py"),
             Path("scripts/phase3_baselines.py"), *Path("src/routeforge").rglob("*.py"),
             *Path("data").glob("*/manifest.json")]
    return {p.as_posix(): digest(p) for p in sorted(files)
            if not any(d in p.parts for d in ("api", "inference", "storage"))}


def start(directory, config):
    directory = Path(directory)
    source = sources()
    meta = dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                utc=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
                cpu=platform.processor(), python=platform.python_version(), command=sys.argv,
                dependencies={p: version(p) for p in ("scipy","numpy","pandas","lightgbm","scikit-learn","pyarrow")},
                hashes=source, config=config, config_sha256=hashlib.sha256(
                    json.dumps(config, sort_keys=True).encode()).hexdigest())
    directory.mkdir(parents=True, exist_ok=False)
    (directory/"manifest.json").write_text(json.dumps(meta, indent=2))
    def finish(result):
        if sources() != source:
            raise RuntimeError("Source changed during run")
        encoded = json.dumps(result, indent=2, allow_nan=False)
        with (directory/"result.json").open("x") as f:
            f.write(encoded)
    return finish
