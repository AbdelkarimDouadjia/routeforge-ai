"""Run in a separate Python process. No checkout mutations or heavyweight imports."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
import sklearn
import yaml

REV = "f026119a18376596ea7254c20493ab5987ed0953"
PATCH = Path("docs/contribution/llmrouter_issue210_m3.patch")
FILES = ("models/meta_router.py", "models/base_trainer.py", "models/knnrouter/README.md",
         "models/knnrouter/router.py", "models/knnrouter/trainer.py", "models/knnrouter/__init__.py",
         "utils/dataframe_utils.py", "utils/data_loader.py", "utils/model_loader.py", "data/data_loader.py")


def load(root, name):
    package = root.joinpath(*name.split("."))
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py" if package.is_dir() else package.with_suffix(".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def unused(*args, **kwargs):
    raise AssertionError("Unexpected inference dependency")


def isolate(root):
    for name in ("torch", "torch.nn", "llmrouter", "llmrouter.utils", "llmrouter.models", "llmrouter.data"):
        sys.modules[name] = ModuleType(name)
    torch = sys.modules["torch"]
    torch.nn = sys.modules["torch.nn"]
    torch.nn.Module = type("Module", (), {})
    torch.nn.Identity = torch.nn.Module
    torch.optim = SimpleNamespace(Optimizer=object)
    torch.Tensor = type("Tensor", (), {})
    utils = sys.modules["llmrouter.utils"]
    for file, exports in (("data_loader", ("load_csv", "load_jsonl", "jsonl_to_csv", "load_pt")),
                          ("model_loader", ("save_model", "load_model"))):
        module = load(root, "llmrouter.utils." + file)
        for obj in exports:
            setattr(utils, obj, getattr(module, obj))
    for obj in ("get_longformer_embedding", "call_api", "generate_task_query", "calculate_task_performance"):
        setattr(utils, obj, unused)
    sys.modules["llmrouter.data"].DataLoader = load(root, "llmrouter.data.data_loader").DataLoader
    load(root, "llmrouter.models.meta_router")
    load(root, "llmrouter.models.base_trainer")
    helper = load(root, "llmrouter.utils.dataframe_utils")
    load(root, "llmrouter.models.knnrouter")
    return helper.knn_training_rows


def sensitivity(pick):
    from routeforge.data.xroutebench import verify_manifest
    data = Path("data/xroutebench")
    if not verify_manifest(data)["valid"]:
        raise ValueError("Manifest mismatch")
    report = {}
    for split in ("train", "test"):
        d = pd.read_parquet(data / "llmrouter_generic" / (split + ".parquet"),
                            columns=["query", "model_name", "performance", "embedding_id"])
        top = d.performance.eq(d.groupby("query").performance.transform("max"))
        old = d.loc[d.groupby("query").performance.idxmax()].reset_index(drop=True)
        pd.testing.assert_frame_equal(pick(d), old)
        back = pick(d.iloc[::-1])
        pd.testing.assert_series_equal(old["query"], back["query"])
        # These files have no tariff. Exercise the opt-in rule with deliberate
        # cost ties. Compare labels, not row identity or measured expenditure.
        priced = d.assign(cost=pd.factorize(d.model_name, sort=True)[0] % 3)
        chosen = pick(priced, "cheapest")
        reverse = pick(priced.iloc[::-1], "cheapest")
        pd.testing.assert_frame_equal(chosen[["query", "model_name", "performance"]],
                                     reverse[["query", "model_name", "performance"]])
        pd.testing.assert_series_equal(chosen.performance, old.performance)
        reference = (priced.loc[top].sort_values(["query", "cost", "model_name"])
                     .drop_duplicates("query").reset_index(drop=True))
        pd.testing.assert_series_equal(chosen.model_name, reference.model_name)
        report[split] = dict(groups=len(old), ties=int(top.groupby(d["query"]).sum().gt(1).sum()),
                             changed_on_reverse=int(old.model_name.ne(back.model_name).sum()),
                             synthetic_price_label_changes=int(chosen.model_name.ne(reverse.model_name).sum()),
                             multiple_embedding_ids=int(d.groupby("query").embedding_id.nunique().gt(1).sum()))
    return report


def check(checkout, root):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args])
    if git("rev-parse", "HEAD").decode().strip() != REV:
        raise ValueError("Expected pinned checkout")
    for rel in FILES:
        path = root / "llmrouter" / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(git("show", REV + ":llmrouter/" + rel))
    patch = PATCH.read_bytes().replace(b"\r\n", b"\n")
    for options in (["--check"], []):
        subprocess.run(["git", "apply", "--no-index", *options, "-"], input=patch, cwd=root, check=True)
    pick = isolate(root)
    if pytest.main(["-q", "-p", "no:cacheprovider", str(root / "tests")]):
        raise RuntimeError("Integration failure")
    print(json.dumps(dict(revision=REV, patch_sha256=hashlib.sha256(patch).hexdigest(),
                          python=sys.version.split()[0], pandas=pd.__version__, sklearn=sklearn.__version__,
                          pyyaml=yaml.__version__, pytest=pytest.__version__, sensitivity=sensitivity(pick)), indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1], Path(tmp))
