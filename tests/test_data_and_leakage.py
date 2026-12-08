"""Dataset integrity, SHA256 manifest, and strict anti-leakage tests."""

from pathlib import Path
import numpy as np
import pytest

from routeforge.data.xroutebench import load_xroutebench, verify_manifest
from routeforge.features.extractor import PreDecisionFeaturizer

DATA_ROOT = Path("data/xroutebench")


@pytest.mark.skipif(not (DATA_ROOT / "manifest.json").exists(), reason="xRouteBench not downloaded")
def test_manifest_sha256_integrity():
    report = verify_manifest(DATA_ROOT)
    assert report["valid"] is True
    assert report["verified_files"] == report["total_files"]
    assert report["mismatches"] == []


@pytest.mark.skipif(not (DATA_ROOT / "manifest.json").exists(), reason="xRouteBench not downloaded")
def test_zero_cross_split_leakage():
    bundle = load_xroutebench(DATA_ROOT, split_seed=42)
    for k, v in bundle.leakage_audit.items():
        if k.startswith("warm_train_exact"):
            assert v == 2  # Known exact duplicate count in llmrouter_generic/train
        else:
            assert v == 0, f"Leakage detected in {k}: {v}"
    assert bundle.warm_train.n_queries > 3500
    assert bundle.warm_val.n_queries > 850
    assert bundle.frozen_test.n_queries == 3432


def test_predecision_featurizer_uses_only_query_text():
    """Verify featurizer is pure function of query text and deterministic."""
    f1 = PreDecisionFeaturizer(n_svd=8, max_features=200, random_state=42)
    corpus = [
        "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
        "Solve x^2 - 5x + 6 = 0 for all real x.",
        "What is the boiling point of water at sea level?",
        "User: Hi! Assistant: Hello! Session 1 dialogue memory check.",
        "Forecast the next value in time series [1.2, 1.5, 1.8, 2.1, 2.4].",
    ] * 4
    X1 = f1.fit_transform(corpus)
    X2 = f1.transform(corpus)
    assert X1.shape == (len(corpus), f1.dim)
    assert np.allclose(X1, X2)
    assert np.all(np.isfinite(X1))
    # Bias column is always 1.0
    assert np.allclose(X1[:, -1], 1.0)
