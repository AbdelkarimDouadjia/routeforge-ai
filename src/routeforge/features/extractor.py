"""Leak-free pre-decision query representation for fast CPU routing (<1ms/query).

Strictly computes features ONLY from raw prompt text available BEFORE calling any LLM.
Never touches task_name, metric, ground_truth, response, output_tokens, or performance.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, List, Optional, Sequence
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

_CODE_RE = re.compile(r"\b(def |class |import |return |assert |function |public static|SELECT |```)", re.IGNORECASE)
_MATH_RE = re.compile(r"(\\frac|\\sqrt|\\sum|\\int|calculate|solve|equation|triangle|angle|probability|radius|\$[^$]+\$)", re.IGNORECASE)
_MCQ_RE = re.compile(r"(\([A-E]\)|\b[A-E]\.\s|Choices:|Options:|True or False)", re.IGNORECASE)
_DIALOGUE_RE = re.compile(r"(User:|Assistant:|Speaker|conversation|dialogue|Session \d|DATE:|\[\d{4}-\d{2})", re.IGNORECASE)
_TS_RE = re.compile(r"(\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){4,}\s*\]|time series|timestamp|forecast|anomaly)", re.IGNORECASE)


def extract_structural_features(text: str) -> np.ndarray:
    """Compute 12 deterministic pre-decision lexical/structural features from raw query text."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    n_chars = len(text)
    words = text.split()
    n_words = len(words)
    approx_tokens = n_chars / 4.0
    n_lines = text.count("\n") + 1
    n_digits = sum(c.isdigit() for c in text)
    n_upper = sum(c.isupper() for c in text)
    n_symbols = sum(c in "{}[]()=+-*/<>^\\|`~@#%" for c in text)

    denom = max(n_chars, 1)
    return np.array(
        [
            math.log1p(n_chars),
            math.log1p(n_words),
            math.log1p(approx_tokens),
            n_lines / max(n_words, 1),
            n_digits / denom,
            n_upper / denom,
            n_symbols / denom,
            float(bool(_CODE_RE.search(text))),
            float(bool(_MATH_RE.search(text))),
            float(bool(_MCQ_RE.search(text))),
            float(bool(_DIALOGUE_RE.search(text))),
            float(bool(_TS_RE.search(text))),
        ],
        dtype=np.float64,
    )


STRUCTURAL_FEATURE_NAMES = [
    "log_chars",
    "log_words",
    "log_approx_tokens",
    "lines_per_word",
    "digit_ratio",
    "upper_ratio",
    "symbol_ratio",
    "has_code_signal",
    "has_math_signal",
    "has_mcq_signal",
    "has_dialogue_signal",
    "has_timeseries_signal",
]


class PreDecisionFeaturizer:
    """Fast CPU-native featurizer fit exclusively on warm_train query texts.

    Output vector layout (dim = n_svd + 12 + 1):
      [L2-normalized SVD(TF-IDF)(n_svd), standardized structural(12), bias(1.0)]
    """

    def __init__(
        self,
        n_svd: int = 48,
        max_features: int = 8000,
        random_state: int = 42,
    ) -> None:
        self.n_svd = n_svd
        self.max_features = max_features
        self.random_state = random_state
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b|[{}()\[\]=+\-*/<>]",
        )
        self.svd = TruncatedSVD(n_components=n_svd, random_state=random_state)
        self.struct_scaler = StandardScaler()
        self._fitted = False

    @property
    def dim(self) -> int:
        return self.n_svd + len(STRUCTURAL_FEATURE_NAMES) + 1

    def fit(self, queries: Sequence[str]) -> "PreDecisionFeaturizer":
        texts = [q if isinstance(q, str) else str(q) for q in queries]
        X_tfidf = self.tfidf.fit_transform(texts)
        eff_comp = min(self.n_svd, max(1, min(X_tfidf.shape) - 1))
        if eff_comp != self.n_svd:
            self.n_svd = eff_comp
            self.svd = TruncatedSVD(n_components=eff_comp, random_state=self.random_state)
        self.svd.fit(X_tfidf)
        struct = np.vstack([extract_structural_features(t) for t in texts])
        self.struct_scaler.fit(struct)
        self._fitted = True
        return self

    def transform(self, queries: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("PreDecisionFeaturizer must be fit on warm_train before transform.")
        texts = [q if isinstance(q, str) else str(q) for q in queries]
        X_tfidf = self.tfidf.transform(texts)
        Z = self.svd.transform(X_tfidf).astype(np.float64)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        Z = np.where(norms > 1e-12, Z / np.maximum(norms, 1e-12), 0.0)

        struct_raw = np.vstack([extract_structural_features(t) for t in texts])
        struct = self.struct_scaler.transform(struct_raw)
        # Clip extreme OOD structural z-scores to prevent numerical instability while preserving OOD distance
        struct = np.clip(struct, -6.0, 6.0) / 3.0

        bias = np.ones((len(texts), 1), dtype=np.float64)
        return np.hstack([Z, struct, bias])

    def transform_one(self, query: str) -> np.ndarray:
        return self.transform([query])[0]

    def fit_transform(self, queries: Sequence[str]) -> np.ndarray:
        self.fit(queries)
        return self.transform(queries)

    def explain_structural(self, query: str) -> dict:
        vals = extract_structural_features(query)
        return {name: round(float(v), 4) for name, v in zip(STRUCTURAL_FEATURE_NAMES, vals)}
