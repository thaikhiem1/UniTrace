"""Stage 2 semantic/lexical candidate pre-filtering and classical IR baselines."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from engine.schemas import RequirementArtifact, TestArtifact


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer splitting camelCase/snake_case."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    spaced = spaced.replace("_", " ")
    return [t.lower() for t in _TOKEN_RE.findall(spaced) if len(t) > 1]


class BaseRetriever:
    name: str = "base"

    def score_matrix(
        self, reqs: Sequence[RequirementArtifact], tests: Sequence[TestArtifact]
    ) -> np.ndarray:
        """Return (len(reqs), len(tests)) matrix of similarity scores."""
        raise NotImplementedError

    def retrieve_topk(
        self,
        reqs: Sequence[RequirementArtifact],
        tests: Sequence[TestArtifact],
        k: int = 10,
    ) -> Dict[str, List[Tuple[TestArtifact, float]]]:
        """Shortlist top-K candidate tests per requirement."""
        mat = self.score_matrix(reqs, tests)
        k_eff = min(k, len(tests)) if k > 0 else len(tests)
        out: Dict[str, List[Tuple[TestArtifact, float]]] = {}
        for i, req in enumerate(reqs):
            row = mat[i]
            top_idx = np.argsort(-row)[:k_eff]
            out[req.id] = [(tests[j], float(row[j])) for j in top_idx]
        return out


class BM25Retriever(BaseRetriever):
    name = "BM25"

    def score_matrix(
        self, reqs: Sequence[RequirementArtifact], tests: Sequence[TestArtifact]
    ) -> np.ndarray:
        corpus = [tokenize(t.full_text()) for t in tests]
        bm25 = BM25Okapi(corpus)
        mat = np.zeros((len(reqs), len(tests)), dtype=np.float64)
        for i, req in enumerate(reqs):
            q = tokenize(req.full_text())
            mat[i] = bm25.get_scores(q)
        return mat


class TfidfRetriever(BaseRetriever):
    name = "VSM-TF-IDF"

    def score_matrix(
        self, reqs: Sequence[RequirementArtifact], tests: Sequence[TestArtifact]
    ) -> np.ndarray:
        docs = [r.full_text() for r in reqs] + [t.full_text() for t in tests]
        vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        X = vec.fit_transform(docs)
        R = X[: len(reqs)]
        T = X[len(reqs) :]
        return cosine_similarity(R, T)


class LSIRetriever(BaseRetriever):
    name = "VSM-LSI"

    def __init__(self, n_components: int = 50):
        self.n_components = n_components

    def score_matrix(
        self, reqs: Sequence[RequirementArtifact], tests: Sequence[TestArtifact]
    ) -> np.ndarray:
        docs = [r.full_text() for r in reqs] + [t.full_text() for t in tests]
        vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        X = vec.fit_transform(docs)
        max_comp = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(n_components=max_comp, random_state=42)
        Z = svd.fit_transform(X)
        R = Z[: len(reqs)]
        T = Z[len(reqs) :]
        return cosine_similarity(R, T)


class DenseMiniLMRetriever(BaseRetriever):
    name = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def score_matrix(
        self, reqs: Sequence[RequirementArtifact], tests: Sequence[TestArtifact]
    ) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        r_emb = self._model.encode([r.full_text() for r in reqs], normalize_embeddings=True, show_progress_bar=False)
        t_emb = self._model.encode([t.full_text() for t in tests], normalize_embeddings=True, show_progress_bar=False)
        return np.matmul(r_emb, t_emb.T)


def build_retriever(method: str) -> BaseRetriever:
    m = method.lower()
    if m == "bm25":
        return BM25Retriever()
    if m in ("tfidf", "tf-idf", "vsm-tf-idf"):
        return TfidfRetriever()
    if m in ("lsi", "vsm-lsi"):
        return LSIRetriever()
    if m in ("minilm", "all-minilm-l6-v2", "dense"):
        return DenseMiniLMRetriever()
    raise ValueError(f"Unsupported retriever method: {method}")
