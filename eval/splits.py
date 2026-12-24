"""Deterministic, leak-free dataset splits for EBT, EasyClinic, and LibEST."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from data.parsers import load_processed_dataset
from engine.retriever import build_retriever
from engine.schemas import RequirementArtifact, TestArtifact

Pair = Tuple[str, str]

EBT_DEV_COUNT = 12


def split_requirements(
    dataset: str,
    reqs: Sequence[RequirementArtifact],
    split: str = "full",
) -> List[RequirementArtifact]:
    """Return a deterministic requirement slice preventing dev/test overlap."""
    ds = dataset.lower()
    sp = split.lower()
    req_list = list(reqs)

    if sp == "full":
        return req_list

    if ds == "ebt":
        if sp in ("dev", "dev12"):
            return req_list[:EBT_DEV_COUNT]
        if sp in ("heldout", "heldout29", "test"):
            return req_list[EBT_DEV_COUNT:]
        raise ValueError(f"Unsupported EBT split '{split}'. Use dev12, heldout29, or full.")

    cut = max(1, int(round(len(req_list) * 0.3)))
    if sp in ("dev", "dev12"):
        return req_list[:cut]
    if sp in ("heldout", "heldout29", "test"):
        return req_list[cut:]
    raise ValueError(f"Unsupported split '{split}'. Use dev, heldout, or full.")


def load_split_pairs(
    dataset: str,
    split: str = "heldout29",
    retriever_name: str = "bm25",
    top_k: int = 6,
    processed_root: Path = Path("data/processed"),
    use_cached_minilm: bool = True,
) -> Tuple[
    List[RequirementArtifact],
    List[TestArtifact],
    List[Tuple[RequirementArtifact, TestArtifact]],
    Set[Pair],
    Dict[Pair, float],
]:
    """Load requirements, tests, candidate Top-K pairs, active gold links, and retrieval scores."""
    all_reqs, tests, all_gold = load_processed_dataset(dataset, processed_root=processed_root)
    reqs = split_requirements(dataset, all_reqs, split=split)
    active_rids = {r.id for r in reqs}
    gold_links = {(r, t) for (r, t) in all_gold if r in active_rids}

    retriever_scores: Dict[Pair, float] = {}
    tmap = {t.id: t for t in tests}

    if top_k <= 0 or top_k >= len(tests):
        pairs = [(r, t) for r in reqs for t in tests]
        if retriever_name.lower() in ("bm25", "tfidf", "lsi"):
            ret = build_retriever(retriever_name)
            mat = ret.score_matrix(reqs, tests)
            for i, r in enumerate(reqs):
                for j, t in enumerate(tests):
                    retriever_scores[(r.id, t.id)] = float(mat[i, j])
        return reqs, tests, pairs, gold_links, retriever_scores

    cache_path = processed_root / "shortlists_cache.json"
    if use_cached_minilm and retriever_name.lower() == "minilm" and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if dataset in cache and "minilm" in cache[dataset]:
            bm25 = build_retriever("bm25")
            bm_mat = bm25.score_matrix(reqs, tests)
            t_idx = {t.id: j for j, t in enumerate(tests)}
            pairs = []
            for i, r in enumerate(reqs):
                for tid in cache[dataset]["minilm"][r.id][:top_k]:
                    pairs.append((r, tmap[tid]))
                    retriever_scores[(r.id, tid)] = float(bm_mat[i, t_idx[tid]])
            return reqs, tests, pairs, gold_links, retriever_scores

    ret = build_retriever(retriever_name)
    mat = ret.score_matrix(reqs, tests)
    k_eff = min(top_k, len(tests))
    pairs = []
    for i, r in enumerate(reqs):
        top_idx = np.argsort(-mat[i])[:k_eff]
        for j in top_idx:
            t = tests[j]
            pairs.append((r, t))
            retriever_scores[(r.id, t.id)] = float(mat[i, j])
    return reqs, tests, pairs, gold_links, retriever_scores


def verify_disjoint_splits(
    dataset: str, processed_root: Path = Path("data/processed")
) -> Dict[str, object]:
    """Verify dev and heldout requirement splits are strictly disjoint and exhaustive."""
    all_reqs, _, all_gold = load_processed_dataset(dataset, processed_root=processed_root)
    dev_reqs = split_requirements(dataset, all_reqs, split="dev")
    held_reqs = split_requirements(dataset, all_reqs, split="heldout")
    dev_ids = {r.id for r in dev_reqs}
    held_ids = {r.id for r in held_reqs}
    overlap = dev_ids & held_ids
    assert not overlap, f"Requirement leakage detected in {dataset}: {overlap}"
    assert len(dev_ids) + len(held_ids) == len(all_reqs), "Splits do not partition all requirements"
    return {
        "dataset": dataset,
        "total_reqs": len(all_reqs),
        "dev_reqs": len(dev_reqs),
        "heldout_reqs": len(held_reqs),
        "dev_gold_links": sum(1 for r, _ in all_gold if r in dev_ids),
        "heldout_gold_links": sum(1 for r, _ in all_gold if r in held_ids),
        "overlap": len(overlap),
    }
