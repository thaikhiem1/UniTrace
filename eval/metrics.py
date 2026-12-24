"""Evaluation metrics and statistical significance tests for UniTrace."""

from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

Pair = Tuple[str, str]


def compute_link_metrics(
    gold_links: Set[Pair],
    predicted_links: Set[Pair],
) -> Dict[str, float]:
    """Compute Precision, Recall, F1, F2, and Missed-Link Rate (MLR)."""
    tp = len(gold_links & predicted_links)
    fp = len(predicted_links - gold_links)
    fn = len(gold_links - predicted_links)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f2 = (5 * precision * recall / (4 * precision + recall)) if (4 * precision + recall) > 0 else 0.0
    mlr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "mlr": round(mlr, 4),
    }


def compute_retrieval_recall_at_k(
    gold_links: Set[Pair],
    shortlists: Dict[str, List[Tuple[str, float]]],
) -> Dict[str, float]:
    """Compute Stage 2 Recall@K over all gold links in the dataset."""
    if not gold_links:
        return {"recall_at_k": 0.0, "covered_gold": 0, "total_gold": 0}
    retrieved: Set[Pair] = set()
    for req_id, cands in shortlists.items():
        for test_id, _ in cands:
            retrieved.add((req_id, test_id))
    covered = len(gold_links & retrieved)
    return {
        "recall_at_k": round(covered / len(gold_links), 4),
        "covered_gold": covered,
        "total_gold": len(gold_links),
    }


def compute_head_agreement(pairs: Iterable[Tuple[bool, str]]) -> float:
    """Eq. (3): fraction of pairs satisfying (L=True & C!=NONE) or (L=False & C==NONE)."""
    items = list(pairs)
    if not items:
        return 0.0
    agree = sum(
        1 for link, cov in items if (link and cov != "NONE") or ((not link) and cov == "NONE")
    )
    return round(agree / len(items), 4)


def compute_operational_metrics(
    first_attempt_flags: List[bool],
    total_cost_usd: float,
    latencies_ms: List[float],
) -> Dict[str, float]:
    """Compute FASR, Cost_1k, Cost_eff = Cost_1k / FASR, and average latency."""
    n = len(first_attempt_flags)
    if n == 0:
        return {"fasr": 0.0, "cost_1k": 0.0, "cost_eff": 0.0, "avg_latency_ms": 0.0}
    fasr = sum(1 for x in first_attempt_flags if x) / n
    cost_1k = (total_cost_usd / n) * 1000.0
    cost_eff = (cost_1k / fasr) if fasr > 0 else float("inf")
    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "fasr": round(fasr, 4),
        "cost_1k": round(cost_1k, 4),
        "cost_eff": round(cost_eff, 4) if cost_eff != float("inf") else float("inf"),
        "avg_latency_ms": round(avg_lat, 2),
    }


def compute_coverage_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    """Macro-F1, Weighted-F1, and exact accuracy for FULL/PARTIAL/NONE."""
    labels = ["FULL", "PARTIAL", "NONE"]
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true) if y_true else 0.0
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
    }


def mcnemar_exact_p(gold: List[bool], pred_a: List[bool], pred_b: List[bool]) -> float:
    """Two-sided exact McNemar p-value comparing binary correctness of A vs B."""
    b_count = sum(1 for g, a, b in zip(gold, pred_a, pred_b) if (a == g) and (b != g))
    c_count = sum(1 for g, a, b in zip(gold, pred_a, pred_b) if (a != g) and (b == g))
    n = b_count + c_count
    if n == 0:
        return 1.0
    return float(binomtest(min(b_count, c_count), n=n, p=0.5).pvalue)


def wilcoxon_paired_p(scores_a: List[float], scores_b: List[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value across per-requirement F2 scores."""
    diff = np.array(scores_a) - np.array(scores_b)
    if np.allclose(diff, 0.0):
        return 1.0
    _, p = wilcoxon(scores_a, scores_b)
    return float(p)


def inter_rater_kappa(labels_a: List[str], labels_b: List[str]) -> float:
    return round(float(cohen_kappa_score(labels_a, labels_b)), 4)
