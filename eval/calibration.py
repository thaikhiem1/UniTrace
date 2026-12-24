"""Confidence calibration, hybrid BM25+confidence gating, and threshold optimization."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset
from engine.retriever import BM25Retriever


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) using equal-width bins in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (np.sum(mask) / len(p)) * abs(acc - conf)
    return round(float(ece), 4)


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.int32)
    if len(p) == 0:
        return 0.0
    return round(float(brier_score_loss(y, p)), 4)


def compute_roc_pr_auc(probs: Sequence[float], labels: Sequence[int]) -> Dict[str, Optional[float]]:
    y = np.asarray(labels, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
    }


def _safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fit_temperature_scaler(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Fit a scalar temperature T > 0 minimizing binary negative log-likelihood."""
    logits = _safe_logit(np.asarray(probs, dtype=np.float64))
    y = np.asarray(labels, dtype=np.float64)

    def nll(temp: float) -> float:
        q = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
    return round(float(res.x), 4)


def apply_temperature_scaler(temp: float, probs: Sequence[float]) -> np.ndarray:
    logits = _safe_logit(np.asarray(probs, dtype=np.float64))
    return _sigmoid(logits / max(temp, 1e-3))


def fit_platt_scaler(features: np.ndarray, labels: Sequence[int]) -> LogisticRegression:
    """Fit regularized logistic regression (Platt scaling) on 1D or multi-feature scores."""
    X = np.asarray(features, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(labels, dtype=np.int32)
    clf = LogisticRegression(solver="lbfgs", max_iter=500)
    clf.fit(X, y)
    return clf


def apply_platt_scaler(clf: LogisticRegression, features: np.ndarray) -> np.ndarray:
    X = np.asarray(features, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return clf.predict_proba(X)[:, 1]


def binary_metrics_at_threshold(
    scores: Sequence[float], labels: Sequence[int], threshold: float
) -> Dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    preds = (s >= threshold).astype(np.int32)
    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    f2 = (5 * p * r / (4 * p + r)) if (4 * p + r) else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "specificity": round(spec, 4),
        "specificity_pct": round(spec * 100.0, 1),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
    }


def tune_threshold_f2(
    scores: Sequence[float], labels: Sequence[int], min_specificity: float = 0.0
) -> Dict[str, float]:
    """Select decision threshold maximizing F2 (optionally subject to min_specificity)."""
    uniq = sorted(set(float(v) for v in scores))
    best = None
    for thr in uniq:
        m = binary_metrics_at_threshold(scores, labels, thr)
        if m["specificity"] < min_specificity:
            continue
        if best is None or (m["f2"], m["specificity"]) > (best["f2"], best["specificity"]):
            best = m
    if best is None and uniq:
        best = binary_metrics_at_threshold(scores, labels, uniq[-1])
    return best or binary_metrics_at_threshold(scores, labels, 0.5)


def evaluate_checkpoint_calibration(
    ckpt_path: Path,
    dataset: str = "ebt",
    processed_root: Path = Path("data/processed"),
) -> Dict[str, object]:
    """Evaluate raw confidence calibration and LORO-CV Platt / Hybrid BM25+confidence calibration."""
    reqs, tests, gold = load_processed_dataset(dataset, processed_root=processed_root)
    bm_mat = BM25Retriever().score_matrix(reqs, tests)
    r_idx = {r.id: i for i, r in enumerate(reqs)}
    t_idx = {t.id: j for j, t in enumerate(tests)}

    rows = [json.loads(l) for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    req_ids: List[str] = []
    labels: List[int] = []
    raw_confs: List[float] = []
    signed_confs: List[float] = []
    bm25_scores: List[float] = []

    for row in rows:
        rec = row.get("record")
        rid, tid = row["requirement_id"], row["test_id"]
        if not (rec and row.get("valid_schema") and row.get("invariant_ok")):
            continue
        if rid not in r_idx or tid not in t_idx:
            continue
        conf = float(rec["confidence_score"])
        link = bool(rec["trace_link"])
        req_ids.append(rid)
        labels.append(1 if (rid, tid) in gold else 0)
        raw_confs.append(conf)
        signed_confs.append(conf if link else 1.0 - conf)
        bm25_scores.append(float(bm_mat[r_idx[rid], t_idx[tid]]))

    y = np.asarray(labels, dtype=np.int32)
    raw_p = np.asarray(raw_confs, dtype=np.float64)
    signed_p = np.asarray(signed_confs, dtype=np.float64)
    bm_arr = np.asarray(bm25_scores, dtype=np.float64)
    req_arr = np.asarray(req_ids)
    uniq_reqs = sorted(set(req_ids))

    # Leave-one-requirement-out CV (zero requirement leakage)
    platt_oof = np.zeros(len(y), dtype=np.float64)
    hybrid_oof = np.zeros(len(y), dtype=np.float64)
    hybrid_feats = np.column_stack([signed_p, bm_arr])
    platt_thr_preds = np.zeros(len(y), dtype=np.int32)
    hybrid_thr_preds = np.zeros(len(y), dtype=np.int32)

    for rid in uniq_reqs:
        te_mask = req_arr == rid
        tr_mask = ~te_mask
        if len(np.unique(y[tr_mask])) < 2:
            platt_oof[te_mask] = float(np.mean(y[tr_mask]))
            hybrid_oof[te_mask] = float(np.mean(y[tr_mask]))
            continue

        clf_p = fit_platt_scaler(signed_p[tr_mask], y[tr_mask])
        tr_p_probs = apply_platt_scaler(clf_p, signed_p[tr_mask])
        te_p_probs = apply_platt_scaler(clf_p, signed_p[te_mask])
        platt_oof[te_mask] = te_p_probs
        thr_p = tune_threshold_f2(tr_p_probs, y[tr_mask])["threshold"]
        platt_thr_preds[te_mask] = (te_p_probs >= thr_p).astype(np.int32)

        clf_h = fit_platt_scaler(hybrid_feats[tr_mask], y[tr_mask])
        tr_h_probs = apply_platt_scaler(clf_h, hybrid_feats[tr_mask])
        te_h_probs = apply_platt_scaler(clf_h, hybrid_feats[te_mask])
        hybrid_oof[te_mask] = te_h_probs
        thr_h = tune_threshold_f2(tr_h_probs, y[tr_mask])["threshold"]
        hybrid_thr_preds[te_mask] = (te_h_probs >= thr_h).astype(np.int32)

    def _metrics_from_binary(preds: np.ndarray) -> Dict[str, float]:
        return binary_metrics_at_threshold(preds.astype(np.float64), y, 0.5)

    return {
        "checkpoint": ckpt_path.name,
        "dataset": dataset,
        "num_pairs": len(y),
        "num_positives": int(np.sum(y)),
        "raw_confidence": {
            "min": round(float(np.min(raw_p)), 4) if len(raw_p) else None,
            "max": round(float(np.max(raw_p)), 4) if len(raw_p) else None,
            "std": round(float(np.std(raw_p)), 4) if len(raw_p) else None,
            "ece": compute_ece(signed_p, y),
            "brier": compute_brier_score(signed_p, y),
            **compute_roc_pr_auc(signed_p, y),
        },
        "platt_loro_cv": {
            "ece": compute_ece(platt_oof, y),
            "brier": compute_brier_score(platt_oof, y),
            **compute_roc_pr_auc(platt_oof, y),
            "oos_f2_tuned": _metrics_from_binary(platt_thr_preds),
        },
        "hybrid_bm25_confidence_loro_cv": {
            "ece": compute_ece(hybrid_oof, y),
            "brier": compute_brier_score(hybrid_oof, y),
            **compute_roc_pr_auc(hybrid_oof, y),
            "oos_f2_tuned": _metrics_from_binary(hybrid_thr_preds),
        },
    }


def main():
    runs_dir = Path("results/llm_runs")
    targets = [
        ("ebt", "unitrace_ebt_qwen2.5_1.5b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl"),
        ("ebt", "unitrace_ebt_qwen2.5_3b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl"),
        ("easyclinic", "unitrace_easyclinic_qwen2.5_1.5b_T1_T4_full_minilm_k8_constrained_s42_ckpt.jsonl"),
        ("libest", "unitrace_libest_qwen2.5_1.5b_T1_T4_full_minilm_k8_constrained_s42_ckpt.jsonl"),
    ]
    report = {"checkpoints": []}
    for ds, fname in targets:
        p = runs_dir / fname
        if p.exists():
            report["checkpoints"].append(evaluate_checkpoint_calibration(p, dataset=ds))

    out_path = Path("results/calibration_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
