"""Run Stage 2 Recall@K and classical IR baselines (VSM-TF-IDF, BM25, VSM-LSI) on real datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import build_all_datasets, load_processed_dataset
from engine.retriever import build_retriever
from eval.metrics import compute_link_metrics, compute_retrieval_recall_at_k


def evaluate_ir_and_retrieval(datasets=("ebt", "easyclinic", "libest"), k_values=(5, 10, 15, 20)):
    results = {"datasets": [], "recall_at_k": [], "ir_baselines": []}

    if (Path("data/raw/TRIAD").exists()):
        manifests = build_all_datasets()
    else:
        manifests = [
            json.loads(Path(f"data/processed/{ds}/manifest.json").read_text(encoding="utf-8"))
            for ds in datasets
        ]
    results["datasets"] = manifests

    for ds in datasets:
        reqs, tests, gold_links = load_processed_dataset(ds)

        # 1. Stage 2 Recall@K evaluation
        for method in ("bm25", "tfidf", "lsi"):
            ret = build_retriever(method)
            for k in k_values:
                if k > len(tests):
                    continue
                shortlists = ret.retrieve_topk(reqs, tests, k=k)
                sl_ids = {rid: [(t.id, s) for t, s in cands] for rid, cands in shortlists.items()}
                rec_info = compute_retrieval_recall_at_k(gold_links, sl_ids)
                results["recall_at_k"].append({
                    "dataset": ds,
                    "retriever": ret.name,
                    "k": k,
                    **rec_info,
                })

            # 2. Classical IR baseline classification metrics:
            # Evaluate both fixed Top-K thresholding and F2-optimal similarity threshold (oracle sweep)
            mat = ret.score_matrix(reqs, tests)
            flat_scores = np.sort(np.unique(mat.ravel()))
            # Sample up to 80 quantile thresholds to find best F1 and best F2 thresholds
            if len(flat_scores) > 80:
                thresholds = np.quantile(flat_scores, np.linspace(0.5, 0.995, 80))
            else:
                thresholds = flat_scores

            best_f2 = None
            for thr in thresholds:
                if thr <= 0.0:
                    continue
                preds = set()
                for i, r in enumerate(reqs):
                    for j, t in enumerate(tests):
                        if mat[i, j] >= thr:
                            preds.add((r.id, t.id))
                m = compute_link_metrics(gold_links, preds)
                if best_f2 is None or m["f2"] > best_f2["f2"]:
                    best_f2 = {"threshold": round(float(thr), 4), **m}

            # Also evaluate Top-K=3 per requirement (standard fixed cutoff IR baseline)
            preds_top3 = set()
            short_top3 = ret.retrieve_topk(reqs, tests, k=3)
            for rid, cands in short_top3.items():
                for t, _ in cands:
                    preds_top3.add((rid, t.id))
            m_top3 = compute_link_metrics(gold_links, preds_top3)

            results["ir_baselines"].append({
                "dataset": ds,
                "method": ret.name,
                "best_f2_threshold": best_f2,
                "fixed_top3": m_top3,
            })

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ir_and_retrieval_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved IR & Retrieval results to {out_path}")
    return results


if __name__ == "__main__":
    res = evaluate_ir_and_retrieval()
    print("\n=== DATASET MANIFESTS ===")
    for d in res["datasets"]:
        print(d)
    print("\n=== STAGE 2 RECALL@K (K=10) ===")
    for r in res["recall_at_k"]:
        if r["k"] == 10:
            print(r)
    print("\n=== CLASSICAL IR BASELINES (ORACLE-F2 THRESHOLD) ===")
    for b in res["ir_baselines"]:
        print(b["dataset"], b["method"], b["best_f2_threshold"])
