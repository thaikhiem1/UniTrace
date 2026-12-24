"""Human-Annotated Coverage Ground Truth scorer & LLM evaluation helper."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_coverage_metrics, inter_rater_kappa

VALID_VERDICTS = ("FULL", "PARTIAL", "NONE")


def load_coverage_annotations(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _norm_verdict(raw: Optional[str]) -> str:
    return (raw or "").strip().upper()


def audit_inter_rater(rows: List[Dict[str, str]]) -> Dict[str, object]:
    """Compute inter-annotator agreement (percent + Cohen's kappa) and list disagreements."""
    both_a1: List[str] = []
    both_a2: List[str] = []
    disagreements: List[Dict[str, str]] = []
    missing_a1 = 0
    missing_a2 = 0
    missing_adj = 0

    for row in rows:
        a1 = _norm_verdict(row.get("annotator_1_verdict"))
        a2 = _norm_verdict(row.get("annotator_2_verdict"))
        adj = _norm_verdict(row.get("adjudicated_verdict"))
        if a1 not in VALID_VERDICTS:
            missing_a1 += 1
        if a2 not in VALID_VERDICTS:
            missing_a2 += 1
        if adj not in VALID_VERDICTS:
            missing_adj += 1
        if a1 in VALID_VERDICTS and a2 in VALID_VERDICTS:
            both_a1.append(a1)
            both_a2.append(a2)
            if a1 != a2:
                disagreements.append({
                    "requirement_id": row["requirement_id"],
                    "test_id": row["test_id"],
                    "annotator_1": a1,
                    "annotator_2": a2,
                    "adjudicated": adj or "PENDING",
                })

    exact_agree = sum(1 for x, y in zip(both_a1, both_a2) if x == y)
    pct_agree = round(exact_agree / len(both_a1), 4) if both_a1 else 0.0
    if both_a1 and len(set(both_a1) | set(both_a2)) > 1:
        kappa = inter_rater_kappa(both_a1, both_a2)
    elif both_a1 and exact_agree == len(both_a1):
        kappa = 1.0
    else:
        kappa = 0.0

    return {
        "total_rows": len(rows),
        "annotated_by_both": len(both_a1),
        "missing_annotator_1": missing_a1,
        "missing_annotator_2": missing_a2,
        "missing_adjudicated": missing_adj,
        "raw_agreement": pct_agree,
        "cohens_kappa": kappa,
        "disagreements": disagreements,
    }


def _confusion_matrix(y_true: List[str], y_pred: List[str]) -> Dict[str, Dict[str, int]]:
    mat = {t: {p: 0 for p in VALID_VERDICTS} for t in VALID_VERDICTS}
    for t, p in zip(y_true, y_pred):
        if t in mat and p in mat[t]:
            mat[t][p] += 1
    return mat


def score_checkpoint_coverage(
    rows: List[Dict[str, str]],
    ckpt_path: Path,
) -> Dict[str, object]:
    """Compare LLM predicted coverage verdicts against human adjudicated_verdict."""
    gold_map: Dict[Tuple[str, str], str] = {}
    for r in rows:
        adj = _norm_verdict(r.get("adjudicated_verdict"))
        if adj in VALID_VERDICTS:
            gold_map[(r["requirement_id"], r["test_id"])] = adj

    pred_map: Dict[Tuple[str, str], str] = {}
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        key = (obj["requirement_id"], obj["test_id"])
        rec = obj.get("record")
        if rec and obj.get("valid_schema") and obj.get("invariant_ok"):
            pred_map[key] = _norm_verdict(str(rec["coverage_verdict"]).split(".")[-1])
        elif "coverage_verdict" in obj and obj["coverage_verdict"]:
            pred_map[key] = _norm_verdict(str(obj["coverage_verdict"]))

    common = sorted(set(gold_map.keys()) & set(pred_map.keys()))
    y_true = [gold_map[k] for k in common]
    y_pred = [pred_map[k] for k in common]

    return {
        "checkpoint": ckpt_path.name,
        "evaluated_gold_pairs": len(common),
        "gold_distribution": dict(Counter(y_true)),
        "pred_distribution": dict(Counter(y_pred)),
        "metrics": compute_coverage_metrics(y_true, y_pred) if common else {},
        "confusion_matrix": _confusion_matrix(y_true, y_pred) if common else {},
    }


def main():
    parser = argparse.ArgumentParser(description="Score human coverage annotations and LLM agreement.")
    parser.add_argument("--csv", default="data/processed/ebt_coverage_ground_truth.csv")
    parser.add_argument("--runs-dir", default="results/llm_runs")
    parser.add_argument("--out", default="results/coverage_ground_truth_eval.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    rows = load_coverage_annotations(csv_path)
    iaa = audit_inter_rater(rows)

    runs_dir = Path(args.runs_dir)
    llm_evals: List[Dict[str, object]] = []
    if iaa["annotated_by_both"] > 0 or iaa["missing_adjudicated"] < len(rows):
        ckpts = sorted(runs_dir.glob("*ebt*_ckpt.jsonl"))
        for ckpt in ckpts:
            if "degraded" in ckpt.name:
                continue
            scored = score_checkpoint_coverage(rows, ckpt)
            if scored["evaluated_gold_pairs"] > 0:
                llm_evals.append(scored)

    report = {
        "annotation_file": str(csv_path),
        "inter_annotator_agreement": iaa,
        "llm_vs_human_coverage": llm_evals,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
