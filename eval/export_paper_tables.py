"""Generate publication-ready Markdown and LaTeX tables from verified audit JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def _fmt_mean_std(entry: dict) -> str:
    return f"{entry['mean']:.4f} +/- {entry['std']:.4f}"


def generate_tables(
    audit_path: Path = Path("results/paper_audit_stats.json"),
    calib_path: Path = Path("results/calibration_audit.json"),
    runs_dir: Path = Path("results/llm_runs"),
    out_md: Path = Path("results/generated_tables.md"),
    out_tex: Path = Path("results/generated_tables.tex"),
) -> Tuple[Path, Path]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {"checkpoints": []}

    md_lines: List[str] = ["# UniTrace Verified Audit & Revision Tables", ""]
    tex_lines: List[str] = ["% Auto-generated tables from results/paper_audit_stats.json and results/calibration_audit.json", ""]

    # Table 1: Parser Fix Before vs After
    if "parser_fix_comparison" in audit:
        md_lines.extend([
            "## Table A: Parser Body-Text Fix Impact (Before vs. After `TestArtifact.full_text()`)",
            "",
            "| Dataset | Avg Chars (Before -> After) | Zero-Score Pairs % (Before -> After) | BM25 R@6 (Before -> After) | TF-IDF R@6 (Before -> After) | BM25 Oracle F2 (Before -> After) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        tex_lines.extend([
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Impact of fixing \\texttt{TestArtifact.full\\_text()} truncation across benchmarks.}",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Dataset & Avg Chars & Zero-Score \\% & BM25 R@6 & TF-IDF R@6 & BM25 $F_2$ \\\\",
            "\\midrule",
        ])
        for ds, comp in audit["parser_fix_comparison"].items():
            b, a = comp["before_fix"], comp["after_fix"]
            md_lines.append(
                f"| {ds.upper()} | {b['avg_full_text_chars']} -> {a['avg_full_text_chars']} "
                f"| {b['zero_score_pct']}% -> {a['zero_score_pct']}% "
                f"| {b['bm25_r6']:.4f} -> {a['bm25_r6']:.4f} "
                f"| {b['tfidf_r6']:.4f} -> {a['tfidf_r6']:.4f} "
                f"| {b['bm25_best_f2']['f2']:.4f} -> {a['bm25_best_f2']['f2']:.4f} |"
            )
            tex_lines.append(
                f"{ds.upper()} & {b['avg_full_text_chars']}$\\rightarrow${a['avg_full_text_chars']} "
                f"& {b['zero_score_pct']}\\%$\\rightarrow${a['zero_score_pct']}\\% "
                f"& {b['bm25_r6']:.4f}$\\rightarrow${a['bm25_r6']:.4f} "
                f"& {b['tfidf_r6']:.4f}$\\rightarrow${a['tfidf_r6']:.4f} "
                f"& {b['bm25_best_f2']['f2']:.4f}$\\rightarrow${a['bm25_best_f2']['f2']:.4f} \\\\"
            )
        md_lines.append("")
        tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 2: Held-out 29-req EBT baselines (n=174)
    if "heldout_n174" in audit:
        ho = audit["heldout_n174"]
        md_lines.extend([
            f"## Table B: Strictly Held-Out EBT Split ({ho['num_requirements']} Reqs, n = {ho['total_pairs']}, Gold = {ho['gold_links_in_slice']})",
            "",
            "| Method | Precision | Recall | Specificity | F1 | F2 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        rows_ho = [
            ("All-True Floor", ho["all_true"]),
            ("OOS BM25 (tuned on dev12)", ho["ir_on_heldout"]["BM25"]["oos_dev12_threshold"]),
            ("OOS VSM-TF-IDF (tuned on dev12)", ho["ir_on_heldout"]["VSM-TF-IDF"]["oos_dev12_threshold"]),
        ]
        for label, m in rows_ho:
            md_lines.append(
                f"| {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['specificity_pct']:.1f}% | {m['f1']:.4f} | {m['f2']:.4f} |"
            )
        md_lines.append("")

    # Table 3: Confidence Calibration & Hybrid Gating
    if calib.get("checkpoints"):
        md_lines.extend([
            "## Table C: Confidence Calibration & Hybrid BM25+Confidence Gating (LORO-CV)",
            "",
            "| Checkpoint | Dataset | Raw Range | Raw ECE / Brier / AUC | Platt LORO ECE / Brier / AUC | Hybrid (Conf+BM25) ECE / Brier / AUC | Hybrid OOS Spec / F2 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c in calib["checkpoints"]:
            rc = c["raw_confidence"]
            pl = c["platt_loro_cv"]
            hy = c["hybrid_bm25_confidence_loro_cv"]
            ho = hy["oos_f2_tuned"]
            raw_auc = f"{rc['roc_auc']:.4f}" if rc["roc_auc"] is not None else "N/A"
            pl_auc = f"{pl['roc_auc']:.4f}" if pl["roc_auc"] is not None else "N/A"
            hy_auc = f"{hy['roc_auc']:.4f}" if hy["roc_auc"] is not None else "N/A"
            md_lines.append(
                f"| `{c['checkpoint']}` | {c['dataset']} | [{rc['min']:.2f}, {rc['max']:.2f}] "
                f"| {rc['ece']:.4f} / {rc['brier']:.4f} / {raw_auc} "
                f"| {pl['ece']:.4f} / {pl['brier']:.4f} / {pl_auc} "
                f"| {hy['ece']:.4f} / {hy['brier']:.4f} / {hy_auc} "
                f"| {ho['specificity_pct']:.1f}% / {ho['f2']:.4f} |"
            )
        md_lines.append("")

    # Table 4: Multi-seed summaries (if present)
    multiseed_files = sorted(runs_dir.glob("*_multiseed_summary.json")) if runs_dir.exists() else []
    if multiseed_files:
        md_lines.extend([
            "## Table D: Multi-Model / Multi-Seed Experiment Matrix",
            "",
            "| Model (Provider) | Dataset / Split | Mode | Seeds | Precision | Recall | Specificity | F2 | HA |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for fp in multiseed_files:
            s = json.loads(fp.read_text(encoding="utf-8"))
            am = s["aggregate_metrics"]
            md_lines.append(
                f"| {s['model']} ({s['provider']}) | {s['dataset']} / {s['split']} | {s['mode']} "
                f"| {len(s['seeds'])} | {_fmt_mean_std(am['precision'])} | {_fmt_mean_std(am['recall'])} "
                f"| {_fmt_mean_std(am['specificity'])} | {_fmt_mean_std(am['f2'])} | {_fmt_mean_std(am['head_agreement'])} |"
            )
        md_lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    out_tex.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"Exported {out_md} and {out_tex}")
    return out_md, out_tex


if __name__ == "__main__":
    generate_tables()
