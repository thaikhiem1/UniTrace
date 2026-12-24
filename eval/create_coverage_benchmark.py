"""Build a Head-2 Coverage Evaluation Benchmark (human annotation sheet + controlled degradation)."""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset


def export_annotation_template(datasets=("ebt", "easyclinic"), out_dir: Path = Path("data/processed")):
    """Export positive Requirement-Test pairs for dual human annotation (Cohen's kappa)."""
    rows = []
    for ds in datasets:
        reqs, tests, gold_links = load_processed_dataset(ds, out_dir)
        rmap = {r.id: r for r in reqs}
        tmap = {t.id: t for t in tests}
        for rid, tid in sorted(gold_links):
            rows.append({
                "dataset": ds,
                "requirement_id": rid,
                "test_id": tid,
                "requirement_text": rmap[rid].full_text(),
                "test_text": tmap[tid].full_text(),
                "annotator_1_verdict": "",  # FULL | PARTIAL | NONE
                "annotator_2_verdict": "",  # FULL | PARTIAL | NONE
                "adjudicated_verdict": "",
                "notes": "",
            })

    out_csv = out_dir / "coverage_annotation_template.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} gold pairs for Head-2 annotation to {out_csv}")


def build_synthetic_degradation_benchmark(
    dataset: str = "ebt", out_dir: Path = Path("data/processed"), seed: int = 42
):
    """Create controlled PARTIAL test variants by stripping Postconditions/Steps from linked tests."""
    rng = random.Random(seed)
    reqs, tests, gold_links = load_processed_dataset(dataset, out_dir)
    rmap = {r.id: r for r in reqs}
    tmap = {t.id: t for t in tests}

    records = []
    for rid, tid in sorted(gold_links):
        t = tmap[tid]
        # Original linked test (treated as higher-coverage reference) and degraded variant (PARTIAL)
        degraded_text = re.sub(r"Postconditions?.*$", "", t.raw_text, flags=re.IGNORECASE).strip()
        if degraded_text == t.raw_text:
            words = t.raw_text.split()
            degraded_text = " ".join(words[: max(6, len(words) // 2)])
        records.append({
            "dataset": dataset,
            "requirement_id": rid,
            "test_id": f"{tid}_degraded",
            "requirement_text": rmap[rid].full_text(),
            "original_test_text": t.raw_text,
            "degraded_test_text": degraded_text,
            "expected_degraded_verdict": "PARTIAL",
        })

    rng.shuffle(records)
    out_path = out_dir / f"{dataset}_degraded_coverage_bench.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    print(f"Exported {len(records)} controlled degradation pairs to {out_path}")


if __name__ == "__main__":
    export_annotation_template()
    build_synthetic_degradation_benchmark("ebt")
