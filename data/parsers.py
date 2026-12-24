"""Stage 1 Artifact Parsing: normalize public traceability datasets into JSONL."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from engine.schemas import RequirementArtifact, TestArtifact


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def parse_ebt(raw_root: Path) -> Tuple[List[RequirementArtifact], List[TestArtifact], Set[Tuple[str, str]]]:
    """Parse EBT (Event-Based Traceability) requirements, test cases, and gold links."""
    base = raw_root / "TRIAD" / "dataset" / "ebt"
    reqs: List[RequirementArtifact] = []
    with open(base / "unprocessed" / "req" / "requirements.csv", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            rid = row["id"].strip()
            reqs.append(RequirementArtifact(id=rid, text=_clean_whitespace(row["text"]), domain="ebt"))

    tests: List[TestArtifact] = []
    with open(base / "unprocessed" / "test_case" / "test_case.csv", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            tid = row["id"].strip()
            raw = _clean_whitespace(row["text"])
            # Extract Preconditions / Steps / Postconditions if present
            pre = ""
            steps = ""
            exp = ""
            m_pre = re.search(r"Preconditions?\s+(.*?)(?:Steps?\s+|$)", raw, flags=re.IGNORECASE)
            m_stp = re.search(r"Steps?\s+(.*?)(?:Postconditions?\s+|$)", raw, flags=re.IGNORECASE)
            m_exp = re.search(r"Postconditions?\s+(.*)$", raw, flags=re.IGNORECASE)
            if m_pre:
                pre = m_pre.group(1).strip()
            if m_stp:
                steps = m_stp.group(1).strip()
            if m_exp:
                exp = m_exp.group(1).strip()
            tests.append(
                TestArtifact(
                    id=tid,
                    preconditions=pre,
                    steps=steps,
                    expected=exp,
                    raw_text=raw,
                )
            )

    req_ids = {r.id for r in reqs}
    test_ids = {t.id for t in tests}
    links: Set[Tuple[str, str]] = set()
    with open(base / "trace_matrices" / "req-tc.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] in req_ids and parts[1] in test_ids:
                links.add((parts[0], parts[1]))
    return reqs, tests, links


def parse_easyclinic(raw_root: Path) -> Tuple[List[RequirementArtifact], List[TestArtifact], Set[Tuple[str, str]]]:
    """Parse EasyClinic Use Cases -> Test Cases (English version)."""
    base = raw_root / "T-SimCSE" / "EasyClinic"
    uc_dir = base / "1 - use cases"
    tc_dir = base / "3 - test cases"

    reqs: List[RequirementArtifact] = []
    for p in sorted(uc_dir.glob("*.txt"), key=lambda x: int(x.stem) if x.stem.isdigit() else x.stem):
        rid = p.stem
        txt = _clean_whitespace(p.read_text(encoding="utf-8", errors="replace"))
        first_line = txt.splitlines()[0] if txt else ""
        reqs.append(RequirementArtifact(id=rid, title=first_line, text=txt, domain="easyclinic"))

    tests: List[TestArtifact] = []
    for p in sorted(tc_dir.glob("*.txt"), key=lambda x: int(x.stem) if x.stem.isdigit() else x.stem):
        tid = p.stem
        txt = _clean_whitespace(p.read_text(encoding="utf-8", errors="replace"))
        first_line = txt.splitlines()[0] if txt else ""
        tests.append(TestArtifact(id=tid, title=first_line, raw_text=txt))

    req_ids = {r.id for r in reqs}
    test_ids = {t.id for t in tests}
    links: Set[Tuple[str, str]] = set()
    with open(base / "oracle" / "UC_TC.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                r_id, t_id = parts[0].replace(".txt", ""), parts[1].replace(".txt", "")
                if r_id in req_ids and t_id in test_ids:
                    links.add((r_id, t_id))
    return reqs, tests, links


def parse_libest(raw_root: Path, max_test_chars: int = 3500) -> Tuple[List[RequirementArtifact], List[TestArtifact], Set[Tuple[str, str]]]:
    """Parse LibEST (RFC 7030 TLS/EST security requirements -> C unit test suites)."""
    base = raw_root / "TRIAD" / "dataset" / "libest"
    req_dir = base / "unprocessed" / "req"
    test_dir = base / "originals" / "test"

    reqs: List[RequirementArtifact] = []
    for p in sorted(req_dir.glob("*.txt")):
        rid = p.stem
        txt = _clean_whitespace(p.read_text(encoding="utf-8", errors="replace"))
        reqs.append(RequirementArtifact(id=rid, text=txt, domain="libest"))

    tests: List[TestArtifact] = []
    for p in sorted(test_dir.glob("*.c")):
        tid = p.name
        raw = p.read_text(encoding="utf-8", errors="replace")
        # Extract comments + test function signatures + assertions to keep context focused
        test_funcs = re.findall(r"(static\s+int\s+us\w+_test\d+\s*\([^)]*\)\s*\{.*?\n\})", raw, flags=re.DOTALL)
        header_comment = raw[:800]
        summary_body = header_comment + "\n" + "\n".join(test_funcs[:6])
        if len(summary_body) > max_test_chars:
            summary_body = summary_body[:max_test_chars] + "\n... [truncated]"
        tests.append(TestArtifact(id=tid, title=f"CUnit suite {tid}", raw_text=_clean_whitespace(summary_body)))

    req_ids = {r.id for r in reqs}
    test_ids = {t.id for t in tests}
    links: Set[Tuple[str, str]] = set()
    with open(base / "trace_matrices" / "req-test.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] in req_ids and parts[1] in test_ids:
                links.add((parts[0], parts[1]))
    return reqs, tests, links


def export_dataset(
    name: str,
    reqs: List[RequirementArtifact],
    tests: List[TestArtifact],
    links: Set[Tuple[str, str]],
    out_dir: Path,
) -> Dict[str, object]:
    ds_dir = out_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    with open(ds_dir / "requirements.jsonl", "w", encoding="utf-8") as f:
        for r in reqs:
            f.write(r.model_dump_json() + "\n")
    with open(ds_dir / "tests.jsonl", "w", encoding="utf-8") as f:
        for t in tests:
            f.write(t.model_dump_json() + "\n")
    with open(ds_dir / "gold_links.jsonl", "w", encoding="utf-8") as f:
        for rid, tid in sorted(links):
            f.write(json.dumps({"requirement_id": rid, "test_id": tid}) + "\n")

    total_pairs = len(reqs) * len(tests)
    manifest = {
        "dataset": name,
        "num_requirements": len(reqs),
        "num_tests": len(tests),
        "total_pairs": total_pairs,
        "num_gold_links": len(links),
        "positive_rate_pct": round((len(links) / total_pairs * 100.0) if total_pairs else 0.0, 2),
    }
    with open(ds_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_processed_dataset(
    name: str, processed_root: Path = Path("data/processed")
) -> Tuple[List[RequirementArtifact], List[TestArtifact], Set[Tuple[str, str]]]:
    ds_dir = processed_root / name
    reqs = [
        RequirementArtifact.model_validate_json(line)
        for line in (ds_dir / "requirements.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tests = [
        TestArtifact.model_validate_json(line)
        for line in (ds_dir / "tests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    links: Set[Tuple[str, str]] = set()
    for line in (ds_dir / "gold_links.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            links.add((obj["requirement_id"], obj["test_id"]))
    return reqs, tests, links


def build_all_datasets(raw_root: Path = Path("data/raw"), out_root: Path = Path("data/processed")) -> List[Dict[str, object]]:
    summaries = []
    for name, fn in [("ebt", parse_ebt), ("easyclinic", parse_easyclinic), ("libest", parse_libest)]:
        reqs, tests, links = fn(raw_root)
        summaries.append(export_dataset(name, reqs, tests, links, out_root))
    return summaries


if __name__ == "__main__":
    for m in build_all_datasets():
        print(json.dumps(m))
