"""Unit tests for UniTrace schemas, consistency invariant, and evaluation metrics."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from engine.schemas import CoverageVerdict, TestArtifact, UniTraceRecord
from eval.metrics import (
    compute_coverage_metrics,
    compute_head_agreement,
    compute_link_metrics,
    compute_operational_metrics,
)
from eval.run_local_llm_suite import get_candidate_pairs
from eval.evaluate_coverage_ground_truth import audit_inter_rater, score_checkpoint_coverage


def test_consistency_invariant():
    valid_full = UniTraceRecord(
        requirement_id="R1",
        test_id="T1",
        reasoning_steps=["1", "2", "3"],
        trace_link=True,
        coverage_verdict=CoverageVerdict.FULL,
        confidence_score=0.9,
    )
    assert valid_full.invariant_ok()

    valid_none = UniTraceRecord(
        requirement_id="R1",
        test_id="T2",
        reasoning_steps=["1", "2", "3"],
        trace_link=False,
        coverage_verdict=CoverageVerdict.NONE,
        confidence_score=0.1,
    )
    assert valid_none.invariant_ok()

    invalid_contradiction = UniTraceRecord(
        requirement_id="R1",
        test_id="T3",
        trace_link=True,
        coverage_verdict=CoverageVerdict.NONE,
        confidence_score=0.5,
    )
    assert not invalid_contradiction.invariant_ok()


def test_link_and_operational_metrics():
    gold = {("R1", "T1"), ("R1", "T2"), ("R2", "T3")}
    pred = {("R1", "T1"), ("R2", "T3"), ("R3", "T4")}
    m = compute_link_metrics(gold, pred)
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["precision"] == round(2 / 3, 4)
    assert m["recall"] == round(2 / 3, 4)
    assert m["mlr"] == round(1 / 3, 4)

    ha = compute_head_agreement([(True, "FULL"), (False, "NONE"), (True, "NONE")])
    assert ha == round(2 / 3, 4)

    op = compute_operational_metrics([True, False, True, True], 0.04, [100.0, 200.0, 100.0, 100.0])
    assert op["fasr"] == 0.75
    assert op["cost_1k"] == 10.0
    assert op["cost_eff"] == round(10.0 / 0.75, 4)

    cov = compute_coverage_metrics(["FULL", "PARTIAL", "NONE"], ["FULL", "PARTIAL", "PARTIAL"])
    assert cov["accuracy"] == round(2 / 3, 4)


def test_strict_schema_rejects_quoted_types():
    try:
        UniTraceRecord.model_validate_json(
            '{"requirement_id":"R1","test_id":"T1","reasoning_steps":[],'
            '"trace_link":"true","coverage_verdict":"FULL","confidence_score":0.9}'
        )
        raise AssertionError("Expected ValidationError for quoted boolean trace_link")
    except ValidationError:
        pass

    try:
        UniTraceRecord.model_validate_json(
            '{"requirement_id":"R1","test_id":"T1","reasoning_steps":[],'
            '"trace_link":true,"coverage_verdict":"FULL","confidence_score":"0.9"}'
        )
        raise AssertionError("Expected ValidationError for string confidence_score")
    except ValidationError:
        pass


def test_test_artifact_full_text_preserves_raw_body():
    """Title metadata must not truncate unstructured raw_text bodies."""
    easyclinic_like = TestArtifact(
        id="TC1",
        title="use_case_1",
        raw_text="use_case_1\nVerify user login succeeds with valid password and locks after 3 failures.",
    )
    txt = easyclinic_like.full_text()
    assert "Verify user login succeeds" in txt
    assert txt.count("use_case_1") == 1

    libest_like = TestArtifact(
        id="us903.c",
        title="us903_test",
        raw_text="/* CUnit test verifying HTTP 400 status on malformed CSR */",
    )
    assert "malformed CSR" in libest_like.full_text()
    assert "us903_test" in libest_like.full_text()

    for ds in ("easyclinic", "libest"):
        p = Path(f"data/processed/{ds}/tests.jsonl")
        if p.exists():
            tests = [TestArtifact.model_validate(json.loads(l)) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            avg_chars = sum(len(t.full_text()) for t in tests) / len(tests)
            assert avg_chars > 300, f"{ds} avg full_text chars unexpectedly short: {avg_chars}"


def test_ebt_disjoint_dev12_and_heldout29_splits():
    """dev12 (n=72) and heldout29 (n=174) have zero requirement overlap."""
    dev_pairs, dev_gold = get_candidate_pairs("ebt", "minilm", top_k=6, split="dev12")
    ho_pairs, ho_gold = get_candidate_pairs("ebt", "minilm", top_k=6, split="heldout29")
    assert len(dev_pairs) == 72
    assert len(ho_pairs) == 174
    dev_rids = {r.id for r, _ in dev_pairs}
    ho_rids = {r.id for r, _ in ho_pairs}
    assert len(dev_rids) == 12
    assert len(ho_rids) == 29
    assert not (dev_rids & ho_rids)
    assert not (dev_gold & ho_gold)


def test_coverage_ground_truth_scoring(tmp_path: Path):
    """Inter-rater agreement and LLM coverage scoring work accurately."""
    rows = [
        {"requirement_id": "R1", "test_id": "T1", "annotator_1_verdict": "PARTIAL", "annotator_2_verdict": "PARTIAL", "adjudicated_verdict": "PARTIAL"},
        {"requirement_id": "R2", "test_id": "T2", "annotator_1_verdict": "FULL", "annotator_2_verdict": "PARTIAL", "adjudicated_verdict": "FULL"},
        {"requirement_id": "R3", "test_id": "T3", "annotator_1_verdict": "NONE", "annotator_2_verdict": "NONE", "adjudicated_verdict": "NONE"},
    ]
    iaa = audit_inter_rater(rows)
    assert iaa["annotated_by_both"] == 3
    assert iaa["missing_adjudicated"] == 0
    assert len(iaa["disagreements"]) == 1
    assert iaa["disagreements"][0]["requirement_id"] == "R2"

    ckpt = tmp_path / "sample_ckpt.jsonl"
    ckpt.write_text(
        "\n".join([
            json.dumps({"requirement_id": "R1", "test_id": "T1", "valid_schema": True, "invariant_ok": True, "record": {"coverage_verdict": "PARTIAL"}}),
            json.dumps({"requirement_id": "R2", "test_id": "T2", "valid_schema": True, "invariant_ok": True, "record": {"coverage_verdict": "PARTIAL"}}),
            json.dumps({"requirement_id": "R3", "test_id": "T3", "valid_schema": True, "invariant_ok": True, "record": {"coverage_verdict": "NONE"}}),
        ]),
        encoding="utf-8",
    )
    scored = score_checkpoint_coverage(rows, ckpt)
    assert scored["evaluated_gold_pairs"] == 3
    assert scored["metrics"]["accuracy"] == round(2 / 3, 4)
