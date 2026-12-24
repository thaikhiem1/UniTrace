"""Unit tests for UniTrace schemas, consistency invariant, and evaluation metrics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from engine.schemas import CoverageVerdict, UniTraceRecord
from eval.metrics import (
    compute_coverage_metrics,
    compute_head_agreement,
    compute_link_metrics,
    compute_operational_metrics,
)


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
