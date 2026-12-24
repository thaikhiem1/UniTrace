"""Unit tests covering parser fix, leak-free splits, suite-level pipeline, calibration, and multi-seed runner."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset
from engine.llm_client import LLMClient, estimate_cost
from engine.schemas import (
    CoverageVerdict,
    RequirementArtifact,
    SuiteCoverageRecord,
    TestArtifact as TestCaseArtifact,
    UniTraceRecord,
)
from engine.suite_pipeline import compare_rollups, run_suite_coverage_pipeline
from eval.calibration import (
    apply_platt_scaler,
    apply_temperature_scaler,
    compute_brier_score,
    compute_ece,
    evaluate_checkpoint_calibration,
    fit_platt_scaler,
    fit_temperature_scaler,
    tune_threshold_f2,
)
from eval.run_experiment_matrix import MockDeterministicLLM, run_multiseed_experiment
from eval.splits import load_split_pairs, verify_disjoint_splits
from prompts.harness import (
    DOMAIN_CONTEXTS,
    AblationConfig,
    build_suite_coverage_prompt,
    build_unitrace_prompt,
)


def test_full_text_preserves_body_for_easyclinic_and_libest():
    _, ec_tests, _ = load_processed_dataset("easyclinic")
    avg_ec = sum(len(t.full_text()) for t in ec_tests) / len(ec_tests)
    assert avg_ec > 500, f"EasyClinic body text still truncated: avg={avg_ec}"

    _, lb_tests, _ = load_processed_dataset("libest")
    avg_lb = sum(len(t.full_text()) for t in lb_tests) / len(lb_tests)
    assert avg_lb > 700, f"LibEST body text still truncated: avg={avg_lb}"

    _, ebt_tests, _ = load_processed_dataset("ebt")
    avg_ebt = sum(len(t.full_text()) for t in ebt_tests) / len(ebt_tests)
    assert avg_ebt > 200


def test_libest_domain_and_strict_specificity_prompt():
    assert "libest" in DOMAIN_CONTEXTS
    req = RequirementArtifact(id="R1", text="Server shall enforce TLS client auth on /simpleenroll.", domain="libest")
    test = TestCaseArtifact(id="us900.c", title="CUnit suite us900.c", raw_text="us900_test1 checks /simpleenroll TLS auth")

    cfg = AblationConfig(True, True, True, True, tier5_strict_specificity=True)
    assert cfg.name == "T1_T5_strict"
    sys_p, usr_p = build_unitrace_prompt(req, test, domain="libest", config=cfg)
    assert "RFC 7030" in sys_p
    assert "evidence_quotes" in usr_p
    assert "Hard-Negative Lexical Overlap" in usr_p

    s_sys, s_usr = build_suite_coverage_prompt(req, [test], domain="libest")
    assert "CANDIDATE TEST SUITE" in s_usr
    assert "suite_coverage_verdict" in s_usr
    assert "RFC 7030" in s_sys


def test_suite_coverage_invariant():
    ok_none = SuiteCoverageRecord(
        requirement_id="R1",
        candidate_test_ids=["T1", "T2"],
        linked_test_ids=[],
        suite_coverage_verdict=CoverageVerdict.NONE,
        confidence_score=0.2,
    )
    assert ok_none.invariant_ok()

    ok_partial = SuiteCoverageRecord(
        requirement_id="R1",
        candidate_test_ids=["T1", "T2"],
        linked_test_ids=["T1"],
        suite_coverage_verdict=CoverageVerdict.PARTIAL,
        confidence_score=0.8,
    )
    assert ok_partial.invariant_ok()

    bad_contradiction = SuiteCoverageRecord(
        requirement_id="R1",
        candidate_test_ids=["T1", "T2"],
        linked_test_ids=[],
        suite_coverage_verdict=CoverageVerdict.FULL,
        confidence_score=0.9,
    )
    assert not bad_contradiction.invariant_ok()

    bad_unknown_id = SuiteCoverageRecord(
        requirement_id="R1",
        candidate_test_ids=["T1"],
        linked_test_ids=["T999"],
        suite_coverage_verdict=CoverageVerdict.PARTIAL,
        confidence_score=0.7,
    )
    assert not bad_unknown_id.invariant_ok()


def test_disjoint_ebt_dev12_and_heldout29_splits():
    info = verify_disjoint_splits("ebt")
    assert info["total_reqs"] == 41
    assert info["dev_reqs"] == 12
    assert info["heldout_reqs"] == 29
    assert info["overlap"] == 0

    _, _, dev_pairs, _, _ = load_split_pairs("ebt", split="dev12", retriever_name="bm25", top_k=6)
    _, _, held_pairs, _, _ = load_split_pairs("ebt", split="heldout29", retriever_name="bm25", top_k=6)
    assert len(dev_pairs) == 72
    assert len(held_pairs) == 174
    assert not ({r.id for r, _ in dev_pairs} & {r.id for r, _ in held_pairs})


def test_hybrid_rollup_reduces_fp_contamination():
    records = [
        UniTraceRecord(
            requirement_id="R1",
            test_id="T_gold",
            trace_link=True,
            coverage_verdict=CoverageVerdict.PARTIAL,
            confidence_score=0.85,
            evidence_quotes=["verifies event"],
        ),
        UniTraceRecord(
            requirement_id="R1",
            test_id="T_fp",
            trace_link=True,
            coverage_verdict=CoverageVerdict.FULL,
            confidence_score=0.80,
            evidence_quotes=[],
        ),
    ]
    gold = {("R1", "T_gold")}
    scores = {("R1", "T_gold"): 3.2, ("R1", "T_fp"): 0.4}
    comp = compare_rollups(records, gold, ["R1"], retriever_scores=scores, bm25_threshold=1.5)
    assert comp["naive_fp_full_reqs"] == 1
    assert comp["gated_fp_full_reqs"] == 0
    assert comp["gated_exact_match_vs_gold"] == 1.0


def test_suite_pipeline_with_mock_llm():
    reqs, tests, _, _, _ = load_split_pairs("ebt", split="dev12", retriever_name="bm25", top_k=3)
    out = run_suite_coverage_pipeline(reqs[:3], tests, MockDeterministicLLM(seed=42), domain="ebt", retriever_name="bm25", top_k=3)
    assert len(out.suite_records) == 3
    assert all(r.invariant_ok() for r in out.suite_records)
    assert len(out.fallbacks) == 0


def test_calibration_math_and_real_checkpoint():
    probs = [0.9, 0.85, 0.8, 0.78, 0.2, 0.15]
    labels = [1, 1, 0, 0, 0, 0]
    assert 0.0 <= compute_ece(probs, labels) <= 1.0
    assert 0.0 <= compute_brier_score(probs, labels) <= 1.0

    temp = fit_temperature_scaler(probs, labels)
    scaled = apply_temperature_scaler(temp, probs)
    assert np.all((scaled >= 0.0) & (scaled <= 1.0))

    clf = fit_platt_scaler(np.array(probs), labels)
    cal = apply_platt_scaler(clf, np.array(probs))
    tuned = tune_threshold_f2(cal, labels)
    assert tuned["f2"] >= 0.5

    ckpt = Path("results/llm_runs/unitrace_ebt_qwen2.5_1.5b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl")
    if ckpt.exists():
        res = evaluate_checkpoint_calibration(ckpt, dataset="ebt")
        assert res["num_pairs"] == 72
        assert res["raw_confidence"]["min"] >= 0.7


def test_llm_client_extended_providers_and_pricing():
    c_ant = LLMClient(provider="anthropic", model="claude-3-5-sonnet-20241022", api_key="test-key")
    assert c_ant.provider == "anthropic"
    c_or = LLMClient(provider="openrouter", model="qwen/qwen-2.5-7b-instruct", api_key="test-key")
    assert c_or.provider == "openrouter"
    c_compat = LLMClient(provider="openai_compat", model="qwen2.5-7b", base_url="http://localhost:8000/v1")
    assert c_compat.provider == "openai_compat"
    assert estimate_cost("claude-3-5-sonnet-20241022", 1_000_000, 0) == pytest.approx(3.0)


def test_multiseed_experiment_runner_mock(tmp_path: Path):
    summary = run_multiseed_experiment(
        dataset="ebt",
        split="heldout29",
        provider="mock",
        model="mock-7b",
        mode="pairwise",
        ablation_name="T1_T5_strict",
        retriever_name="bm25",
        top_k=6,
        seeds=(42, 43),
        out_dir=tmp_path,
    )
    assert summary["num_requirements"] == 29
    assert summary["num_pairs"] == 174
    assert len(summary["per_seed"]) == 2
    assert summary["aggregate_metrics"]["head_agreement"]["mean"] == 1.0
