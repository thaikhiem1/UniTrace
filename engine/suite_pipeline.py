"""Suite-level joint coverage pipeline and hybrid FP-resistant requirement rollup."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from engine.llm_client import LLMClient
from engine.retriever import BaseRetriever, build_retriever
from engine.schemas import (
    CoverageVerdict,
    RequirementArtifact,
    SuiteCoverageRecord,
    TestArtifact,
    UniTraceRecord,
)
from prompts.harness import build_suite_coverage_prompt

Pair = Tuple[str, str]


@dataclass
class SuitePipelineOutput:
    suite_records: List[SuiteCoverageRecord] = field(default_factory=list)
    predicted_links: Set[Pair] = field(default_factory=set)
    req_cov: Dict[str, str] = field(default_factory=dict)
    uncovered_reqs: Set[str] = field(default_factory=set)
    gaps_registry: List[SuiteCoverageRecord] = field(default_factory=list)
    fallbacks: List[Tuple[str, str]] = field(default_factory=list)
    first_attempt_flags: List[bool] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


def run_suite_coverage_pipeline(
    reqs: Sequence[RequirementArtifact],
    tests: Sequence[TestArtifact],
    llm: LLMClient,
    domain: str,
    retriever_name: str = "bm25",
    top_k: int = 6,
    preselected_shortlists: Optional[Dict[str, List[TestArtifact]]] = None,
) -> SuitePipelineOutput:
    """Assess traceability and coverage jointly across each requirement's candidate test suite."""
    if preselected_shortlists is None:
        retriever: BaseRetriever = build_retriever(retriever_name)
        raw_sl = retriever.retrieve_topk(reqs, tests, k=top_k)
        shortlists = {rid: [t for t, _ in cands] for rid, cands in raw_sl.items()}
    else:
        shortlists = preselected_shortlists

    out = SuitePipelineOutput()
    for req in reqs:
        cand_tests = shortlists.get(req.id, [])
        if not cand_tests:
            out.uncovered_reqs.add(req.id)
            out.req_cov[req.id] = "UNCOVERED"
            continue

        sys_p, usr_p = build_suite_coverage_prompt(req, cand_tests, domain=domain)
        res = llm.infer_structured(sys_p, usr_p, SuiteCoverageRecord, check_invariant=True)

        out.first_attempt_flags.append(res.first_attempt_success)
        out.latencies_ms.append(res.latency_ms)
        out.total_cost_usd += res.cost_usd
        out.total_input_tokens += res.input_tokens
        out.total_output_tokens += res.output_tokens

        if res.valid_schema and res.invariant_ok and isinstance(res.parsed, SuiteCoverageRecord):
            rec = res.parsed
            out.suite_records.append(rec)
            for tid in rec.linked_test_ids:
                out.predicted_links.add((req.id, tid))
            if not rec.linked_test_ids:
                out.uncovered_reqs.add(req.id)
                out.req_cov[req.id] = "UNCOVERED"
            else:
                out.req_cov[req.id] = rec.suite_coverage_verdict.value
                if rec.suite_coverage_verdict == CoverageVerdict.PARTIAL or rec.identified_gaps:
                    out.gaps_registry.append(rec)
        else:
            out.fallbacks.append((req.id, res.error or "suite_validation_failed"))
            out.uncovered_reqs.add(req.id)
            out.req_cov[req.id] = "UNCOVERED"

    return out


def compute_hybrid_rollup(
    records: Sequence[UniTraceRecord],
    req_ids: Sequence[str],
    retriever_scores: Optional[Dict[Pair, float]] = None,
    confidence_threshold: float = 0.0,
    bm25_threshold: float = 0.0,
    require_evidence: bool = False,
    calibrated_probs: Optional[Dict[Pair, float]] = None,
    prob_threshold: float = 0.5,
) -> Dict[str, str]:
    """Compute requirement-level coverage rollup with FP gating instead of raw max-severity."""
    by_req: Dict[str, List[UniTraceRecord]] = {rid: [] for rid in req_ids}
    for rec in records:
        if rec.requirement_id not in by_req:
            continue
        if not rec.trace_link:
            continue
        key = (rec.requirement_id, rec.test_id)
        if rec.confidence_score < confidence_threshold:
            continue
        if retriever_scores is not None and retriever_scores.get(key, 0.0) < bm25_threshold:
            continue
        if require_evidence and not rec.evidence_quotes:
            continue
        if calibrated_probs is not None and calibrated_probs.get(key, 0.0) < prob_threshold:
            continue
        by_req[rec.requirement_id].append(rec)

    rollup: Dict[str, str] = {}
    for rid in req_ids:
        accepted = by_req[rid]
        if not accepted:
            rollup[rid] = "UNCOVERED"
        elif any(r.coverage_verdict == CoverageVerdict.FULL for r in accepted):
            rollup[rid] = "FULL"
        else:
            rollup[rid] = "PARTIAL"
    return rollup


def compare_rollups(
    records: Sequence[UniTraceRecord],
    gold_links: Set[Pair],
    req_ids: Sequence[str],
    retriever_scores: Optional[Dict[Pair, float]] = None,
    bm25_threshold: float = 0.0,
    calibrated_probs: Optional[Dict[Pair, float]] = None,
    prob_threshold: float = 0.5,
) -> Dict[str, object]:
    """Compare naive max-severity rollup against gated hybrid rollup and gold-only ground truth."""
    naive = compute_hybrid_rollup(records, req_ids)
    gated = compute_hybrid_rollup(
        records,
        req_ids,
        retriever_scores=retriever_scores,
        bm25_threshold=bm25_threshold,
        calibrated_probs=calibrated_probs,
        prob_threshold=prob_threshold,
    )

    gold_records = [r for r in records if (r.requirement_id, r.test_id) in gold_links]
    gold_only = compute_hybrid_rollup(gold_records, req_ids)

    def _agreement(pred_map: Dict[str, str]) -> float:
        if not req_ids:
            return 0.0
        matches = sum(1 for rid in req_ids if pred_map[rid] == gold_only[rid])
        return round(matches / len(req_ids), 4)

    def _fp_full_count(pred_map: Dict[str, str]) -> int:
        return sum(1 for rid in req_ids if pred_map[rid] == "FULL" and gold_only[rid] != "FULL")

    return {
        "gold_only_counts": dict(Counter(gold_only.values())),
        "naive_rollup_counts": dict(Counter(naive.values())),
        "gated_rollup_counts": dict(Counter(gated.values())),
        "naive_exact_match_vs_gold": _agreement(naive),
        "gated_exact_match_vs_gold": _agreement(gated),
        "naive_fp_full_reqs": _fp_full_count(naive),
        "gated_fp_full_reqs": _fp_full_count(gated),
    }
