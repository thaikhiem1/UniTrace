"""Algorithm 1: UniTrace unified dual-head pipeline and decoupled single-task runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from engine.llm_client import LLMClient
from engine.retriever import BaseRetriever, build_retriever
from engine.schemas import (
    CoverageOnlyRecord,
    CoverageVerdict,
    LinkOnlyRecord,
    RequirementArtifact,
    TestArtifact,
    UniTraceRecord,
)
from prompts.harness import (
    AblationConfig,
    build_coverage_only_prompt,
    build_link_only_prompt,
    build_unitrace_prompt,
)


@dataclass
class PipelineOutput:
    rtm_records: List[UniTraceRecord] = field(default_factory=list)
    hitl_triage: List[UniTraceRecord] = field(default_factory=list)
    gaps_registry: List[UniTraceRecord] = field(default_factory=list)
    uncovered_reqs: Set[str] = field(default_factory=set)
    req_cov: Dict[str, str] = field(default_factory=dict)
    fallbacks: List[Tuple[str, str, str]] = field(default_factory=list)
    first_attempt_flags: List[bool] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


def run_unitrace_pipeline(
    reqs: Sequence[RequirementArtifact],
    tests: Sequence[TestArtifact],
    llm: LLMClient,
    domain: str,
    retriever_name: str = "bm25",
    top_k: int = 10,
    triage_band: Tuple[float, float] = (0.4, 0.7),
    ablation: AblationConfig = AblationConfig(),
) -> PipelineOutput:
    """Execute Algorithm 1 over all requirements and Top-K retrieved candidate tests."""
    retriever: BaseRetriever = build_retriever(retriever_name)
    shortlists = retriever.retrieve_topk(reqs, tests, k=top_k)

    out = PipelineOutput()
    tau_low, tau_high = triage_band

    for req in reqs:
        candidates = shortlists[req.id]
        linked_verdicts: List[str] = []
        for test, _score in candidates:
            sys_p, usr_p = build_unitrace_prompt(req, test, domain=domain, config=ablation)
            res = llm.infer_structured(sys_p, usr_p, UniTraceRecord, check_invariant=True)

            out.first_attempt_flags.append(res.first_attempt_success)
            out.latencies_ms.append(res.latency_ms)
            out.total_cost_usd += res.cost_usd
            out.total_input_tokens += res.input_tokens
            out.total_output_tokens += res.output_tokens

            if res.valid_schema and res.invariant_ok and isinstance(res.parsed, UniTraceRecord):
                rec = res.parsed
                out.rtm_records.append(rec)
                if tau_low <= rec.confidence_score <= tau_high:
                    out.hitl_triage.append(rec)
                if rec.trace_link:
                    linked_verdicts.append(rec.coverage_verdict.value)
                    if rec.coverage_verdict == CoverageVerdict.PARTIAL or rec.identified_gaps:
                        out.gaps_registry.append(rec)
            else:
                out.fallbacks.append((req.id, test.id, res.error or "validation_failed"))

        if not linked_verdicts:
            out.uncovered_reqs.add(req.id)
            out.req_cov[req.id] = "UNCOVERED"
        else:
            out.req_cov[req.id] = "FULL" if "FULL" in linked_verdicts else "PARTIAL"
    return out


def run_decoupled_baseline(
    reqs: Sequence[RequirementArtifact],
    tests: Sequence[TestArtifact],
    llm: LLMClient,
    domain: str,
    retriever_name: str = "bm25",
    top_k: int = 10,
) -> Dict[str, object]:
    """Run separate Link-Only and Coverage-Only LLM pipelines to measure HA divergence."""
    retriever = build_retriever(retriever_name)
    shortlists = retriever.retrieve_topk(reqs, tests, k=top_k)

    link_preds: Set[Tuple[str, str]] = set()
    head_pairs: List[Tuple[bool, str]] = []
    first_attempts: List[bool] = []
    latencies: List[float] = []
    total_cost = 0.0

    for req in reqs:
        for test, _ in shortlists[req.id]:
            s_l, u_l = build_link_only_prompt(req, test, domain=domain)
            res_l = llm.infer_structured(s_l, u_l, LinkOnlyRecord, check_invariant=False)

            s_c, u_c = build_coverage_only_prompt(req, test, domain=domain)
            res_c = llm.infer_structured(s_c, u_c, CoverageOnlyRecord, check_invariant=False)

            first_attempts.extend([res_l.first_attempt_success, res_c.first_attempt_success])
            latencies.append(res_l.latency_ms + res_c.latency_ms)
            total_cost += res_l.cost_usd + res_c.cost_usd

            if isinstance(res_l.parsed, LinkOnlyRecord) and isinstance(res_c.parsed, CoverageOnlyRecord):
                if res_l.parsed.trace_link:
                    link_preds.add((req.id, test.id))
                head_pairs.append((res_l.parsed.trace_link, res_c.parsed.coverage_verdict.value))

    return {
        "predicted_links": link_preds,
        "head_pairs": head_pairs,
        "first_attempt_flags": first_attempts,
        "latencies_ms": latencies,
        "total_cost_usd": total_cost,
    }
