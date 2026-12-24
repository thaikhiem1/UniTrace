"""Unified multi-provider, multi-model, multi-split, and multi-seed experiment runner."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.llm_client import InferenceResult, LLMClient
from engine.schemas import CoverageVerdict, SuiteCoverageRecord, UniTraceRecord
from eval.metrics import (
    compute_head_agreement,
    compute_link_metrics,
    compute_operational_metrics,
    mcnemar_exact_p,
)
from eval.splits import load_split_pairs
from prompts.harness import (
    AblationConfig,
    build_suite_coverage_prompt,
    build_unitrace_prompt,
)

ABLATION_PRESETS: Dict[str, AblationConfig] = {
    "T1_base": AblationConfig(True, False, False, False, False),
    "T1_T2_role": AblationConfig(True, True, False, False, False),
    "T1_T2_T3_domain": AblationConfig(True, True, True, False, False),
    "T1_T4_full": AblationConfig(True, True, True, True, False),
    "T1_T5_strict": AblationConfig(True, True, True, True, True),
}


class MockDeterministicLLM:
    """Offline lexical-overlap mock client for dry-runs and CI pipeline verification."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def infer_structured(self, system_prompt: str, user_prompt: str, schema_cls, check_invariant: bool = True):
        if schema_cls is SuiteCoverageRecord:
            req_id = _extract_line_value(user_prompt, "Requirement ID:")
            cand_ids = _extract_test_ids(user_prompt)
            linked = cand_ids[:1] if cand_ids else []
            verdict = CoverageVerdict.PARTIAL if linked else CoverageVerdict.NONE
            obj = SuiteCoverageRecord(
                requirement_id=req_id,
                candidate_test_ids=cand_ids,
                linked_test_ids=linked,
                assertion_matrix=[f"Primary assertion -> {linked[0]}" if linked else "Primary assertion -> MISSING"],
                suite_coverage_verdict=verdict,
                confidence_score=0.72 if linked else 0.25,
                identified_gaps=["Boundary/error path check not confirmed"] if linked else [],
                recommended_tests=["Add negative boundary test"] if linked else [],
            )
            return InferenceResult(obj, obj.model_dump_json(), True, obj.invariant_ok(), 1, True, 120, 60, 1.5, 0.0)

        req_id = _extract_line_value(user_prompt, "Requirement ID:")
        test_id = _extract_line_value(user_prompt, "Test Case ID:")
        score = _token_jaccard(user_prompt)
        threshold = 0.08 + (self.seed % 3) * 0.01
        link = score >= threshold
        verdict = CoverageVerdict.PARTIAL if link else CoverageVerdict.NONE
        conf = round(min(0.95, max(0.05, 0.25 + score * 2.5)), 4)
        obj = UniTraceRecord(
            requirement_id=req_id,
            test_id=test_id,
            reasoning_steps=["1. Decomposed assertions.", "2. Checked step overlap.", "3. Emitted verdict."],
            trace_link=link,
            coverage_verdict=verdict,
            confidence_score=conf,
            identified_gaps=["Negative/error path untested"] if link else [],
            recommended_tests=["Add fault-handling test"] if link else [],
            evidence_quotes=["matched steps"] if link else [],
        )
        return InferenceResult(obj, obj.model_dump_json(), True, obj.invariant_ok(), 1, True, 100, 50, 1.0, 0.0)


def _extract_line_value(prompt: str, prefix: str) -> str:
    for line in prompt.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return "UNKNOWN"


def _extract_test_ids(prompt: str) -> List[str]:
    ids: List[str] = []
    for line in prompt.splitlines():
        if line.startswith("--- Test ") and "| ID:" in line:
            ids.append(line.split("| ID:", 1)[1].replace("---", "").strip())
    return ids


def _token_jaccard(prompt: str) -> float:
    parts = prompt.split("Test Case Specification:")
    if len(parts) < 2:
        return 0.0
    a = {w.lower() for w in parts[0].split() if len(w) > 3}
    b = {w.lower() for w in parts[1].split("[EVALUATION")[0].split() if len(w) > 3}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _compute_specificity(gold: Set[Tuple[str, str]], preds: Set[Tuple[str, str]], universe_size: int) -> float:
    tp = len(gold & preds)
    fp = len(preds - gold)
    fn = len(gold - preds)
    tn = max(0, universe_size - tp - fp - fn)
    return round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0


def _build_client(provider: str, model: str, seed: int, constrained_json: bool, base_url: Optional[str]):
    if provider == "mock":
        return MockDeterministicLLM(seed=seed)
    return LLMClient(
        provider=provider,
        model=model,
        base_url=base_url,
        temperature=0.1,
        seed=seed,
        constrained_json=constrained_json,
        max_retries=1,
        timeout=120.0,
    )


def run_multiseed_experiment(
    dataset: str,
    split: str,
    provider: str,
    model: str,
    mode: str = "pairwise",
    ablation_name: str = "T1_T5_strict",
    retriever_name: str = "bm25",
    top_k: int = 6,
    seeds: Sequence[int] = (42, 43, 44),
    constrained_json: bool = True,
    base_url: Optional[str] = None,
    out_dir: Path = Path("results/llm_runs"),
    processed_root: Path = Path("data/processed"),
) -> Dict[str, object]:
    """Execute one configuration across multiple seeds and aggregate mean +/- std and McNemar stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reqs, tests, pairs, gold_links, ret_scores = load_split_pairs(
        dataset=dataset,
        split=split,
        retriever_name=retriever_name,
        top_k=top_k,
        processed_root=processed_root,
    )
    pair_keys = sorted({(r.id, t.id) for r, t in pairs})
    gold_in_universe = gold_links & set(pair_keys)
    cfg = ABLATION_PRESETS[ablation_name]
    safe_model = model.replace(":", "_").replace("/", "_")

    seed_summaries: List[Dict[str, object]] = []
    pair_votes: Dict[Tuple[str, str], List[bool]] = defaultdict(list)

    for seed in seeds:
        tag = f"matrix_{mode}_{dataset}_{split}_{provider}_{safe_model}_{ablation_name}_{retriever_name}_k{top_k}_s{seed}"
        ckpt_path = out_dir / f"{tag}_ckpt.jsonl"
        llm = _build_client(provider, model, seed, constrained_json, base_url)

        done_map: Dict[str, dict] = {}
        if ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    k_str = f"{obj['requirement_id']}||{obj.get('test_id', '__suite__')}"
                    done_map[k_str] = obj

        pred_links: Set[Tuple[str, str]] = set()
        head_pairs: List[Tuple[bool, str]] = []
        first_flags: List[bool] = []
        latencies: List[float] = []
        total_cost = 0.0

        with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
            if mode == "pairwise":
                for req, test in pairs:
                    k_str = f"{req.id}||{test.id}"
                    if k_str in done_map:
                        row = done_map[k_str]
                    else:
                        sys_p, usr_p = build_unitrace_prompt(req, test, domain=dataset, config=cfg)
                        res = llm.infer_structured(sys_p, usr_p, UniTraceRecord, check_invariant=True)
                        row = {
                            "requirement_id": req.id,
                            "test_id": test.id,
                            "valid_schema": res.valid_schema,
                            "invariant_ok": res.invariant_ok,
                            "first_attempt_success": res.first_attempt_success,
                            "latency_ms": round(res.latency_ms, 2),
                            "input_tokens": res.input_tokens,
                            "output_tokens": res.output_tokens,
                            "cost_usd": round(res.cost_usd, 6),
                            "logprob_confidence": res.logprob_confidence,
                            "bm25_score": round(ret_scores.get((req.id, test.id), 0.0), 4),
                            "error": res.error,
                            "record": res.parsed.model_dump(mode="json") if res.parsed else None,
                        }
                        ckpt_f.write(json.dumps(row) + "\n")
                        ckpt_f.flush()
                        done_map[k_str] = row

                    first_flags.append(bool(row["first_attempt_success"]))
                    latencies.append(float(row["latency_ms"]))
                    total_cost += float(row.get("cost_usd", 0.0))
                    rec = row["record"]
                    linked = bool(rec and row["valid_schema"] and row["invariant_ok"] and rec["trace_link"])
                    pair_votes[(req.id, test.id)].append(linked)
                    if rec and row["valid_schema"] and row["invariant_ok"]:
                        if linked:
                            pred_links.add((req.id, test.id))
                        head_pairs.append((linked, str(rec["coverage_verdict"]).split(".")[-1]))
            else:
                by_req_tests: Dict[str, List] = defaultdict(list)
                for req, test in pairs:
                    by_req_tests[req.id].append(test)
                for req in reqs:
                    cands = by_req_tests.get(req.id, [])
                    k_str = f"{req.id}||__suite__"
                    if k_str in done_map:
                        row = done_map[k_str]
                    else:
                        sys_p, usr_p = build_suite_coverage_prompt(req, cands, domain=dataset)
                        res = llm.infer_structured(sys_p, usr_p, SuiteCoverageRecord, check_invariant=True)
                        row = {
                            "requirement_id": req.id,
                            "test_id": "__suite__",
                            "valid_schema": res.valid_schema,
                            "invariant_ok": res.invariant_ok,
                            "first_attempt_success": res.first_attempt_success,
                            "latency_ms": round(res.latency_ms, 2),
                            "input_tokens": res.input_tokens,
                            "output_tokens": res.output_tokens,
                            "cost_usd": round(res.cost_usd, 6),
                            "error": res.error,
                            "record": res.parsed.model_dump(mode="json") if res.parsed else None,
                        }
                        ckpt_f.write(json.dumps(row) + "\n")
                        ckpt_f.flush()
                        done_map[k_str] = row

                    first_flags.append(bool(row["first_attempt_success"]))
                    latencies.append(float(row["latency_ms"]))
                    total_cost += float(row.get("cost_usd", 0.0))
                    rec = row["record"]
                    linked_set = set(rec["linked_test_ids"]) if (rec and row["valid_schema"] and row["invariant_ok"]) else set()
                    for t in cands:
                        is_linked = t.id in linked_set
                        pair_votes[(req.id, t.id)].append(is_linked)
                        if is_linked:
                            pred_links.add((req.id, t.id))
                    if rec and row["valid_schema"] and row["invariant_ok"]:
                        head_pairs.append((len(linked_set) > 0, str(rec["suite_coverage_verdict"]).split(".")[-1]))

        lm = compute_link_metrics(gold_in_universe, pred_links)
        lm["specificity"] = _compute_specificity(gold_in_universe, pred_links, len(pair_keys))
        gold_bools = [k in gold_in_universe for k in pair_keys]
        pred_bools = [k in pred_links for k in pair_keys]
        all_true_bools = [True for _ in pair_keys]

        seed_summaries.append({
            "seed": seed,
            "checkpoint": str(ckpt_path),
            "link_metrics": lm,
            "head_agreement": compute_head_agreement(head_pairs),
            "operational": compute_operational_metrics(first_flags, total_cost, latencies),
            "mcnemar_vs_all_true_p": round(mcnemar_exact_p(gold_bools, pred_bools, all_true_bools), 4),
        })

    def _agg(values: List[float]) -> Dict[str, float]:
        if not values:
            return {"mean": 0.0, "std": 0.0}
        return {
            "mean": round(float(statistics.mean(values)), 4),
            "std": round(float(statistics.pstdev(values)), 4) if len(values) > 1 else 0.0,
        }

    majority_preds = {
        k for k, votes in pair_votes.items() if sum(1 for v in votes if v) > (len(votes) / 2.0)
    }
    maj_lm = compute_link_metrics(gold_in_universe, majority_preds)
    maj_lm["specificity"] = _compute_specificity(gold_in_universe, majority_preds, len(pair_keys))

    aggregate = {
        "dataset": dataset,
        "split": split,
        "mode": mode,
        "provider": provider,
        "model": model,
        "ablation": ablation_name,
        "retriever": retriever_name,
        "top_k": top_k,
        "num_requirements": len(reqs),
        "num_pairs": len(pair_keys),
        "gold_links_in_slice": len(gold_in_universe),
        "seeds": list(seeds),
        "aggregate_metrics": {
            "precision": _agg([s["link_metrics"]["precision"] for s in seed_summaries]),
            "recall": _agg([s["link_metrics"]["recall"] for s in seed_summaries]),
            "specificity": _agg([s["link_metrics"]["specificity"] for s in seed_summaries]),
            "f1": _agg([s["link_metrics"]["f1"] for s in seed_summaries]),
            "f2": _agg([s["link_metrics"]["f2"] for s in seed_summaries]),
            "head_agreement": _agg([s["head_agreement"] for s in seed_summaries]),
            "fasr": _agg([s["operational"]["fasr"] for s in seed_summaries]),
        },
        "majority_vote_metrics": maj_lm,
        "per_seed": seed_summaries,
    }

    agg_name = f"matrix_{mode}_{dataset}_{split}_{provider}_{safe_model}_{ablation_name}_{retriever_name}_k{top_k}_multiseed_summary.json"
    agg_path = out_dir / agg_name
    agg_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="Run UniTrace multi-model/multi-seed evaluation matrix.")
    parser.add_argument("--dataset", required=True, choices=["ebt", "easyclinic", "libest"])
    parser.add_argument("--split", default="heldout29", choices=["dev", "dev12", "heldout", "heldout29", "full"])
    parser.add_argument(
        "--provider",
        required=True,
        choices=["ollama", "openai", "anthropic", "groq", "gemini", "openrouter", "openai_compat", "mock"],
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", default="pairwise", choices=["pairwise", "suite"])
    parser.add_argument("--ablation", default="T1_T5_strict", choices=list(ABLATION_PRESETS.keys()))
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "tfidf", "lsi", "minilm"])
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated random seeds.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--out-dir", default="results/llm_runs")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    summary = run_multiseed_experiment(
        dataset=args.dataset,
        split=args.split,
        provider=args.provider,
        model=args.model,
        mode=args.mode,
        ablation_name=args.ablation,
        retriever_name=args.retriever,
        top_k=args.top_k,
        seeds=seeds,
        constrained_json=not args.unconstrained,
        base_url=args.base_url,
        out_dir=Path(args.out_dir),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
