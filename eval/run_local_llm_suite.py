"""Run real local Ollama LLM experiments (RQ1-RQ4, Ablation Tier 1-4, Decoupled, EBT-Degraded) with checkpointing."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset
from engine.llm_client import LLMClient
from engine.retriever import build_retriever
from engine.schemas import (
    CoverageOnlyRecord,
    LinkOnlyRecord,
    RequirementArtifact,
    TestArtifact,
    UniTraceRecord,
)
from eval.metrics import (
    compute_head_agreement,
    compute_link_metrics,
    compute_operational_metrics,
    mcnemar_exact_p,
)
from prompts.harness import (
    AblationConfig,
    build_coverage_only_prompt,
    build_link_only_prompt,
    build_unitrace_prompt,
)

ABLATION_PRESETS = {
    "T1_base": AblationConfig(True, False, False, False),
    "T1_T2_role": AblationConfig(True, True, False, False),
    "T1_T2_T3_domain": AblationConfig(True, True, True, False),
    "T1_T4_full": AblationConfig(True, True, True, True),
}


def get_candidate_pairs(
    dataset: str,
    retriever_name: str,
    top_k: int,
    max_reqs: int = 0,
    split: str = "full",
) -> Tuple[List[Tuple[RequirementArtifact, TestArtifact]], Set[Tuple[str, str]]]:
    reqs, tests, gold_links = load_processed_dataset(dataset)
    if split == "dev12":
        reqs = reqs[:12]
    elif split == "heldout29":
        reqs = reqs[12:]
    elif max_reqs > 0:
        reqs = reqs[:max_reqs]

    active_rids = {r.id for r in reqs}
    gold_links = {(r, t) for (r, t) in gold_links if r in active_rids}

    if top_k <= 0 or top_k >= len(tests):
        pairs = [(r, t) for r in reqs for t in tests]
    else:
        cache_path = Path("data/processed/shortlists_cache.json")
        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if dataset in cache and retriever_name in cache[dataset]:
                tmap = {t.id: t for t in tests}
                pairs = []
                for r in reqs:
                    for tid in cache[dataset][retriever_name][r.id][:top_k]:
                        pairs.append((r, tmap[tid]))
                return pairs, gold_links
        ret = build_retriever(retriever_name)
        sl = ret.retrieve_topk(reqs, tests, k=top_k)
        pairs = [(r, t) for r in reqs for (t, _) in sl[r.id]]
    return pairs, gold_links


def _build_split_prefix(dataset: str, split: str) -> str:
    return f"{dataset}_heldout29" if split == "heldout29" else dataset


def _compute_specificity(
    gold_links: Set[Tuple[str, str]],
    pred_links: Set[Tuple[str, str]],
    eval_pairs: Set[Tuple[str, str]],
) -> float:
    gold_in_slice = gold_links & eval_pairs
    fp = len(pred_links - gold_in_slice)
    tn = len(eval_pairs - gold_in_slice - pred_links)
    return round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0


def run_unitrace_config(
    dataset: str,
    model: str,
    ablation_name: str,
    retriever_name: str,
    top_k: int,
    constrained_json: bool = True,
    seed: int = 42,
    max_reqs: int = 0,
    split: str = "full",
    out_dir: Path = Path("results/llm_runs"),
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "constrained" if constrained_json else "unconstrained"
    ds_tag = _build_split_prefix(dataset, split)
    tag = f"unitrace_{ds_tag}_{model.replace(':', '_')}_{ablation_name}_{retriever_name}_k{top_k}_{mode_tag}_s{seed}"
    ckpt_path = out_dir / f"{tag}_ckpt.jsonl"
    summary_path = out_dir / f"{tag}_summary.json"

    pairs, gold_links = get_candidate_pairs(dataset, retriever_name, top_k, max_reqs=max_reqs, split=split)
    cfg = ABLATION_PRESETS[ablation_name]
    llm = LLMClient(
        provider="ollama",
        model=model,
        temperature=0.1,
        seed=seed,
        constrained_json=constrained_json,
        max_retries=1,
        timeout=120.0,
    )

    done_map: Dict[Tuple[str, str], dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[(obj["requirement_id"], obj["test_id"])] = obj

    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        for idx, (req, test) in enumerate(pairs, 1):
            key = (req.id, test.id)
            if key in done_map:
                continue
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
                "error": res.error,
                "record": res.parsed.model_dump(mode="json") if res.parsed else None,
            }
            ckpt_f.write(json.dumps(row) + "\n")
            ckpt_f.flush()
            done_map[key] = row
            if idx % 25 == 0:
                print(f"[{tag}] {idx}/{len(pairs)} done (last {res.latency_ms:.0f}ms)")

    pred_links: Set[Tuple[str, str]] = set()
    head_pairs: List[Tuple[bool, str]] = []
    first_flags: List[bool] = []
    latencies: List[float] = []
    verdicts = {"FULL": 0, "PARTIAL": 0, "NONE": 0}
    hitl_count = 0
    gaps_count = 0
    fallbacks = 0

    for req, test in pairs:
        row = done_map[(req.id, test.id)]
        first_flags.append(bool(row["first_attempt_success"]))
        latencies.append(float(row["latency_ms"]))
        rec = row["record"]
        if rec and row["valid_schema"] and row["invariant_ok"]:
            link = bool(rec["trace_link"])
            cov = str(rec["coverage_verdict"]).split(".")[-1]
            if link:
                pred_links.add((req.id, test.id))
            head_pairs.append((link, cov))
            if cov in verdicts:
                verdicts[cov] += 1
            if 0.4 <= float(rec["confidence_score"]) <= 0.7:
                hitl_count += 1
            if cov == "PARTIAL" or rec.get("identified_gaps"):
                gaps_count += 1
        else:
            fallbacks += 1

    eval_pairs = {(r.id, t.id) for r, t in pairs}
    summary = {
        "tag": tag,
        "dataset": dataset,
        "split": split,
        "model": model,
        "ablation": ablation_name,
        "retriever": retriever_name,
        "top_k": top_k,
        "num_pairs_evaluated": len(pairs),
        "constrained_json": constrained_json,
        "seed": seed,
        "link_metrics": {
            **compute_link_metrics(gold_links, pred_links),
            "specificity": _compute_specificity(gold_links, pred_links, eval_pairs),
        },
        "slice_link_metrics": compute_link_metrics(gold_links & eval_pairs, pred_links),
        "head_agreement": compute_head_agreement(head_pairs),
        "operational": compute_operational_metrics(first_flags, 0.0, latencies),
        "verdict_counts": verdicts,
        "hitl_triage_count": hitl_count,
        "gaps_flagged_count": gaps_count,
        "fallbacks_count": fallbacks,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2))
    return summary


def run_decoupled_config(
    dataset: str,
    model: str,
    retriever_name: str,
    top_k: int,
    seed: int = 42,
    max_reqs: int = 0,
    split: str = "full",
    out_dir: Path = Path("results/llm_runs"),
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_tag = _build_split_prefix(dataset, split)
    tag = f"decoupled_{ds_tag}_{model.replace(':', '_')}_{retriever_name}_k{top_k}_s{seed}"
    ckpt_path = out_dir / f"{tag}_ckpt.jsonl"
    summary_path = out_dir / f"{tag}_summary.json"

    pairs, gold_links = get_candidate_pairs(dataset, retriever_name, top_k, max_reqs=max_reqs, split=split)
    llm = LLMClient(
        provider="ollama",
        model=model,
        temperature=0.1,
        seed=seed,
        constrained_json=True,
        max_retries=1,
        timeout=120.0,
    )

    done_map: Dict[Tuple[str, str], dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[(obj["requirement_id"], obj["test_id"])] = obj

    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        for idx, (req, test) in enumerate(pairs, 1):
            key = (req.id, test.id)
            if key in done_map:
                continue
            s_l, u_l = build_link_only_prompt(req, test, domain=dataset)
            res_l = llm.infer_structured(s_l, u_l, LinkOnlyRecord, check_invariant=False)
            s_c, u_c = build_coverage_only_prompt(req, test, domain=dataset)
            res_c = llm.infer_structured(s_c, u_c, CoverageOnlyRecord, check_invariant=False)

            row = {
                "requirement_id": req.id,
                "test_id": test.id,
                "fas_link": res_l.first_attempt_success,
                "fas_cov": res_c.first_attempt_success,
                "latency_ms": round(res_l.latency_ms + res_c.latency_ms, 2),
                "trace_link": res_l.parsed.trace_link if isinstance(res_l.parsed, LinkOnlyRecord) else None,
                "coverage_verdict": res_c.parsed.coverage_verdict.value if isinstance(res_c.parsed, CoverageOnlyRecord) else None,
            }
            ckpt_f.write(json.dumps(row) + "\n")
            ckpt_f.flush()
            done_map[key] = row
            if idx % 25 == 0:
                print(f"[{tag}] {idx}/{len(pairs)} done")

    pred_links: Set[Tuple[str, str]] = set()
    head_pairs: List[Tuple[bool, str]] = []
    first_flags: List[bool] = []
    latencies: List[float] = []

    for req, test in pairs:
        row = done_map[(req.id, test.id)]
        first_flags.extend([bool(row["fas_link"]), bool(row["fas_cov"])])
        latencies.append(float(row["latency_ms"]))
        if row["trace_link"] is not None and row["coverage_verdict"] is not None:
            if row["trace_link"]:
                pred_links.add((req.id, test.id))
            head_pairs.append((bool(row["trace_link"]), str(row["coverage_verdict"])))

    eval_pairs = {(r.id, t.id) for r, t in pairs}
    summary = {
        "tag": tag,
        "dataset": dataset,
        "split": split,
        "model": model,
        "num_pairs_evaluated": len(pairs),
        "link_metrics": {
            **compute_link_metrics(gold_links, pred_links),
            "specificity": _compute_specificity(gold_links, pred_links, eval_pairs),
        },
        "slice_link_metrics": compute_link_metrics(gold_links & eval_pairs, pred_links),
        "head_agreement": compute_head_agreement(head_pairs),
        "operational": compute_operational_metrics(first_flags, 0.0, latencies),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DECOUPLED SUMMARY:", json.dumps(summary, indent=2))
    return summary


def run_ebt_degraded_eval(model: str, seed: int = 42, out_dir: Path = Path("results/llm_runs")) -> Dict[str, object]:
    """Evaluate Head 2 sensitivity on 51 original positive pairs vs 51 degraded EBT pairs (with checkpointing)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = Path("data/processed/ebt_degraded_coverage_bench.jsonl")
    items = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ckpt_path = out_dir / f"ebt_degraded_{model.replace(':', '_')}_ckpt.jsonl"

    done_map: Dict[Tuple[str, str], dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[(obj["requirement_id"], obj["test_id"])] = obj

    llm = LLMClient(
        provider="ollama",
        model=model,
        temperature=0.1,
        seed=seed,
        constrained_json=True,
        max_retries=1,
        timeout=120.0,
    )
    cfg = ABLATION_PRESETS["T1_T4_full"]

    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        for idx, it in enumerate(items, 1):
            req = RequirementArtifact(id=it["requirement_id"], text=it["requirement_text"], domain="ebt")
            orig_tid = it["test_id"].replace("_degraded", "")
            if (req.id, orig_tid) in done_map:
                continue
            t_orig = TestArtifact(id=orig_tid, raw_text=it["original_test_text"])
            t_deg = TestArtifact(id=it["test_id"], raw_text=it["degraded_test_text"])

            s1, u1 = build_unitrace_prompt(req, t_orig, domain="ebt", config=cfg)
            r1 = llm.infer_structured(s1, u1, UniTraceRecord, check_invariant=True)
            v1 = r1.parsed.coverage_verdict.value if (r1.valid_schema and r1.invariant_ok and r1.parsed) else "INVALID"

            s2, u2 = build_unitrace_prompt(req, t_deg, domain="ebt", config=cfg)
            r2 = llm.infer_structured(s2, u2, UniTraceRecord, check_invariant=True)
            v2 = r2.parsed.coverage_verdict.value if (r2.valid_schema and r2.invariant_ok and r2.parsed) else "INVALID"

            rec = {
                "requirement_id": req.id,
                "test_id": orig_tid,
                "original_verdict": v1,
                "degraded_verdict": v2,
                "degraded_gaps": r2.parsed.identified_gaps if r2.parsed else [],
            }
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            done_map[(req.id, orig_tid)] = rec
            if idx % 10 == 0:
                print(f"[EBT-Degraded] {idx}/{len(items)} done", flush=True)

    orig_verdicts = {"FULL": 0, "PARTIAL": 0, "NONE": 0, "INVALID": 0}
    deg_verdicts = {"FULL": 0, "PARTIAL": 0, "NONE": 0, "INVALID": 0}
    deg_with_gaps = 0
    records = []
    for it in items:
        orig_tid = it["test_id"].replace("_degraded", "")
        rec = done_map[(it["requirement_id"], orig_tid)]
        orig_verdicts[rec["original_verdict"]] += 1
        deg_verdicts[rec["degraded_verdict"]] += 1
        if rec["degraded_gaps"]:
            deg_with_gaps += 1
        records.append(rec)

    out = {
        "model": model,
        "total_pairs": len(items),
        "original_positive_verdicts": orig_verdicts,
        "degraded_verdicts": deg_verdicts,
        "degraded_partial_or_none_rate": round((deg_verdicts["PARTIAL"] + deg_verdicts["NONE"]) / len(items), 4),
        "degraded_partial_exact_rate": round(deg_verdicts["PARTIAL"] / len(items), 4),
        "degraded_with_gaps_rate": round(deg_with_gaps / len(items), 4),
        "samples": records[:10],
    }
    (out_dir / f"ebt_degraded_{model.replace(':', '_')}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EBT-DEGRADED SUMMARY:", json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["unitrace", "decoupled", "degraded"])
    parser.add_argument("--dataset", default="ebt")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--ablation", default="T1_T4_full")
    parser.add_argument("--retriever", default="minilm")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--max-reqs", type=int, default=0)
    parser.add_argument("--split", default="full", choices=["full", "dev12", "heldout29"])
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.task == "unitrace":
        run_unitrace_config(
            dataset=args.dataset,
            model=args.model,
            ablation_name=args.ablation,
            retriever_name=args.retriever,
            top_k=args.top_k,
            constrained_json=not args.unconstrained,
            seed=args.seed,
            max_reqs=args.max_reqs,
            split=args.split,
        )
    elif args.task == "decoupled":
        run_decoupled_config(
            dataset=args.dataset,
            model=args.model,
            retriever_name=args.retriever,
            top_k=args.top_k,
            seed=args.seed,
            max_reqs=args.max_reqs,
            split=args.split,
        )
    else:
        run_ebt_degraded_eval(model=args.model, seed=args.seed)


if __name__ == "__main__":
    main()
