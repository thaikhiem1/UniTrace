"""Run UniTrace, Tier 1-4 Ablation, and Decoupled Single-Task LLM baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset
from engine.llm_client import LLMClient
from engine.pipeline import run_decoupled_baseline, run_unitrace_pipeline
from eval.metrics import (
    compute_head_agreement,
    compute_link_metrics,
    compute_operational_metrics,
)
from prompts.harness import AblationConfig


ABLATION_PRESETS = {
    "T1_base": AblationConfig(True, False, False, False),
    "T1_T2_role": AblationConfig(True, True, False, False),
    "T1_T2_T3_domain": AblationConfig(True, True, True, False),
    "T1_T4_full": AblationConfig(True, True, True, True),
}


def main():
    parser = argparse.ArgumentParser(description="Run UniTrace empirical evaluation.")
    parser.add_argument("--dataset", required=True, choices=["ebt", "easyclinic", "libest"])
    parser.add_argument("--provider", required=True, choices=["gemini", "groq", "openai", "ollama"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", default="unitrace", choices=["unitrace", "decoupled"])
    parser.add_argument("--ablation", default="T1_T4_full", choices=list(ABLATION_PRESETS.keys()))
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "tfidf", "lsi"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-reqs", type=int, default=0, help="0 means run all requirements.")
    parser.add_argument("--unconstrained", action="store_true", help="Disable JSON mode to measure raw FASR.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reqs, tests, gold_links = load_processed_dataset(args.dataset)
    if args.max_reqs > 0:
        reqs = reqs[: args.max_reqs]
        active_rids = {r.id for r in reqs}
        gold_links = {(r, t) for (r, t) in gold_links if r in active_rids}

    llm = LLMClient(
        provider=args.provider,
        model=args.model,
        temperature=0.1,
        seed=args.seed,
        constrained_json=not args.unconstrained,
    )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "unitrace":
        cfg = ABLATION_PRESETS[args.ablation]
        out = run_unitrace_pipeline(
            reqs=reqs,
            tests=tests,
            llm=llm,
            domain=args.dataset,
            retriever_name=args.retriever,
            top_k=args.top_k,
            ablation=cfg,
        )
        pred_links = {(r.requirement_id, r.test_id) for r in out.rtm_records if r.trace_link}
        head_pairs = [(r.trace_link, r.coverage_verdict.value) for r in out.rtm_records]

        summary = {
            "mode": "unitrace",
            "ablation": cfg.name,
            "dataset": args.dataset,
            "provider": args.provider,
            "model": args.model,
            "retriever": args.retriever,
            "top_k": args.top_k,
            "constrained_json": not args.unconstrained,
            "seed": args.seed,
            "link_metrics": compute_link_metrics(gold_links, pred_links),
            "head_agreement": compute_head_agreement(head_pairs),
            "operational": compute_operational_metrics(
                out.first_attempt_flags, out.total_cost_usd, out.latencies_ms
            ),
            "hitl_triage_count": len(out.hitl_triage),
            "gaps_flagged_count": len(out.gaps_registry),
            "fallbacks_count": len(out.fallbacks),
        }
        tag = f"unitrace_{args.dataset}_{args.model.replace('/', '_')}_{cfg.name}_seed{args.seed}"
        (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / f"{tag}_records.jsonl").write_text(
            "\n".join(r.model_dump_json() for r in out.rtm_records), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
    else:
        dec = run_decoupled_baseline(
            reqs=reqs,
            tests=tests,
            llm=llm,
            domain=args.dataset,
            retriever_name=args.retriever,
            top_k=args.top_k,
        )
        summary = {
            "mode": "decoupled",
            "dataset": args.dataset,
            "provider": args.provider,
            "model": args.model,
            "retriever": args.retriever,
            "top_k": args.top_k,
            "seed": args.seed,
            "link_metrics": compute_link_metrics(gold_links, dec["predicted_links"]),
            "head_agreement": compute_head_agreement(dec["head_pairs"]),
            "operational": compute_operational_metrics(
                dec["first_attempt_flags"], dec["total_cost_usd"], dec["latencies_ms"]
            ),
        }
        tag = f"decoupled_{args.dataset}_{args.model.replace('/', '_')}_seed{args.seed}"
        (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
