# UniTrace Replication & Experimental Package

Official source code, normalized datasets, saved LLM JSONL checkpoints, and audit scripts for:

> **UniTrace: Prompt-Driven Requirements-to-Test Traceability and Coverage Assessment with Large Language Models**  
> Truc Nguyen\*, Tran Thai Khiem, Van Phu Thinh, Tran Dinh Sang — University of Information Technology, VNU-HCMC  
> \*Corresponding author: `trucntt@uit.edu.vn`  
> Repository: https://github.com/thaikhiem1/UniTrace

---

## Repository Structure & Algorithm Mapping

```text
UniTrace/
├── data/
│   ├── parsers.py                          # Stage 1: parse EBT, EasyClinic, LibEST -> JSONL
│   └── processed/
│       ├── ebt/                            # 41 reqs, 25 tests, 51 gold links
│       ├── easyclinic/                     # 30 reqs, 63 tests, 63 gold links
│       ├── libest/                         # 52 reqs, 21 tests, 352 gold links
│       ├── shortlists_cache.json           # Cached MiniLM/BM25 shortlists
│       ├── ebt_degraded_coverage_bench.jsonl   # Paired original vs. degraded tests (n = 51)
│       ├── ebt_coverage_ground_truth.csv   # Dual human-annotated Head-2 ground truth (n = 51)
│       ├── coverage_annotation_template.csv
│       └── ebt_coverage_annotation_guide_vi.md
├── engine/
│   ├── schemas.py                          # Typed Pydantic output, Eq. (2) invariant, TestArtifact.full_text()
│   ├── retriever.py                        # Stage 2: BM25, VSM-TF-IDF, VSM-LSI, Dense (all-MiniLM-L6-v2)
│   ├── llm_client.py                       # Stage 4: Ollama/API JSON inference, 1-retry repair, token/latency logs
│   └── pipeline.py                         # Algorithm 1: run_unitrace_pipeline() & run_decoupled_baseline()
├── prompts/
│   └── harness.py                          # Stage 3: Modular 4-tier prompt harness (T1–T4) & decoupled prompts
├── eval/
│   ├── metrics.py                          # Precision, Recall, F1/F2, MLR, Recall@K, HA, Cohen's kappa
│   ├── run_ir_baselines.py                 # Recompute Table II classical IR baselines & Recall@K
│   ├── run_tracebert_and_dense.py          # Recompute Table II MiniLM & 3-fold BERT cross-encoder
│   ├── run_local_llm_suite.py              # Recompute Tables III–IV & heldout29 via local Ollama
│   ├── run_unitrace.py                     # CLI runner for single dataset/ablation runs (Algorithm 1)
│   ├── create_coverage_benchmark.py        # Generate annotation template & EBT-Degraded benchmark
│   ├── compute_audit_stats.py              # Aggregate results/paper_audit_stats.json (Tables I–IV, McNemar, rollup)
│   └── evaluate_coverage_ground_truth.py   # Compute annotator kappa & Head-2 accuracy/Macro-F1 vs. human GT
├── results/
│   ├── ir_and_retrieval_results.json       # Saved Table II classical IR results
│   ├── dense_and_tracebert_results.json    # Saved Table II MiniLM & BERT cross-encoder results
│   ├── paper_audit_stats.json              # Verified summary metrics matching paper Tables I–IV & text
│   ├── coverage_ground_truth_eval.json     # Human GT agreement & per-checkpoint Head-2 scores
│   └── llm_runs/                           # Per-pair JSONL checkpoints & summaries for EBT experiments
└── tests/
    └── test_unitrace_core.py               # Unit & regression tests (invariant, parser, splits, coverage GT)
```

### Algorithm 1 Pipeline Mapping (Paper → Code)

| Pipeline Stage | Module / Entry Point | Core Responsibility |
| :--- | :--- | :--- |
| **Stage 1: Artifact Parsing** | `data/parsers.py`, `engine/schemas.py` (`TestArtifact.full_text`) | Normalize requirements/tests (`Pre`/`Steps`/`Post` + unstructured `raw_text`) |
| **Stage 2: Adaptive Shortlisting** | `engine/retriever.py` (`build_retriever`, `retrieve_topk`) | Lexical (`BM25`, `TF-IDF`, `LSI`) & Dense (`all-MiniLM-L6-v2`) Top-$K$ candidates |
| **Stage 3: 4-Tier Prompt Harness** | `prompts/harness.py` (`build_unitrace_prompt`, `AblationConfig`) | Assemble T1 (Typed Schema), T2 (Role), T3 (Domain Rules), T4 (2-Shot + CoT) |
| **Stage 4: Constrained Inference** | `engine/llm_client.py` (`LLMClient.infer_structured`) | Single-pass LLM call, Pydantic validation, Eq. (2) check (`L=False <=> C=NONE`), 1-retry repair |
| **Stage 5: RTM, Triage & Rollup** | `engine/pipeline.py` (`run_unitrace_pipeline`) | Build `rtm_records`, HITL band (`[0.4, 0.7]`), `gaps_registry`, and requirement-level rollup |

---

## Quick Verification & Replication Guide

### Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Option A — Fast Audit Verification (Offline, ~5 seconds)
Recompute all Table I–IV metrics directly from the saved JSONL checkpoints and processed datasets:
```bash
python -m pytest -q
python eval/compute_audit_stats.py
```

### Option B — Re-run Classical IR, MiniLM, and 3-Fold BERT Baselines (Table II)
```bash
python eval/run_ir_baselines.py
python eval/run_tracebert_and_dense.py
```
*Note on EasyClinic & LibEST (Parser Fix): After updating `TestArtifact.full_text()` in `engine/schemas.py`, re-run `eval/run_ir_baselines.py` and `eval/run_tracebert_and_dense.py` to refresh `results/ir_and_retrieval_results.json` and `results/dense_and_tracebert_results.json` with full unstructured test bodies.*

### Option C — Re-run Open-Weight LLM Experiments via Local Ollama (Tables III, IV, and Held-Out Split)
Install [Ollama](https://ollama.com/) and pull the exact two models evaluated in the paper:
```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```
Clear or rename `results/llm_runs/*_ckpt.jsonl` if you want fresh inference instead of resuming checkpoints, then run:
```bash
# 1. T1 Base ablation (EBT Top-6 dev12 slice, first 12 requirements, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:1.5b --ablation T1_base --retriever minilm --top-k 6 --split dev12 --unconstrained --seed 42

# 2. Decoupled 2-Pass baseline (dev12, n = 72)
python eval/run_local_llm_suite.py --task decoupled --dataset ebt --model qwen2.5:1.5b --retriever minilm --top-k 6 --split dev12 --seed 42

# 3. UniTrace Full T1-T4 (Qwen2.5-1.5B, dev12, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:1.5b --ablation T1_T4_full --retriever minilm --top-k 6 --split dev12 --seed 42

# 4. UniTrace Full T1-T4 (Qwen2.5-3B, dev12, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:3b --ablation T1_T4_full --retriever minilm --top-k 6 --split dev12 --seed 42

# 5. Held-out 29 EBT requirements (non-prompt-dev split, n = 174)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:1.5b --ablation T1_T4_full --retriever minilm --top-k 6 --split heldout29 --seed 42
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:3b --ablation T1_T4_full --retriever minilm --top-k 6 --split heldout29 --seed 42

# 6. Paired EBT-Degraded transition probe (Qwen2.5-3B, n = 51)
python eval/run_local_llm_suite.py --task degraded --model qwen2.5:3b --seed 42
```
After running, regenerate the audit summary with `python eval/compute_audit_stats.py`.

### Option D — Human-Annotated Coverage Ground Truth Evaluation
1. Annotate `annotator_1_verdict` and `annotator_2_verdict` (`FULL` / `PARTIAL` / `NONE`) independently in `data/processed/ebt_coverage_ground_truth.csv` (see Vietnamese guide in `data/processed/ebt_coverage_annotation_guide_vi.md`), then adjudicate any disagreements in `adjudicated_verdict`.
2. Compute inter-annotator Cohen's kappa and LLM coverage accuracy/Macro-F1:
```bash
python eval/evaluate_coverage_ground_truth.py
```
