# UniTrace Replication & Experimental Package

Official source code, normalized datasets, saved LLM JSONL checkpoints, and audit scripts for:

> **UniTrace: Prompt-Driven Requirements-to-Test Traceability and Coverage Assessment with Large Language Models**  
> Truc Nguyen\*, Tran Thai Khiem, Van Phu Thinh, Tran Dinh Sang — University of Information Technology, VNU-HCMC  
> \*Corresponding author: `trucntt@uit.edu.vn`  
> Repository: https://github.com/thaikhiem1/UniTrace

---

## Repository Structure
- `data/parsers.py`: Stage 1 parsers normalizing EBT, EasyClinic, and LibEST into JSONL (`data/processed/`).
- `data/processed/`: Pre-parsed `ebt`, `easyclinic`, `libest` datasets, cached MiniLM shortlists (`shortlists_cache.json`), `ebt_degraded_coverage_bench.jsonl`, and EBT coverage ground truth artifacts (`ebt_coverage_ground_truth.csv`, `ebt_coverage_annotation_guide_vi.md`).
- `prompts/harness.py`: Modular four-tier prompt harness (`T1_base` to `T1_T4_full`) and decoupled 2-pass prompts.
- `engine/schemas.py`: Typed Pydantic schemas, Eq. (2) consistency invariant (`trace_link == False <=> coverage_verdict == NONE`), and fixed `TestArtifact.full_text()` preserving unstructured `raw_text` bodies.
- `engine/retriever.py`: Stage 2 lexical (`BM25`, `VSM-TF-IDF`, `VSM-LSI`) and dense (`all-MiniLM-L6-v2`) retrievers.
- `engine/llm_client.py`: Local Ollama / API inference client with strict JSON validation, 1-retry repair, token, and latency logging.
- `eval/run_ir_baselines.py`: Recomputes Table II classical IR baselines (`BM25`, `VSM-TF-IDF`, `VSM-LSI`) and `Recall@K`.
- `eval/run_tracebert_and_dense.py`: Recomputes Table II `all-MiniLM-L6-v2` retrieval and 3-fold `bert-base-uncased` cross-encoder baselines.
- `eval/run_local_llm_suite.py`: Runs local Ollama LLM experiments (`T1_base`, `decoupled`, `unitrace`, `ebt_degraded`) with JSONL checkpointing across `dev12` and `heldout29` splits (`--split`).
- `eval/compute_audit_stats.py`: Recomputes `results/paper_audit_stats.json` (Tables I–IV stats, before/after parser fix audit, `heldout29` `n=174` OOS IR & LLM stats, McNemar exact tests, rollups, paired `EBT-Degraded` transitions).
- `eval/evaluate_coverage_ground_truth.py`: Computes inter-annotator agreement (Cohen's $\kappa$) and scores LLM coverage verdicts against human-adjudicated labels.
- `results/`: Saved baseline JSON results, audit stats, and per-pair LLM checkpoints (`results/llm_runs/*_ckpt.jsonl`).
- `tests/test_unitrace_core.py`: Unit & regression tests for consistency invariant, parser full-text handling, disjoint EBT splits, and coverage ground-truth scoring.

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
