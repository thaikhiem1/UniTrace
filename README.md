# UniTrace Replication & Experimental Package

Official source code, normalized datasets, saved LLM JSONL checkpoints, and audit scripts for:

> **UniTrace: Prompt-Driven Requirements-to-Test Traceability and Coverage Assessment with Large Language Models**  
> Tran Thai Khiem, Van Phu Thinh, Tran Dinh Sang — University of Information Technology, VNU-HCMC  
> Repository: https://github.com/thaikhiem1/UniTrace

---

## Repository Structure
- `data/parsers.py`: Stage 1 parsers normalizing EBT, EasyClinic, and LibEST into JSONL (`data/processed/`).
- `data/processed/`: Pre-parsed `ebt`, `easyclinic`, `libest` datasets, cached MiniLM shortlists (`shortlists_cache.json`), and the 51-pair `ebt_degraded_coverage_bench.jsonl`.
- `prompts/harness.py`: Modular four-tier prompt harness (`T1_base` to `T1_T4_full`) and decoupled 2-pass prompts.
- `engine/schemas.py`: Typed Pydantic schemas and Eq. (2) consistency invariant (`trace_link == False <=> coverage_verdict == NONE`).
- `engine/retriever.py`: Stage 2 lexical (`BM25`, `VSM-TF-IDF`, `VSM-LSI`) and dense (`all-MiniLM-L6-v2`) retrievers.
- `engine/llm_client.py`: Local Ollama / API inference client with strict JSON validation, 1-retry repair, token, and latency logging.
- `eval/run_ir_baselines.py`: Recomputes Table II classical IR baselines (`BM25`, `VSM-TF-IDF`, `VSM-LSI`) and `Recall@K`.
- `eval/run_tracebert_and_dense.py`: Recomputes Table II `all-MiniLM-L6-v2` retrieval and 3-fold `bert-base-uncased` cross-encoder baselines.
- `eval/run_local_llm_suite.py`: Runs local Ollama LLM experiments (`T1_base`, `decoupled`, `unitrace`, `ebt_degraded`) with JSONL checkpointing.
- `eval/compute_audit_stats.py`: Recomputes `results/paper_audit_stats.json` (Tables I–IV stats, OOS 29-req IR thresholds, parser audit, McNemar exact tests, gold-only vs. predicted req rollups, paired `EBT-Degraded` transitions).
- `results/`: Saved baseline JSON results, audit stats, and per-pair LLM checkpoints (`results/llm_runs/*_ckpt.jsonl`).
- `tests/test_unitrace_core.py`: Unit tests for the consistency invariant and evaluation metrics.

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
*Note on EasyClinic & LibEST (Section VI-A Audit): `results/ir_and_retrieval_results.json` and `results/dense_and_tracebert_results.json` reflect the audited `TestArtifact.full_text()` behavior in `engine/schemas.py`, where non-empty `title` metadata truncated EasyClinic/LibEST test bodies during scoring while leaving EBT unaffected.*

### Option C — Re-run Open-Weight LLM Experiments via Local Ollama (Tables III & IV)
Install [Ollama](https://ollama.com/) and pull the exact two models evaluated in the paper:
```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```
Clear or rename `results/llm_runs/*_ckpt.jsonl` if you want fresh inference instead of resuming checkpoints, then run:
```bash
# 1. T1 Base ablation (EBT Top-6 slice, first 12 requirements, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:1.5b --ablation T1_base --retriever minilm --top-k 6 --max-reqs 12 --unconstrained --seed 42

# 2. Decoupled 2-Pass baseline (n = 72)
python eval/run_local_llm_suite.py --task decoupled --dataset ebt --model qwen2.5:1.5b --retriever minilm --top-k 6 --max-reqs 12 --seed 42

# 3. UniTrace Full T1-T4 (Qwen2.5-1.5B, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:1.5b --ablation T1_T4_full --retriever minilm --top-k 6 --max-reqs 12 --seed 42

# 4. UniTrace Full T1-T4 (Qwen2.5-3B, n = 72)
python eval/run_local_llm_suite.py --task unitrace --dataset ebt --model qwen2.5:3b --ablation T1_T4_full --retriever minilm --top-k 6 --max-reqs 12 --seed 42

# 5. Paired EBT-Degraded transition probe (Qwen2.5-3B, n = 51)
python eval/run_local_llm_suite.py --task degraded --model qwen2.5:3b --seed 42
```
After running, regenerate the audit summary with `python eval/compute_audit_stats.py`.
