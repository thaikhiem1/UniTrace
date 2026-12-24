"""Run Dense Stage-2 Retrieval (all-MiniLM-L6-v2) and Fine-Tuned TraceBERT (bert-base-uncased) baseline."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.parsers import load_processed_dataset
from engine.retriever import DenseMiniLMRetriever
from eval.metrics import compute_link_metrics, compute_retrieval_recall_at_k


def build_tensor_dataset(
    pairs: List[Tuple[str, str, int]], tokenizer, max_len: int = 160
) -> TensorDataset:
    enc = tokenizer(
        [r for r, _, _ in pairs],
        [t for _, t, _ in pairs],
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt",
    )
    labels = torch.tensor([y for _, _, y in pairs], dtype=torch.long)
    return TensorDataset(enc["input_ids"], enc["attention_mask"], labels)


def subsample_train_pairs(
    pairs: List[Tuple[str, str, int]], neg_ratio: int = 6, seed: int = 42
) -> List[Tuple[str, str, int]]:
    pos = [p for p in pairs if p[2] == 1]
    neg = [p for p in pairs if p[2] == 0]
    cap = max(len(pos) * neg_ratio, 200)
    if len(neg) > cap:
        rng = random.Random(seed)
        neg = rng.sample(neg, cap)
    combined = pos + neg
    random.Random(seed).shuffle(combined)
    return combined


def train_and_eval_cross_encoder(
    train_pairs: List[Tuple[str, str, int]],
    eval_pairs: List[Tuple[str, str, int, str, str]],
    tokenizer,
    model_name: str = "bert-base-uncased",
    epochs: int = 3,
    batch_size: int = 12,
    lr: float = 3e-5,
    seed: int = 42,
) -> Set[Tuple[str, str]]:
    torch.manual_seed(seed)
    random.seed(seed)
    train_pairs = subsample_train_pairs(train_pairs, neg_ratio=6, seed=seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    pos_cnt = sum(1 for _, _, y in train_pairs if y == 1)
    neg_cnt = max(1, len(train_pairs) - pos_cnt)
    pos_weight = min(8.0, neg_cnt / max(1, pos_cnt))
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    tr_ds = build_tensor_dataset(train_pairs, tokenizer)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, pin_memory=use_cuda)

    model.train()
    for _ in range(epochs):
        for input_ids, attention_mask, labels in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    ev_ds = build_tensor_dataset([(r, t, y) for (r, t, y, _, _) in eval_pairs], tokenizer)
    ev_loader = DataLoader(ev_ds, batch_size=64, shuffle=False, pin_memory=use_cuda)
    model.eval()
    probs: List[float] = []
    with torch.no_grad():
        for input_ids, attention_mask, _ in ev_loader:
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(
                    input_ids=input_ids.to(device, non_blocking=True),
                    attention_mask=attention_mask.to(device, non_blocking=True),
                ).logits
            probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())

    preds: Set[Tuple[str, str]] = set()
    for (_, _, _, rid, tid), p in zip(eval_pairs, probs):
        if p >= 0.5:
            preds.add((rid, tid))

    del model
    if use_cuda:
        torch.cuda.empty_cache()
    return preds


def run_dense_retrieval(datasets=("ebt", "easyclinic", "libest"), k_values=(5, 10, 15, 20)):
    ret = DenseMiniLMRetriever()
    out = []
    for ds in datasets:
        reqs, tests, gold_links = load_processed_dataset(ds)
        for k in k_values:
            if k > len(tests):
                continue
            sl = ret.retrieve_topk(reqs, tests, k=k)
            sl_ids = {rid: [(t.id, s) for t, s in cands] for rid, cands in sl.items()}
            rec = {"dataset": ds, "retriever": ret.name, "k": k, **compute_retrieval_recall_at_k(gold_links, sl_ids)}
            out.append(rec)
    return out


def save_progress(out_path: Path, data: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    out_path = Path("results/dense_and_tracebert_results.json")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running Dense + TraceBERT (Pre-tokenized FP16) on: {device_name}", flush=True)

    dense_res = run_dense_retrieval()
    data = {
        "dense_recall_at_k": dense_res,
        "tracebert": {"device": device_name, "in_domain": [], "cross_domain": []},
    }
    save_progress(out_path, data)
    print("Dense retrieval saved.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    datasets = ("ebt", "easyclinic", "libest")
    ds_cache = {ds: load_processed_dataset(ds) for ds in datasets}

    # 1. In-domain 3-fold CV grouped by Requirement ID (zero requirement leakage)
    for ds in datasets:
        reqs, tests, gold = ds_cache[ds]
        t_start = time.perf_counter()
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        all_preds: Set[Tuple[str, str]] = set()

        for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(reqs)):
            tr_reqs = [reqs[i] for i in tr_idx]
            te_reqs = [reqs[i] for i in te_idx]
            tr_pairs = [(r.full_text(), t.full_text(), 1 if (r.id, t.id) in gold else 0) for r in tr_reqs for t in tests]
            te_pairs = [(r.full_text(), t.full_text(), 1 if (r.id, t.id) in gold else 0, r.id, t.id) for r in te_reqs for t in tests]
            fold_preds = train_and_eval_cross_encoder(tr_pairs, te_pairs, tokenizer, epochs=3, seed=42 + fold_idx)
            all_preds |= fold_preds
            print(f"  [{ds}] fold {fold_idx+1}/3 done ({time.perf_counter()-t_start:.1f}s)", flush=True)

        elapsed_s = round(time.perf_counter() - t_start, 2)
        metrics = compute_link_metrics(gold, all_preds)
        res = {"dataset": ds, "model": "TraceBERT (bert-base-uncased)", "cv_folds": 3, "time_s": elapsed_s, **metrics}
        print("In-domain TraceBERT:", res, flush=True)
        data["tracebert"]["in_domain"].append(res)
        save_progress(out_path, data)

    # 2. Cross-domain Zero-Shot Transfer
    for src_ds, tgt_ds in [("ebt", "easyclinic"), ("ebt", "libest"), ("easyclinic", "ebt")]:
        t0 = time.perf_counter()
        s_reqs, s_tests, s_gold = ds_cache[src_ds]
        t_reqs, t_tests, t_gold = ds_cache[tgt_ds]
        tr_pairs = [(r.full_text(), t.full_text(), 1 if (r.id, t.id) in s_gold else 0) for r in s_reqs for t in s_tests]
        te_pairs = [(r.full_text(), t.full_text(), 1 if (r.id, t.id) in t_gold else 0, r.id, t.id) for r in t_reqs for t in t_tests]
        preds = train_and_eval_cross_encoder(tr_pairs, te_pairs, tokenizer, epochs=3, seed=42)
        metrics = compute_link_metrics(t_gold, preds)
        res = {"train_dataset": src_ds, "test_dataset": tgt_ds, "model": "TraceBERT (bert-base-uncased)", "time_s": round(time.perf_counter()-t0, 2), **metrics}
        print("Cross-domain TraceBERT:", res, flush=True)
        data["tracebert"]["cross_domain"].append(res)
        save_progress(out_path, data)

    print(f"Saved ALL Dense & TraceBERT results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
