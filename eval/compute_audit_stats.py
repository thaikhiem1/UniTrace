"""Compute verified secondary audit statistics from existing processed datasets and JSONL checkpoints."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    return [t.lower() for t in TOKEN_RE.findall(spaced) if len(t) > 1]


def full_text_req(r: dict) -> str:
    return f"{r['title']}\n{r['text']}".strip() if r.get("title") else r["text"].strip()


def full_text_test_legacy(t: dict) -> str:
    """Pre-fix TestArtifact.full_text() behavior audited in Section VI-A."""
    parts = [p for p in [t.get("title", ""), t.get("preconditions", ""), t.get("steps", ""), t.get("expected", "")] if p]
    return "\n".join(parts).strip() if parts else t["raw_text"].strip()


def full_text_test(t: dict) -> str:
    """Fixed TestArtifact.full_text() preserving raw_text when structured fields are absent."""
    structured = [p for p in [t.get("preconditions", ""), t.get("steps", ""), t.get("expected", "")] if p]
    if structured:
        parts = ([t["title"]] if t.get("title") else []) + structured
        return "\n".join(parts).strip()
    raw = t.get("raw_text", "").strip()
    title = t.get("title", "").strip()
    if raw:
        if title and title not in raw:
            return f"{title}\n{raw}"
        return raw
    return title


def compute_metrics(gold: Set[Tuple[str, str]], preds: Set[Tuple[str, str]], universe_size: int) -> Dict[str, object]:
    tp = len(gold & preds)
    fp = len(preds - gold)
    fn = len(gold - preds)
    tn = universe_size - tp - fp - fn
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    f2 = (5 * p * r / (4 * p + r)) if (4 * p + r) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "specificity": round(spec, 4),
        "specificity_pct": round(spec * 100.0, 1),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
    }


def mcnemar_exact(keys: List[Tuple[str, str]], gold: Set[Tuple[str, str]], pa: Dict[Tuple[str, str], bool], pb: Dict[Tuple[str, str], bool]) -> Dict[str, object]:
    b = sum(1 for k in keys if (pa[k] == (k in gold)) and (pb[k] != (k in gold)))
    c = sum(1 for k in keys if (pa[k] != (k in gold)) and (pb[k] == (k in gold)))
    n = b + c
    if n == 0:
        return {"p_value": 1.0, "b": b, "c": c}
    m = min(b, c)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, m + 1))
    return {"p_value": round(min(1.0, p), 4), "b": b, "c": c}


def tfidf_matrix(reqs: List[dict], tests: List[dict], text_fn=full_text_test) -> np.ndarray:
    docs = [tokenize(full_text_req(r)) for r in reqs] + [tokenize(text_fn(t)) for t in tests]
    n_docs = len(docs)
    df = Counter(tok for d in docs for tok in set(d))
    vocab = sorted(df.keys())
    vidx = {w: i for i, w in enumerate(vocab)}
    idf = np.array([math.log((1 + n_docs) / (1 + df[w])) + 1.0 for w in vocab])
    mat_x = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for ri, d in enumerate(docs):
        for w, c in Counter(d).items():
            mat_x[ri, vidx[w]] = c * idf[vidx[w]]
        nrm = np.linalg.norm(mat_x[ri])
        if nrm > 0:
            mat_x[ri] /= nrm
    return mat_x[: len(reqs)] @ mat_x[len(reqs) :].T


def bm25_matrix(reqs: List[dict], tests: List[dict], text_fn=full_text_test) -> np.ndarray:
    corpus = [tokenize(text_fn(t)) for t in tests]
    n_t = len(corpus)
    dl = np.array([len(d) for d in corpus], dtype=np.float64)
    avgdl = float(dl.mean())
    df_b = Counter(tok for d in corpus for tok in set(d))
    raw_idf = {w: math.log(n_t - df_b[w] + 0.5) - math.log(df_b[w] + 0.5) for w in df_b}
    avg_idf = sum(raw_idf.values()) / len(raw_idf)
    idf_b = {w: (v if v >= 0 else 0.25 * avg_idf) for w, v in raw_idf.items()}
    tfs = [Counter(d) for d in corpus]
    mat = np.zeros((len(reqs), n_t), dtype=np.float64)
    for i, r in enumerate(reqs):
        for w in tokenize(full_text_req(r)):
            if w in idf_b:
                f = np.array([tfs[j].get(w, 0) for j in range(n_t)], dtype=np.float64)
                mat[i] += idf_b[w] * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / avgdl))
    return mat


def _best_f2_full_matrix(reqs: List[dict], tests: List[dict], gold: Set[Tuple[str, str]], mat: np.ndarray) -> Dict[str, object]:
    flat = np.sort(np.unique(mat.ravel()))
    thresholds = np.quantile(flat, np.linspace(0.5, 0.995, 80)) if len(flat) > 80 else flat
    best = None
    for thr in thresholds:
        if thr <= 0.0:
            continue
        preds = {(reqs[i]["id"], tests[j]["id"]) for i in range(len(reqs)) for j in range(len(tests)) if mat[i, j] >= thr}
        m = compute_metrics(gold, preds, len(reqs) * len(tests))
        if best is None or m["f2"] > best["f2"]:
            best = {"threshold": round(float(thr), 4), **m}
    return best or compute_metrics(gold, set(), len(reqs) * len(tests))


def main():
    cache = json.loads(Path("data/processed/shortlists_cache.json").read_text(encoding="utf-8"))

    # 1. Compute R@6 across all 3 benchmarks for Table II + before/after parser full_text audit
    recall_at_6: Dict[str, Dict[str, float]] = {}
    parser_audit: Dict[str, Dict[str, object]] = {}
    parser_fix_comparison: Dict[str, Dict[str, object]] = {}
    mats_cache: Dict[str, Tuple[List[dict], List[dict], Set[Tuple[str, str]], np.ndarray, np.ndarray]] = {}

    for ds in ("ebt", "easyclinic", "libest"):
        reqs = [json.loads(l) for l in Path(f"data/processed/{ds}/requirements.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        tests = [json.loads(l) for l in Path(f"data/processed/{ds}/tests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        gold = {(g["requirement_id"], g["test_id"]) for g in map(json.loads, Path(f"data/processed/{ds}/gold_links.jsonl").read_text(encoding="utf-8").splitlines()) if g}

        mb_leg = bm25_matrix(reqs, tests, text_fn=full_text_test_legacy)
        mt_leg = tfidf_matrix(reqs, tests, text_fn=full_text_test_legacy)
        r6_bm_leg = len(gold & {(reqs[i]["id"], tests[j]["id"]) for i in range(len(reqs)) for j in np.argsort(-mb_leg[i])[:6]}) / len(gold)
        r6_tf_leg = len(gold & {(reqs[i]["id"], tests[j]["id"]) for i in range(len(reqs)) for j in np.argsort(-mt_leg[i])[:6]}) / len(gold)

        mb = bm25_matrix(reqs, tests, text_fn=full_text_test)
        mt = tfidf_matrix(reqs, tests, text_fn=full_text_test)
        mats_cache[ds] = (reqs, tests, gold, mb, mt)

        r6_bm = len(gold & {(reqs[i]["id"], tests[j]["id"]) for i in range(len(reqs)) for j in np.argsort(-mb[i])[:6]}) / len(gold)
        r6_tf = len(gold & {(reqs[i]["id"], tests[j]["id"]) for i in range(len(reqs)) for j in np.argsort(-mt[i])[:6]}) / len(gold)
        sl_m = cache[ds]["minilm"]
        r6_ml = len(gold & {(r["id"], tid) for r in reqs for tid in sl_m[r["id"]][:6]}) / len(gold)
        recall_at_6[ds] = {
            "BM25": round(r6_bm, 4),
            "VSM-TF-IDF": round(r6_tf, 4),
            "Dense": round(r6_ml, 4),
        }

        title_only = sum(1 for t in tests if t.get("title") and not (t.get("preconditions") or t.get("steps") or t.get("expected")))
        parser_audit[ds] = {
            "num_tests": len(tests),
            "title_only_tests": title_only,
            "avg_full_text_chars": sum(len(full_text_test(t)) for t in tests) // len(tests),
            "avg_raw_text_chars": sum(len(t["raw_text"]) for t in tests) // len(tests),
            "zero_score_pct": round(float(np.mean(mb == 0)) * 100.0, 2),
            "zero_score_pairs": int(np.sum(mb == 0)),
            "nonzero_pairs": int(np.sum(mb > 0)),
            "total_pairs": int(mb.size),
        }
        parser_fix_comparison[ds] = {
            "before_fix": {
                "avg_full_text_chars": sum(len(full_text_test_legacy(t)) for t in tests) // len(tests),
                "zero_score_pct": round(float(np.mean(mb_leg == 0)) * 100.0, 2),
                "bm25_r6": round(r6_bm_leg, 4),
                "tfidf_r6": round(r6_tf_leg, 4),
                "bm25_best_f2": _best_f2_full_matrix(reqs, tests, gold, mb_leg),
            },
            "after_fix": {
                "avg_full_text_chars": sum(len(full_text_test(t)) for t in tests) // len(tests),
                "zero_score_pct": round(float(np.mean(mb == 0)) * 100.0, 2),
                "bm25_r6": round(r6_bm, 4),
                "tfidf_r6": round(r6_tf, 4),
                "bm25_best_f2": _best_f2_full_matrix(reqs, tests, gold, mb),
            },
        }

    # 2. EBT slice n=72 exact universe & out-of-sample thresholds tuned ONLY on remaining 29 reqs
    e_reqs, e_tests, e_gold, mb_ebt, mt_ebt = mats_cache["ebt"]
    sl_minilm = cache["ebt"]["minilm"]
    top6_all = {(r["id"], tid) for r in e_reqs for tid in sl_minilm[r["id"]][:6]}
    full_ebt_r6 = round(len(e_gold & top6_all) / len(e_gold), 4)

    reqs12, reqs29 = e_reqs[:12], e_reqs[12:]
    r12_ids = [r["id"] for r in reqs12]
    gold12 = {(r, t) for (r, t) in e_gold if r in set(r12_ids)}
    gold29 = {(r, t) for (r, t) in e_gold if r in {x["id"] for x in reqs29}}
    set72 = {(r["id"], tid) for r in reqs12 for tid in sl_minilm[r["id"]][:6]}
    keys72 = sorted(set72)
    t_idx = {t["id"]: j for j, t in enumerate(e_tests)}

    slice_ir = {}
    top6_29_gold = {(r["id"], tid) for r in reqs29 for tid in sl_minilm[r["id"]][:6]} & gold29
    for mkey, mat in [("BM25", mb_ebt), ("VSM-TF-IDF", mt_ebt)]:
        thrs29 = sorted(set(float(mat[i, j]) for i in range(12, len(e_reqs)) for j in range(len(e_tests)) if mat[i, j] > 0))
        best29 = None
        for thr in thrs29:
            preds29 = {(e_reqs[i]["id"], tid) for i in range(12, len(e_reqs)) for tid in sl_minilm[e_reqs[i]["id"]][:6] if mat[i, t_idx[tid]] >= thr}
            m29 = compute_metrics(top6_29_gold, preds29, len(reqs29) * 6)
            if best29 is None or m29["f2"] > best29[0]:
                best29 = (m29["f2"], thr)
        thr_oos = best29[1]
        preds12_oos = {(reqs12[i]["id"], tid) for i in range(12) for tid in sl_minilm[reqs12[i]["id"]][:6] if mat[i, t_idx[tid]] >= thr_oos}

        scores72 = sorted(set(float(mat[i, t_idx[tid]]) for i, r in enumerate(reqs12) for tid in sl_minilm[r["id"]][:6]))
        best_or = None
        for thr in scores72:
            pr = {(reqs12[i]["id"], tid) for i, r in enumerate(reqs12) for tid in sl_minilm[r["id"]][:6] if mat[i, t_idx[tid]] >= thr}
            m = compute_metrics(gold12, pr, 72)
            if best_or is None or m["f2"] > best_or["f2"]:
                best_or = {"threshold": round(thr, 4), **m}
        slice_ir[mkey] = {
            "oos_29req_threshold": {"threshold": round(thr_oos, 4), **compute_metrics(gold12, preds12_oos, 72)},
            "slice_oracle_threshold": best_or,
        }

    # 3. Load LLM checkpoints: predictions, tokens, latency, predicted rollup vs gold-only rollup, gold gaps vs FP gaps
    def inspect_ckpt(fname: str) -> Tuple[Dict[Tuple[str, str], bool], Dict[str, object]]:
        rows = [json.loads(l) for l in Path("results/llm_runs", fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        preds: Dict[Tuple[str, str], bool] = {}
        confs: List[float] = []
        lat_ms = [float(r.get("latency_ms", 0.0)) for r in rows]
        has_tokens = "input_tokens" in rows[0]
        in_toks = sum(int(r.get("input_tokens", 0)) for r in rows) if has_tokens else None
        out_toks = sum(int(r.get("output_tokens", 0)) for r in rows) if has_tokens else None

        for r in rows:
            k = (r["requirement_id"], r["test_id"])
            if "record" in r:
                ok = bool(r["record"] and r.get("valid_schema") and r.get("invariant_ok"))
                preds[k] = bool(r["record"]["trace_link"]) if ok else False
                if ok:
                    confs.append(float(r["record"]["confidence_score"]))
            else:
                preds[k] = bool(r["trace_link"]) if r.get("trace_link") is not None else False

        extra: Dict[str, object] = {
            "avg_latency_s": round(sum(lat_ms) / len(rows) / 1000.0, 2),
            "total_time_s": round(sum(lat_ms) / 1000.0, 1),
            "input_tokens": in_toks,
            "output_tokens": out_toks,
            "conf_min": round(min(confs), 2) if confs else None,
            "conf_max": round(max(confs), 2) if confs else None,
        }

        if "record" in rows[0]:
            pred_req = {}
            gold_req = {}
            req_full_grounded_gold = 0
            req_full_total = 0
            gold_gap_pairs = 0
            gold_gaps_uniq = set()
            fp_gap_pairs = 0
            fp_gaps_uniq = set()

            for rid in r12_ids:
                r_recs = [
                    r for r in rows
                    if r["requirement_id"] == rid and r.get("record") and r.get("valid_schema") and r.get("invariant_ok")
                ]
                linked = [r for r in r_recs if r["record"]["trace_link"]]
                if not linked:
                    pred_req[rid] = "UNCOVERED"
                elif any(r["record"]["coverage_verdict"] == "FULL" for r in linked):
                    pred_req[rid] = "FULL"
                    req_full_total += 1
                    if any((r["requirement_id"], r["test_id"]) in gold12 and r["record"]["coverage_verdict"] == "FULL" for r in linked):
                        req_full_grounded_gold += 1
                else:
                    pred_req[rid] = "PARTIAL"

                g_linked = [r for r in linked if (r["requirement_id"], r["test_id"]) in gold12]
                if not g_linked:
                    gold_req[rid] = "UNCOVERED"
                elif any(r["record"]["coverage_verdict"] == "FULL" for r in g_linked):
                    gold_req[rid] = "FULL"
                else:
                    gold_req[rid] = "PARTIAL"

            for r in rows:
                if not (r.get("record") and r.get("valid_schema") and r.get("invariant_ok")):
                    continue
                rec = r["record"]
                gs = rec.get("identified_gaps", [])
                if rec["trace_link"] and gs:
                    if (r["requirement_id"], r["test_id"]) in gold12:
                        gold_gap_pairs += 1
                        gold_gaps_uniq.update(gs)
                    else:
                        fp_gap_pairs += 1
                        fp_gaps_uniq.update(gs)

            fas_cnt = sum(1 for r in rows if r.get("first_attempt_success"))
            extra.update({
                "raw_attempt1_ha_lower_bound": round(fas_cnt / len(rows), 4),
                "pred_req_rollup": dict(Counter(pred_req.values())),
                "gold_req_rollup": dict(Counter(gold_req.values())),
                "req_full_total": req_full_total,
                "req_full_grounded_by_gold": req_full_grounded_gold,
                "gold_gap_pairs": gold_gap_pairs,
                "gold_gaps_unique": len(gold_gaps_uniq),
                "fp_gap_pairs": fp_gap_pairs,
                "fp_gaps_unique": len(fp_gaps_uniq),
            })
        return preds, extra

    p_alltrue = {k: True for k in keys72}
    p_t1, ex_t1 = inspect_ckpt("unitrace_ebt_qwen2.5_1.5b_T1_base_minilm_k6_unconstrained_s42_ckpt.jsonl")
    p_dec, ex_dec = inspect_ckpt("decoupled_ebt_qwen2.5_1.5b_minilm_k6_s42_ckpt.jsonl")
    p_u15, ex_u15 = inspect_ckpt("unitrace_ebt_qwen2.5_1.5b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl")
    p_u3b, ex_u3b = inspect_ckpt("unitrace_ebt_qwen2.5_3b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl")

    dec_rows = [json.loads(l) for l in Path("results/llm_runs/decoupled_ebt_qwen2.5_1.5b_minilm_k6_s42_ckpt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dec_link_true_cov_none = sum(1 for r in dec_rows if r["trace_link"] and r["coverage_verdict"] == "NONE")
    dec_link_false_cov_pos = sum(1 for r in dec_rows if (not r["trace_link"]) and r["coverage_verdict"] != "NONE")
    dec_pp_verdicts = Counter(
        ("PARTIAL" if (r["trace_link"] and r["coverage_verdict"] == "NONE") else ("NONE" if not r["trace_link"] else r["coverage_verdict"]))
        for r in dec_rows
    )

    deg_rows = [json.loads(l) for l in Path("results/llm_runs/ebt_degraded_qwen2.5_3b_ckpt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    trans = Counter((r["original_verdict"], r["degraded_verdict"]) for r in deg_rows)
    deg_gaps = [g for r in deg_rows for g in r.get("degraded_gaps", [])]

    # 2b. Held-out 29-req EBT split (n=174) out-of-sample baselines + optional LLM checkpoints
    set174 = {(r["id"], tid) for r in reqs29 for tid in sl_minilm[r["id"]][:6]}
    keys174 = sorted(set174)
    heldout_gold_in_slice = set174 & gold29
    heldout_ir = {}
    for mkey, mat in [("BM25", mb_ebt), ("VSM-TF-IDF", mt_ebt)]:
        thrs12 = sorted(set(float(mat[i, t_idx[tid]]) for i in range(12) for tid in sl_minilm[reqs12[i]["id"]][:6] if mat[i, t_idx[tid]] > 0))
        best12 = None
        for thr in thrs12:
            preds12 = {(reqs12[i]["id"], tid) for i in range(12) for tid in sl_minilm[reqs12[i]["id"]][:6] if mat[i, t_idx[tid]] >= thr}
            m12 = compute_metrics(gold12, preds12, 72)
            if best12 is None or m12["f2"] > best12[0]:
                best12 = (m12["f2"], thr)
        thr_dev = best12[1]
        preds29_oos = {
            (e_reqs[i]["id"], tid)
            for i in range(12, len(e_reqs))
            for tid in sl_minilm[e_reqs[i]["id"]][:6]
            if mat[i, t_idx[tid]] >= thr_dev
        }
        heldout_ir[mkey] = {
            "oos_dev12_threshold": {
                "threshold": round(thr_dev, 4),
                **compute_metrics(heldout_gold_in_slice, preds29_oos, len(set174)),
            }
        }

    heldout_llm: Dict[str, Dict[str, object]] = {}
    p_alltrue_174 = {k: True for k in keys174}
    for ckpt_p in sorted(Path("results/llm_runs").glob("*ebt_heldout29*_ckpt.jsonl")):
        rows_ho = [json.loads(l) for l in ckpt_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        preds_ho: Dict[Tuple[str, str], bool] = {}
        confs_ho: List[float] = []
        lat_ho = [float(r.get("latency_ms", 0.0)) for r in rows_ho]
        for r in rows_ho:
            k = (r["requirement_id"], r["test_id"])
            if "record" in r:
                ok = bool(r["record"] and r.get("valid_schema") and r.get("invariant_ok"))
                preds_ho[k] = bool(r["record"]["trace_link"]) if ok else False
                if ok:
                    confs_ho.append(float(r["record"]["confidence_score"]))
            else:
                preds_ho[k] = bool(r.get("trace_link")) if r.get("trace_link") is not None else False
        if len(preds_ho) == len(keys174):
            heldout_llm[ckpt_p.stem] = {
                **compute_metrics(heldout_gold_in_slice, {k for k, v in preds_ho.items() if v}, len(set174)),
                "mcnemar_vs_all_true": mcnemar_exact(keys174, heldout_gold_in_slice, preds_ho, p_alltrue_174),
                "avg_latency_s": round(sum(lat_ho) / len(rows_ho) / 1000.0, 2),
                "conf_min": round(min(confs_ho), 2) if confs_ho else None,
                "conf_max": round(max(confs_ho), 2) if confs_ho else None,
            }

    out = {
        "recall_at_6": recall_at_6,
        "parser_audit": parser_audit,
        "parser_fix_comparison": parser_fix_comparison,
        "ebt_full_r6": {
            "covered_gold": len(e_gold & top6_all),
            "total_gold": len(e_gold),
            "recall_at_6": full_ebt_r6,
        },
        "heldout_n174": {
            "num_requirements": len(reqs29),
            "total_pairs": len(set174),
            "gold_links_in_slice": len(heldout_gold_in_slice),
            "total_gold_links_in_reqs29": len(gold29),
            "negatives": len(set174) - len(heldout_gold_in_slice),
            "all_true": compute_metrics(heldout_gold_in_slice, set174, len(set174)),
            "ir_on_heldout": heldout_ir,
            "llm_models": heldout_llm,
        },
        "slice_n72": {
            "gold_links": len(gold12),
            "negatives": 72 - len(gold12),
            "reqs_with_gold": len({r for r, _ in gold12}),
            "all_true": compute_metrics(gold12, set(keys72), 72),
            "ir_on_slice": slice_ir,
            "models": {
                "t1_base": {
                    **compute_metrics(gold12, {k for k, v in p_t1.items() if v}, 72),
                    "mcnemar_vs_all_true": mcnemar_exact(keys72, gold12, p_t1, p_alltrue),
                    "mcnemar_vs_u15": mcnemar_exact(keys72, gold12, p_t1, p_u15),
                    **ex_t1,
                },
                "decoupled": {
                    **compute_metrics(gold12, {k for k, v in p_dec.items() if v}, 72),
                    "mcnemar_vs_all_true": mcnemar_exact(keys72, gold12, p_dec, p_alltrue),
                    "mcnemar_vs_u15": mcnemar_exact(keys72, gold12, p_dec, p_u15),
                    "conflicts_true_none": dec_link_true_cov_none,
                    "conflicts_false_poscov": dec_link_false_cov_pos,
                    "postprocess_verdicts": dict(dec_pp_verdicts),
                    **ex_dec,
                },
                "unitrace_15b": {
                    **compute_metrics(gold12, {k for k, v in p_u15.items() if v}, 72),
                    "mcnemar_vs_all_true": mcnemar_exact(keys72, gold12, p_u15, p_alltrue),
                    **ex_u15,
                },
                "unitrace_3b": {
                    **compute_metrics(gold12, {k for k, v in p_u3b.items() if v}, 72),
                    "mcnemar_vs_all_true": mcnemar_exact(keys72, gold12, p_u3b, p_alltrue),
                    **ex_u3b,
                },
            },
        },
        "ebt_degraded_audit": {
            "total_pairs": len(deg_rows),
            "paired_transitions": {f"{k[0]}->{k[1]}": v for k, v in sorted(trans.items())},
            "total_degraded_gaps": len(deg_gaps),
            "unique_degraded_gaps": len(set(deg_gaps)),
        },
    }
    out_path = Path("results/paper_audit_stats.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
