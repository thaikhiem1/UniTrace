# UniTrace Verified Audit & Revision Tables

## Table A: Parser Body-Text Fix Impact (Before vs. After `TestArtifact.full_text()`)

| Dataset | Avg Chars (Before -> After) | Zero-Score Pairs % (Before -> After) | BM25 R@6 (Before -> After) | TF-IDF R@6 (Before -> After) | BM25 Oracle F2 (Before -> After) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| EBT | 272 -> 272 | 11.12% -> 11.12% | 0.6471 -> 0.6471 | 0.6275 -> 0.6275 | 0.3979 -> 0.3979 |
| EASYCLINIC | 32 -> 563 | 4.87% -> 0.0% | 0.2222 -> 0.4127 | 0.1905 -> 0.4286 | 0.2099 -> 0.3241 |
| LIBEST | 19 -> 795 | 78.85% -> 0.0% | 0.2784 -> 0.2756 | 0.2784 -> 0.2756 | 0.2624 -> 0.4974 |

## Table B: Strictly Held-Out EBT Split (29 Reqs, n = 174, Gold = 31)

| Method | Precision | Recall | Specificity | F1 | F2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All-True Floor | 0.1782 | 1.0000 | 0.0% | 0.3024 | 0.5201 |
| OOS BM25 (tuned on dev12) | 0.1908 | 0.9355 | 14.0% | 0.3169 | 0.5254 |
| OOS VSM-TF-IDF (tuned on dev12) | 0.1711 | 0.8387 | 11.9% | 0.2842 | 0.4710 |

## Table C: Confidence Calibration & Hybrid BM25+Confidence Gating (LORO-CV)

| Checkpoint | Dataset | Raw Range | Raw ECE / Brier / AUC | Platt LORO ECE / Brier / AUC | Hybrid (Conf+BM25) ECE / Brier / AUC | Hybrid OOS Spec / F2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unitrace_ebt_qwen2.5_1.5b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl` | ebt | [0.85, 0.95] | 0.6500 / 0.6158 / 0.5813 | 0.0666 / 0.1562 / 0.4107 | 0.0640 / 0.1474 / 0.6601 | 50.0% / 0.6186 |
| `unitrace_ebt_qwen2.5_3b_T1_T4_full_minilm_k6_constrained_s42_ckpt.jsonl` | ebt | [0.75, 0.95] | 0.6556 / 0.5969 / 0.5345 | 0.0596 / 0.1590 / 0.3196 | 0.0536 / 0.1487 / 0.6293 | 39.7% / 0.5825 |
| `unitrace_easyclinic_qwen2.5_1.5b_T1_T4_full_minilm_k8_constrained_s42_ckpt.jsonl` | easyclinic | [0.85, 0.95] | 0.8715 / 0.8321 / 0.4235 | 0.0011 / 0.0825 / 0.0068 | 0.1235 / 0.1453 / 0.0068 | 80.8% / 0.0000 |
| `unitrace_libest_qwen2.5_1.5b_T1_T4_full_minilm_k8_constrained_s42_ckpt.jsonl` | libest | [0.85, 0.95] | 0.6544 / 0.6353 / 0.5043 | 0.1546 / 0.1414 / 0.1029 | 0.2011 / 0.1532 / 0.0907 | 42.6% / 0.0000 |
