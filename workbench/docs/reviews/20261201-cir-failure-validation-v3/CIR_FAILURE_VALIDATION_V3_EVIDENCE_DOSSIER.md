# Hồ Sơ Chứng Cứ Chi Tiết (`CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER`)

> Tài liệu bằng chứng định lượng đầy đủ đi kèm [CIR_FAILURE_VALIDATION_V3_REPORT.md](CIR_FAILURE_VALIDATION_V3_REPORT.md), [CIR_FAILURE_STATUS_F01_F29_V3.md](CIR_FAILURE_STATUS_F01_F29_V3.md), [AUDIT_VALIDATION_V3.md](AUDIT_VALIDATION_V3.md) và [V3_REVIEW_RESPONSE_20261202.md](V3_REVIEW_RESPONSE_20261202.md). Toàn bộ bảng số liệu, CI 95% (cluster bootstrap `n_boot=2000`), p/q-values, ví dụ truy vấn thực từ JSONL, bảng kiểm định sống `T01–T22`, đối chiếu reducer độc lập và SHA-256 đều trích tự động từ file kết quả trên đĩa.

## 1. Bảng `E05` Tái Tính Độc Lập 16 Model (`EDIR`, `PinPoint`, `FashionIQ`) + `V07 GME`

### 1.1. EDIR (`n=1,003` test, `958` source groups, `28,645` gallery, `tol=1e-5`)

| Model | Family | `n(I+,T+)` | `F29_cond` | `Acc(F)` vs `add_dev` | `Rescue / Harm` | `ΔAcc (F - add_dev)` `[95% CI]` | `max_diff_v2` |
|---|---|---:|---:|---:|---:|---|---:|
| `clip4cir` | `clip` | 299 | 0.00% | 58.38% vs 60.78% | 26/50 | -2.40 pp [-4.10, -0.69] | 0.0000 |
| `encoder` | `clip` | 272 | 6.62% | 49.50% vs 60.98% | 70/185 | -11.48 pp [-14.64, -8.37] | 0.0000 |
| `tgcir` | `clip` | 265 | 0.38% | 49.00% vs 61.18% | 73/195 | -12.18 pp [-15.29, -9.16] | 0.0000 |
| `limn` | `clip` | 291 | 1.72% | 56.43% vs 66.00% | 51/147 | -9.57 pp [-12.38, -6.93] | 0.0000 |
| `clvcnet` | `classic` | 196 | 6.63% | 46.26% vs 44.67% | 68/52 | +1.60 pp [-0.49, +3.68] | 0.0000 |
| `dcnet` | `classic` | 236 | 11.86% | 47.16% vs 45.96% | 76/64 | +1.20 pp [-1.21, +3.56] | 0.0000 |
| `qure` | `blip2_vitl` | 292 | 8.22% | 60.88% vs 66.57% | 79/136 | -5.69 pp [-8.48, -2.93] | 0.0000 |
| `sprc` | `blip2_evag` | 340 | 10.00% | 67.07% vs 71.86% | 80/128 | -4.79 pp [-7.80, -1.91] | 0.0000 |
| `mtst_ptha` | `blip2_evag` | 317 | 7.89% | 66.87% vs 70.66% | 82/120 | -3.79 pp [-6.57, -1.09] | 0.0000 |
| `csmcir` | `blip2_evag` | 277 | 10.83% | 57.83% vs 66.50% | 73/160 | -8.67 pp [-11.59, -5.74] | 0.0000 |
| `hint` | `blip2_evag` | 301 | 8.64% | 59.72% vs 68.99% | 74/167 | -9.27 pp [-12.25, -6.44] | 0.0000 |
| `habit` | `blip2_evag` | 305 | 7.21% | 56.83% vs 68.89% | 59/180 | -12.06 pp [-15.10, -9.31] | 0.0000 |
| `intent` | `blip2_evag` | 310 | 5.81% | 57.63% vs 69.89% | 67/190 | -12.26 pp [-15.25, -9.37] | 0.0000 |
| `conesep` | `blip2_evag` | 308 | 7.14% | 56.93% vs 72.88% | 56/216 | -15.95 pp [-19.02, -13.04] | 0.0000 |
| `airknow` | `blip2_evag` | 315 | 7.94% | 59.54% vs 70.83% | 61/174 | -11.29 pp [-14.27, -8.39] | 0.0000 |
| `tme` | `blip2_evag` | 312 | 9.29% | 64.21% vs 70.89% | 76/143 | -6.68 pp [-9.52, -3.87] | 0.0000 |
| **`V07 GME-2B`** | `mllm_2b` | 308 | 1.62% | 68.59% vs 65.90% | 83/56 | +2.69 pp [+0.40, +5.07] | 0.0000 |

### 1.2. PinPoint (`n=1,337`, `109,598 corpus_full`) & FashionIQ (`n=450` verified neg) + `V07 GME`

| Model | PP `F29_cond` | PP `ΔAcc vs add_dev` `[95% CI]` | FIQ `F29_cond` | FIQ `ΔAcc vs add_dev` `[95% CI]` |
|---|---:|---|---:|---|
| `clip4cir` | 0.16% | +1.87 pp [+0.30, +3.50] | 0.00% | +0.22 pp [+0.00, +0.68] |
| `encoder` | 0.00% | -1.57 pp [-3.62, +0.52] | 0.00% | -0.22 pp [-0.90, +0.45] |
| `tgcir` | 0.47% | -0.15 pp [-1.68, +1.44] | 0.00% | +0.22 pp [-0.45, +1.08] |
| `limn` | 0.32% | -0.30 pp [-2.06, +1.41] | 0.00% | -0.22 pp [-0.91, +0.45] |
| `clvcnet` | 11.91% | +1.20 pp [-3.67, +5.93] | 0.68% | +2.89 pp [+0.88, +5.09] |
| `dcnet` | 13.82% | +4.11 pp [-0.81, +9.11] | 0.44% | +23.11 pp [+19.10, +27.42] |
| `qure` | 2.29% | +0.60 pp [-2.28, +3.75] | 0.00% | +0.67 pp [+0.00, +1.55] |
| `sprc` | 1.82% | +4.79 pp [+1.77, +8.18] | 0.00% | +0.67 pp [+0.00, +1.55] |
| `mtst_ptha` | 3.16% | +4.87 pp [+1.25, +8.71] | 0.00% | +0.22 pp [-0.45, +1.11] |
| `csmcir` | 0.63% | +3.07 pp [+0.72, +5.62] | 0.00% | +0.00 pp [-1.11, +1.11] |
| `hint` | 1.32% | +5.84 pp [+2.40, +9.42] | 0.00% | +0.67 pp [+0.00, +1.55] |
| `habit` | 1.85% | +2.24 pp [-0.31, +5.03] | 0.00% | +0.67 pp [-0.44, +1.80] |
| `intent` | 1.54% | +2.69 pp [+0.67, +4.83] | 0.29% | +0.00 pp [-0.89, +0.89] |
| `conesep` | 0.15% | +2.39 pp [+0.22, +4.78] | 0.00% | +0.44 pp [+0.00, +1.12] |
| `airknow` | 0.47% | +1.27 pp [-1.21, +3.96] | 0.00% | +0.00 pp [-0.67, +0.67] |
| `tme` | 1.70% | +1.65 pp [-0.74, +4.27] | 0.00% | -0.44 pp [-1.12, +0.00] |
| **`V07 GME-2B` (`corpus_full 109k` PP / `v2` FIQ)** | 1.02% | +5.31 pp [+2.61, +8.26] | 0.31% | +1.33 pp |

> **Phân biệt 2 đại lượng trên `V07 GME-2B`:** (1) *Tổng hợp vs `score_add_dev`:* GME-2B đảo chiều dấu thắng/thua trên 3/3 benchmark (`multimodal > score_add_dev`: EDIR `38.38% vs 32.40%`, FIQ `44.17% vs 37.67%`, PP 109k `0.2249 vs 0.1674`, pairwise ΔAcc: EDIR `+2.69 pp`, FIQ `+1.33 pp`, PP 109k `+5.31 pp`); (2) *Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:* giảm mạnh so với dàn 16 specialist (`7.55%` EDIR med), **nhưng VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** (EDIR `5/308 = 1.62%`, FIQ `1/327 = 0.31%`, PP 109k `6/589 = 1.02%`) — không bị triệt tiêu hoàn toàn.

### 1.3. Đối Chiếu Tách Rời `E05` Full-Gallery vs Pairwise Trên 3 Benchmark (Cảnh Báo Protocol Prompt §11.1 `L370, L374`)

> **Quy tắc tách biệt giao thức:** Tuyệt đối không dùng tỷ lệ thắng ở bài toán 2-ứng-viên (`pairwise`) để đại diện cho truy hồi toàn kho (`full-gallery`) — điển hình trên **PinPoint (`109,598`)** fusion thắng **`13/16` ở pairwise (`+2.06 pp`)** nhưng **THUA `10/16` ở full-gallery `NoRef mAP@10` (`0.1837` vs `0.1936`)**.

| Benchmark (Gallery / Pair `N`) | Metric Full-Gallery | Full vs `score_add_dev` `W/T/L` (`med F vs B`) | Full vs `score_add_50` `W/T/L` | Pairwise vs `score_add_dev` `W/T/L` (`Δ med`) | Pairwise vs `score_add_50` `W/T/L` (`Δ med`) |
|---|---|---|---|---|---|
| **EDIR** (`28,645` / `n=1,003`) | `R@1` | **2/0/14** (`26.77%` vs `40.08%`) | 3/0/13 | **2/0/14** (`-8.97 pp`) | 5/0/11 (`-3.69 pp`) |
| **FashionIQ** (`15,415` / `n=450`) | `ref_excluded R@10` | **15/0/1** (`50.50%` vs `46.25%`) | 16/0/0 | **10/3/3** (`+0.22 pp`) | 13/3/0 (`+0.67 pp`) |
| **PinPoint (`corpus_full`)** (`109,598` / `n=1,337`) | **`NoRef mAP@10`** | **6/0/10** (`0.1837` vs `0.1936`) | 11/0/5 | **13/0/3** (`+2.06 pp`) | 16/0/0 (`+4.56 pp`) |
| *PinPoint sub-protocol* | `NoRef R@1` | 6/0/10 (`27.60%` vs `29.73%`) | - | *(cùng pairwise trên)* | - |
| *PinPoint sub-protocol* | `raw mAP@10` | 11/0/5 (`0.1667` vs `0.1552`) | - | *(cùng pairwise trên)* | - |

## 2. `E05 Minimal Shortlist K=50` Trực Tiếp vs Tích Biên Sai (`48.4%` Rút Bỏ) + `V07 GME PinPoint 109,598`

### 2.1. Bảng Shortlist Trực Tiếp (`K=50`, Không Chèn Positive, Giữ Đủ Miss Trong Mẫu Số)

| Dataset / Model | `N` | Misses (`fusion_top50`) | `fusion_top50 R@50` | Full `fusion R@1` | `fusion_top50 -> same_score_ctrl` | `fusion_top50 -> add_dev R@1` (TRỰC TIẾP) | Tích biên SAI (`R@50 * pair_acc`) | Chênh lệch (`Direct - Invalid`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EDIR `clip4cir` | 1003 | 11 | 98.90% | 27.02% | 27.02% (`diff=0.0e+00`) | **28.61%** | 60.11% | -31.50 pp |
| EDIR `conesep` | 1003 | 3 | 99.70% | 25.12% | 25.12% (`diff=0.0e+00`) | **44.97%** *(compat `44.87%`)* | 72.66% | -27.70 pp |
| EDIR `sprc` | 1003 | 8 | 99.20% | 36.19% | 36.19% (`diff=0.0e+00`) | **45.96%** *(compat `47.56%`)* | 71.21% | -25.25 pp |
| PP 109k `GME-2B` (NoRef) | 1337 | 189 | 85.86% | 36.87% | 36.87% (`diff=0.0e+00`) | **29.92%** | 63.00% | -33.08 pp |

*(Ghi chú đồng nhất mẫu số tích biên: Bảng trên đọc trực tiếp `invalid_marginal_product` trên toàn bộ `N` queries từ `e05_minimal_shortlist_k50_summary.json` — ví dụ EDIR `sprc` trên `N=1,003` có `adddev pairwise = 71.78%` → tích sai `71.21%`, chênh `-25.25 pp`, khác 1 tie so với `acc_B_non_tie = 71.86%` tính trên `n_non_tie=1002` trong `e05_independent_recompute.json`.)*

### 2.2. `V07 GME-2B` Trên `PinPoint`: Đối Chiếu `corpus_test (8,609)` vs Đồng Chuẩn `corpus_full (109,598)` & Parity

| Chế độ điểm (`alpha_dev=0.40`) | `corpus_test (8,609)` `raw / NoRef mAP@10` | `corpus_test RefCopy@1` | `corpus_full (109,598)` `raw mAP@10` `[CI]` | **`corpus_full` `NoRef mAP@10` `[CI]`** | `corpus_full NoRef R@1 / R@10 / R@50` | `corpus_full RefCopy@1` |
|---|---|---|---|---|---|---|
| `multimodal` | 0.2833 / 0.3497 | 48.99% | 0.1856 [0.1586, 0.2136] | **0.2249 [0.1933, 0.2566]** | 36.87% / 71.80% / 85.86% | 43.90% |
| `score_add_dev` | 0.2071 / 0.2717 | 71.35% | 0.1305 [0.1076, 0.1539] | **0.1674 [0.1387, 0.1960]** | 29.84% / 62.30% / 79.21% | 63.95% |
| `score_add_50` | 0.1761 / 0.2475 | 94.47% | 0.1085 [0.0889, 0.1288] | **0.1545 [0.1267, 0.1833]** | 25.58% / 59.61% / 78.83% | 93.72% |
| `img_only` | 0.1028 / 0.1440 | 100.00% | 0.0529 [0.0396, 0.0675] | **0.0733 [0.0549, 0.0938]** | 9.80% / 36.50% / 57.67% | 100.00% |
| `txt_only` | 0.1660 / 0.1681 | 0.45% | 0.0865 [0.0668, 0.1078] | **0.0874 [0.0674, 0.1089]** | 14.58% / 37.40% / 58.56% | 0.22% |

- **Paired GME `multimodal - score_add_dev` trên `corpus_full (109,598, n=1,337, 224 groups)`:** `Δ NoRef mAP@10 = +0.0575 [+0.0427, +0.0726]`, `Δ raw mAP@10 = +0.0552 [+0.0418, +0.0689]`, `Δ NoRef R@1 = +7.03 pp [+3.53, +10.69]`.
- **Kiểm tra parity v3 (`fp16` cắt 8,609 từ 109,598) vs v2 (`bf16` 8,609):** `multimodal raw_mAP@10 abs_diff = 6.71e-07`, `noref_mAP@10 abs_diff = 0.00176`, `max_abs_diff = 0.01197` (rơi ở `score_add_50 noref_R@1` do lật thứ tự top-1 quanh ngưỡng gần bằng nhau `fp16 vs bf16`, nên `parity_ok_tol_5e_3 = False`).

### 2.3. Kiểm Kê Phạm Vi Thực Đo `V07 GME-2B` Trên Toàn Bộ `F01–F29` (`9` Equal-Protocol | `2` Proxy-Only | `18` Unmeasured)

| `F-ID` | Failure Name | GME Status | Benchmark / Scope Thực Đo | Kết Quả / Ghi Chú |
|---|---|---|---|---|
| `F01` | Negation Inversion | `equal_protocol_measured` | EDIR V01 + FIQ V01 (Design A) | Persists: EDIR strict_bidir=16.49%; FIQ ww=37.50% / ar=36.40% |
| `F02` | Reference-Copy | `equal_protocol_measured` | PP corpus_full (109,598) + corpus_test (8,609) | Persists: PP corpus_full RefCopy@1=43.90% (corpus_test 48.99%) |
| `F03` | Modality Imbalance | `equal_protocol_measured` | EDIR/FIQ/PP unimodal vs multimodal (e06_f03_dual_trap absent) | Asymmetric unimodal skew: PP txt_only=0.0874 vs img_only=0.0733; EDIR txt FWS_R@1=42.17% vs img=15.95% |
| `F04` | Multi-Constraint Interference | `proxy_only_awaiting_human` | EDIR e08_edir_semantic (arbiter proxy) + FIQ e08_fiq_4state_dedup/3const (non-stratified 44/44; no GME locked bank) | Proxy signal: EDIR any_drop=45.33%, FIQ 4-state drop_any=49.02%; awaiting human labels & GME locked bank |
| `F05` | Attribute Misbinding | `equal_protocol_measured` | FIQ V02 same_neutral_shared_ref (n=32) | Persists: strict_bidir_acc=46.88% (identical to 16-specialist median 46.88%) |
| `F06` | Caption Primacy Bias | `equal_protocol_measured` | FIQ E08 symmetric permutation probe (n=88, e08_fiq_4state_dedup) | Symmetric permutation directional_primacy_delta=-6.25 pp (asymmetric Only-C1 vs Only-C2 not isolated) |
| `F07` | Pseudo-Relative Reasoning | `equal_protocol_measured` | FIQ E06 disjoint_1step_ladder (n=120) | Persists: valid_forced_flip_rate=9.17% (near 6.25% random floor) |
| `F08` | Geometric Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F09` | Cardinality Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F10` | Fine-Grained Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F11` | Paraphrase Brittleness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F12` | Cross-Category Lock | `equal_protocol_measured` | PP corpus_full E13 (109,598, n=1,337) | Persists: oracle_pos_preserving=0.5131 vs full=0.2249 (contrast_1=+0.2882) |
| `F13` | Pragmatic Intent Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F14` | Same-Scene Lock | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F15` | Large-Scale Retrieval Degradation | `equal_protocol_measured` | PP corpus_test (8,609) -> corpus_full (109,598) | Persists: NoRef mAP@10 drops 0.3497 -> 0.2249 under 109k scale-up |
| `F16` | Embedding Hubness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F17` | Uncertainty Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F18` | Negative Transfer & Domain Disparity | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F19` | Annotation Noise & False Negative | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F20` | Open-Ended Difference | `unmeasured_on_gme` | Not present in v07_gme_fashioniq.json (`e06_f20 = None`) | Unmeasured on GME-2B (`v07_gme_fashioniq` contains `e06_disjoint_1step_ladder` only) |
| `F21` | Photo-Presentation Gravity | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F22` | Co-Occurring Object Leakage | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F23` | Gaze Direction Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F24` | Limb Pose Blindness | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F25` | Homophone Hijack | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F26` | Gender-Identity Drop | `proxy_only_awaiting_human` | PP corpus_full 88-episode proxy + locked bank (`pinpoint__v07_gme_2b__e09_f26_scores.jsonl`) | Proxy: 3/88 edit_only_viol_cat (3.41%); semantic ground truth awaiting_human |
| `F27` | Visual Edit-Distance Cliff | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F28` | BLIP-2 Blind Spot | `unmeasured_on_gme` | Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded) | Unmeasured on GME-2B (config: frozen_zero_shot_generalist, 224x224, max_image_tokens=64) |
| `F29` | Pure Fusion Failure | `equal_protocol_measured` | EDIR (28,645), FIQ (15,415 / n=600 full & 450 pair), PP corpus_full (109,598 / n=1,337) | Aggregate win/loss vs score_add_dev flips (multimodal > score_add_dev on 3/3 benchmarks, ΔAcc: EDIR `+2.69 pp`, FIQ `+1.33 pp`, PP 109k `+5.31 pp`): EDIR R@1 38.38% vs 32.40%; FIQ R@10 44.17% vs 37.67%; PP corpus_full 0.2249 vs 0.1674. HOWEVER pure conditional fusion failure f29_cond=P(F-|I+,T+) shrinks vs 16-specialist EDIR med (7.55%) yet REMAINS > 0 on all 3/3 benchmarks (EDIR `5/308 = 1.62%`, FIQ `1/327 = 0.31%`, PP 109k `6/589 = 1.02%`) — NOT completely eliminated! Confounds: 2B scale, multi-task MLLM pretraining & instruction prompt (system-level control, not isolated early-fusion). |

## 3. Bảng `V03` Theo Từng Model × Cohort × Can Thiệp × Stratum (`test_v03` vs `edir_v03_holdout`, Thống Nhất `seed=42`)

> **Thống nhất bootstrap & kỷ luật suy diễn:** Toàn bộ CIs `95%` ở §3.1–§3.3 dùng `seed=42` (`max_abs_diff vs summary = 0.0e+00`), là **unadjusted CIs** (`0` phép thử tương đương TOST, `0` hiệu chỉnh đa bội FWER/FDR trên `8` contrasts × `2` cohorts × `3` models × `3` metrics). Để thấy độ nhạy ranh giới quanh `0`: trên `conesep edir_v03_holdout internal_top4_minus_sham`, `seed=42` cho `+4.17 pp [+0.00, +8.35]` còn `seed=20261201` cho `+4.17 pp [+0.81, +8.33]`.

### 3.1. Kết Quả Can Thiệp (`R@1`, `R@10`, `FWS_R@1`, `margin` — `28,645` Gallery, Cluster CI theo Scene)

| Model | Cohort (`n`, `tier`) | Can thiệp | `R@1` | `R@10` | `FWS_R@1` | `margin` | `ΔR@1 vs base` `[CI]` | `ΔR@10 vs base` `[CI]` | `ΔFWS vs base` `[CI]` | `Δmargin vs base` `[CI]` |
|---|---|---|---|---|---|---|---|---|---|---|
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `baseline` | 33.33% | 98.33% | 33.33% | -0.01963 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_hook_noop` | 33.33% | 98.33% | 33.33% | -0.01963 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_top4_norm_mask` | 32.50% | 98.33% | 32.50% | -0.01929 | -0.83 pp [-5.83, +4.17] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-5.83, +4.17] | +0.00033 [-0.00069, +0.00136] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_sham_rand4_mask` | 35.00% | 98.33% | 35.00% | -0.01976 | +1.67 pp [-1.67, +5.00] | +0.00 pp [+0.00, +0.00] | +1.67 pp [-1.67, +5.00] | -0.00013 [-0.00082, +0.00057] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_ablation` | 31.67% | 98.33% | 31.67% | -0.02139 | -1.67 pp [-7.50, +4.17] | +0.00 pp [+0.00, +0.00] | -1.67 pp [-7.50, +4.17] | -0.00176 [-0.00320, -0.00031] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_sham` | 35.00% | 98.33% | 35.00% | -0.01988 | +1.67 pp [+0.00, +4.17] | +0.00 pp [+0.00, +0.00] | +1.67 pp [+0.00, +4.17] | -0.00025 [-0.00092, +0.00030] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle` | 34.17% | 98.33% | 34.17% | -0.01816 | +0.83 pp [-2.50, +4.17] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-2.50, +4.17] | +0.00147 [+0.00046, +0.00271] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle_sham` | 34.17% | 98.33% | 34.17% | -0.02010 | +0.83 pp [-1.67, +4.17] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-1.67, +4.17] | -0.00047 [-0.00117, +0.00023] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip` | 34.17% | 99.17% | 34.17% | -0.01877 | +0.83 pp [-2.52, +5.00] | +0.83 pp [+0.00, +2.50] | +0.83 pp [-2.52, +5.00] | +0.00086 [-0.00015, +0.00217] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip_sham` | 36.67% | 98.33% | 36.67% | -0.01958 | +3.33 pp [+0.83, +6.67] | +0.00 pp [+0.00, +0.00] | +3.33 pp [+0.83, +6.67] | +0.00005 [-0.00075, +0.00103] |
| `conesep` | `test_v03` (`reanalysis_of_seen_test`) | `vis_zero` | 0.83% | 5.00% | 34.17% | -0.00344 | -32.50 pp [-41.67, -24.17] | -93.33 pp [-97.50, -88.33] | +0.83 pp [-10.00, +11.67] | +0.01619 [+0.00658, +0.02857] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `baseline` | 18.33% | 95.83% | 19.17% | -0.03943 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_hook_noop` | 18.33% | 95.83% | 19.17% | -0.03943 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_top4_norm_mask` | 21.67% | 95.83% | 22.50% | -0.03885 | +3.33 pp [-1.67, +8.33] | +0.00 pp [+0.00, +0.00] | +3.33 pp [-1.67, +8.33] | +0.00059 [-0.00085, +0.00187] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_sham_rand4_mask` | 17.50% | 95.83% | 18.33% | -0.03897 | -0.83 pp [-5.00, +2.50] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-5.00, +2.50] | +0.00046 [-0.00019, +0.00117] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_ablation` | 20.00% | 95.83% | 20.83% | -0.03859 | +1.67 pp [-3.33, +6.67] | +0.00 pp [+0.00, +0.00] | +1.67 pp [-3.33, +6.67] | +0.00085 [-0.00096, +0.00260] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_sham` | 19.17% | 95.83% | 20.00% | -0.03955 | +0.83 pp [-1.67, +4.17] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-1.67, +4.17] | -0.00012 [-0.00066, +0.00047] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle` | 17.50% | 95.83% | 18.33% | -0.03867 | -0.83 pp [-5.00, +2.50] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-5.00, +2.50] | +0.00076 [-0.00072, +0.00223] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle_sham` | 19.17% | 95.83% | 20.00% | -0.04012 | +0.83 pp [-1.67, +4.17] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-1.67, +4.17] | -0.00068 [-0.00170, +0.00024] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip` | 18.33% | 95.83% | 19.17% | -0.03977 | +0.00 pp [-4.17, +4.17] | +0.00 pp [+0.00, +0.00] | +0.00 pp [-4.17, +4.17] | -0.00033 [-0.00135, +0.00069] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip_sham` | 16.67% | 95.83% | 17.50% | -0.03974 | -1.67 pp [-4.17, +0.00] | +0.00 pp [+0.00, +0.00] | -1.67 pp [-4.17, +0.00] | -0.00030 [-0.00179, +0.00120] |
| `conesep` | `edir_v03_holdout` (`independent_confirmation`) | `vis_zero` | 0.83% | 2.50% | 35.83% | -0.00904 | -17.50 pp [-25.00, -10.83] | -93.33 pp [-97.50, -88.33] | +16.67 pp [+5.83, +26.67] | +0.03039 [+0.01814, +0.04420] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `baseline` | 36.67% | 97.50% | 37.50% | -0.00664 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_hook_noop` | 36.67% | 97.50% | 37.50% | -0.00664 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_top4_norm_mask` | 39.17% | 97.50% | 40.00% | -0.00648 | +2.50 pp [-1.67, +7.50] | +0.00 pp [+0.00, +0.00] | +2.50 pp [-1.67, +7.50] | +0.00017 [-0.00145, +0.00187] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_sham_rand4_mask` | 40.00% | 97.50% | 40.83% | -0.00667 | +3.33 pp [-0.83, +8.33] | +0.00 pp [+0.00, +0.00] | +3.33 pp [-0.83, +8.33] | -0.00003 [-0.00136, +0.00135] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_ablation` | 37.50% | 96.67% | 38.33% | -0.00646 | +0.83 pp [-6.67, +8.35] | -0.83 pp [-2.50, +0.00] | +0.83 pp [-6.67, +8.35] | +0.00018 [-0.00279, +0.00310] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_sham` | 35.83% | 97.50% | 36.67% | -0.00718 | -0.83 pp [-2.50, +0.00] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-2.50, +0.00] | -0.00054 [-0.00127, +0.00005] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle` | 38.33% | 96.67% | 39.17% | -0.00490 | +1.67 pp [-2.50, +6.67] | -0.83 pp [-2.50, +0.00] | +1.67 pp [-2.50, +6.67] | +0.00174 [+0.00048, +0.00318] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle_sham` | 35.83% | 97.50% | 36.67% | -0.00713 | -0.83 pp [-5.00, +2.50] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-5.00, +2.50] | -0.00049 [-0.00175, +0.00077] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip` | 37.50% | 96.67% | 38.33% | -0.00650 | +0.83 pp [-2.50, +5.00] | -0.83 pp [-2.50, +0.00] | +0.83 pp [-2.50, +5.00] | +0.00014 [-0.00110, +0.00144] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip_sham` | 38.33% | 97.50% | 39.17% | -0.00551 | +1.67 pp [-2.50, +5.83] | +0.00 pp [+0.00, +0.00] | +1.67 pp [-2.50, +5.83] | +0.00113 [+0.00015, +0.00220] |
| `sprc` | `test_v03` (`reanalysis_of_seen_test`) | `vis_zero` | 5.83% | 29.17% | 49.17% | 0.01458 | -30.83 pp [-39.17, -21.67] | -68.33 pp [-75.83, -60.00] | +11.67 pp [+2.50, +21.67] | +0.02122 [+0.01087, +0.03324] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `baseline` | 39.17% | 93.33% | 40.83% | -0.01490 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_hook_noop` | 39.17% | 93.33% | 40.83% | -0.01490 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_top4_norm_mask` | 34.17% | 93.33% | 36.67% | -0.01460 | -5.00 pp [-10.00, -0.83] | +0.00 pp [-3.33, +3.33] | -4.17 pp [-9.17, +0.00] | +0.00030 [-0.00175, +0.00225] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_sham_rand4_mask` | 35.83% | 94.17% | 38.33% | -0.01533 | -3.33 pp [-9.17, +1.67] | +0.83 pp [-1.67, +3.33] | -2.50 pp [-8.33, +2.50] | -0.00043 [-0.00228, +0.00128] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_ablation` | 34.17% | 95.83% | 35.00% | -0.01643 | -5.00 pp [-12.50, +1.67] | +2.50 pp [+0.00, +5.83] | -5.83 pp [-12.50, +0.83] | -0.00153 [-0.00525, +0.00209] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_sham` | 37.50% | 93.33% | 39.17% | -0.01513 | -1.67 pp [-5.00, +1.67] | +0.00 pp [+0.00, +0.00] | -1.67 pp [-5.00, +1.67] | -0.00024 [-0.00142, +0.00094] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle` | 37.50% | 95.00% | 39.17% | -0.01415 | -1.67 pp [-5.83, +1.67] | +1.67 pp [+0.00, +4.17] | -1.67 pp [-5.83, +1.67] | +0.00075 [-0.00081, +0.00256] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle_sham` | 36.67% | 94.17% | 38.33% | -0.01548 | -2.50 pp [-6.67, +0.83] | +0.83 pp [-1.67, +3.33] | -2.50 pp [-6.67, +0.83] | -0.00058 [-0.00334, +0.00165] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip` | 38.33% | 93.33% | 40.00% | -0.01505 | -0.83 pp [-5.00, +3.33] | +0.00 pp [-2.50, +2.50] | -0.83 pp [-5.00, +3.33] | -0.00016 [-0.00127, +0.00094] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip_sham` | 36.67% | 92.50% | 38.33% | -0.01593 | -2.50 pp [-6.67, +0.83] | -0.83 pp [-2.50, +0.00] | -2.50 pp [-6.67, +0.83] | -0.00104 [-0.00365, +0.00092] |
| `sprc` | `edir_v03_holdout` (`independent_confirmation`) | `vis_zero` | 11.67% | 29.17% | 52.50% | 0.01824 | -27.50 pp [-36.67, -18.33] | -64.17 pp [-72.50, -55.81] | +11.67 pp [+1.67, +20.83] | +0.03314 [+0.02083, +0.04568] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `baseline` | 27.50% | 99.17% | 27.50% | -0.01437 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_hook_noop` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_top4_norm_mask` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `internal_qformer_sham_rand4_mask` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_ablation` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `gallery_token_score_order_sham` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle` | 31.67% | 91.67% | 34.17% | -0.01104 | +4.17 pp [-2.50, +10.83] | -7.50 pp [-12.50, -2.50] | +6.67 pp [+0.00, +13.33] | +0.00332 [+0.00116, +0.00607] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `roi_oracle_sham` | 26.67% | 96.67% | 27.50% | -0.01522 | -0.83 pp [-6.67, +5.00] | -2.50 pp [-5.83, +0.00] | +0.00 pp [-5.02, +5.83] | -0.00085 [-0.00218, +0.00033] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip` | 30.00% | 95.00% | 30.83% | -0.01160 | +2.50 pp [-2.50, +7.50] | -4.17 pp [-8.33, -0.83] | +3.33 pp [-0.83, +8.33] | +0.00277 [+0.00090, +0.00481] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `roi_clip_sham` | 28.33% | 95.00% | 30.83% | -0.01338 | +0.83 pp [-5.00, +7.50] | -4.17 pp [-8.33, -0.83] | +3.33 pp [-1.67, +9.17] | +0.00099 [-0.00101, +0.00319] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `vis_zero` | 1.67% | 9.17% | 36.67% | -0.00648 | -25.83 pp [-33.35, -17.50] | -90.00 pp [-95.00, -84.17] | +9.17 pp [-0.83, +19.17] | +0.00789 [+0.00293, +0.01357] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `combiner_mlp_zero` | 27.50% | 99.17% | 28.33% | -0.01502 | +0.00 pp [-4.17, +4.17] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-3.33, +5.00] | -0.00066 [-0.00155, +0.00025] |
| `clip4cir` | `test_v03` (`reanalysis_of_seen_test`) | `combiner_convex_zero` | 0.00% | 0.00% | 20.83% | -0.02087 | -27.50 pp [-35.00, -19.17] | -99.17 pp [-100.00, -97.50] | -6.67 pp [-18.33, +5.00] | -0.00650 [-0.01321, +0.00067] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `baseline` | 29.17% | 93.33% | 30.83% | -0.02247 | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00 pp [+0.00, +0.00] | +0.00000 [+0.00000, +0.00000] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_hook_noop` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_top4_norm_mask` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `internal_qformer_sham_rand4_mask` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_ablation` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `gallery_token_score_order_sham` | `unsupported` | - | - | - | - | - | - | - |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle` | 24.17% | 85.83% | 30.83% | -0.01784 | -5.00 pp [-11.67, +0.83] | -7.50 pp [-13.33, -2.48] | +0.00 pp [-5.83, +5.02] | +0.00464 [+0.00119, +0.00802] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `roi_oracle_sham` | 25.83% | 90.83% | 27.50% | -0.02317 | -3.33 pp [-10.00, +2.50] | -2.50 pp [-6.67, +0.83] | -3.33 pp [-10.00, +2.50] | -0.00070 [-0.00270, +0.00146] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip` | 26.67% | 91.67% | 28.33% | -0.02056 | -2.50 pp [-8.33, +3.33] | -1.67 pp [-5.83, +1.67] | -2.50 pp [-8.33, +3.33] | +0.00191 [-0.00025, +0.00423] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `roi_clip_sham` | 25.83% | 88.33% | 27.50% | -0.02149 | -3.33 pp [-10.00, +3.33] | -5.00 pp [-9.17, -1.67] | -3.33 pp [-9.17, +2.50] | +0.00098 [-0.00177, +0.00409] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `vis_zero` | 4.17% | 21.67% | 41.67% | -0.00489 | -25.00 pp [-33.33, -17.50] | -71.67 pp [-79.17, -63.33] | +10.83 pp [+0.00, +20.83] | +0.01758 [+0.01005, +0.02603] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `combiner_mlp_zero` | 27.50% | 91.67% | 29.17% | -0.02301 | -1.67 pp [-7.50, +4.17] | -1.67 pp [-5.00, +1.67] | -1.67 pp [-7.50, +3.33] | -0.00054 [-0.00143, +0.00029] |
| `clip4cir` | `edir_v03_holdout` (`independent_confirmation`) | `combiner_convex_zero` | 0.00% | 0.00% | 18.33% | -0.01899 | -29.17 pp [-37.50, -21.67] | -93.33 pp [-97.50, -89.17] | -12.50 pp [-23.33, -1.67] | +0.00348 [-0.00542, +0.01296] |

### 3.2. Paired Treatment-vs-Sham Trực Tiếp (Tính Từ Raw Per-Query JSONLs, `seed=42`, Cluster CI)

| Model | Cohort | So sánh (`A - B`) | `Rescue / Harm (R@1)` | `ΔR@1` `[95% CI]` | `ΔR@10` `[95% CI]` | `ΔFWS_R@1` `[95% CI]` | `Δmargin` `[95% CI]` |
|---|---|---|---|---|---|---|---|
| `conesep` | `test_v03` | `internal_top4_minus_sham` | 3/6 (`-3`) | -2.50 pp [-7.50, +2.50] | +0.00 pp [+0.00, +0.00] | -2.50 pp [-7.50, +2.50] | +0.00046 [-0.00062, +0.00158] |
| `conesep` | `test_v03` | `gallery_tok5_minus_sham` | 4/8 (`-4`) | -3.33 pp [-9.17, +1.69] | +0.00 pp [+0.00, +0.00] | -3.33 pp [-9.17, +1.69] | -0.00151 [-0.00287, -0.00014] |
| `conesep` | `test_v03` | `roi_oracle_minus_sham` | 3/3 (`+0`) | +0.00 pp [-4.17, +4.17] | +0.00 pp [+0.00, +0.00] | +0.00 pp [-4.17, +4.17] | +0.00195 [+0.00062, +0.00351] |
| `conesep` | `test_v03` | `roi_clip_minus_sham` | 1/4 (`-3`) | -2.50 pp [-6.67, +0.83] | +0.83 pp [+0.00, +2.50] | -2.50 pp [-6.67, +0.83] | +0.00081 [-0.00052, +0.00236] |
| `conesep` | `test_v03` | `vis_zero_minus_baseline` | 1/40 (`-39`) | -32.50 pp [-41.67, -24.17] | -93.33 pp [-97.50, -88.33] | +0.83 pp [-10.00, +11.67] | +0.01619 [+0.00658, +0.02857] |
| `conesep` | `edir_v03_holdout` | `internal_top4_minus_sham` | 6/1 (`+5`) | +4.17 pp [+0.00, +8.35] | +0.00 pp [+0.00, +0.00] | +4.17 pp [+0.00, +8.35] | +0.00013 [-0.00121, +0.00135] |
| `conesep` | `edir_v03_holdout` | `gallery_tok5_minus_sham` | 6/5 (`+1`) | +0.83 pp [-5.00, +5.83] | +0.00 pp [+0.00, +0.00] | +0.83 pp [-5.00, +5.83] | +0.00097 [-0.00087, +0.00271] |
| `conesep` | `edir_v03_holdout` | `roi_oracle_minus_sham` | 2/4 (`-2`) | -1.67 pp [-5.83, +2.50] | +0.00 pp [+0.00, +0.00] | -1.67 pp [-5.83, +2.50] | +0.00145 [-0.00065, +0.00350] |
| `conesep` | `edir_v03_holdout` | `roi_clip_minus_sham` | 3/1 (`+2`) | +1.67 pp [-1.67, +5.00] | +0.00 pp [+0.00, +0.00] | +1.67 pp [-1.67, +5.00] | -0.00003 [-0.00221, +0.00208] |
| `conesep` | `edir_v03_holdout` | `vis_zero_minus_baseline` | 1/22 (`-21`) | -17.50 pp [-25.00, -10.83] | -93.33 pp [-97.50, -88.33] | +16.67 pp [+5.83, +26.67] | +0.03039 [+0.01814, +0.04420] |
| `sprc` | `test_v03` | `internal_top4_minus_sham` | 3/4 (`-1`) | -0.83 pp [-5.00, +3.33] | +0.00 pp [+0.00, +0.00] | -0.83 pp [-5.00, +3.33] | +0.00020 [-0.00126, +0.00174] |
| `sprc` | `test_v03` | `gallery_tok5_minus_sham` | 13/11 (`+2`) | +1.67 pp [-5.83, +9.17] | -0.83 pp [-2.50, +0.00] | +1.67 pp [-5.83, +9.17] | +0.00072 [-0.00227, +0.00375] |
| `sprc` | `test_v03` | `roi_oracle_minus_sham` | 6/3 (`+3`) | +2.50 pp [-1.67, +7.50] | -0.83 pp [-2.50, +0.00] | +2.50 pp [-1.67, +7.50] | +0.00223 [+0.00023, +0.00448] |
| `sprc` | `test_v03` | `roi_clip_minus_sham` | 5/6 (`-1`) | -0.83 pp [-5.83, +4.17] | -0.83 pp [-2.50, +0.00] | -0.83 pp [-5.83, +4.17] | -0.00099 [-0.00258, +0.00069] |
| `sprc` | `test_v03` | `vis_zero_minus_baseline` | 2/39 (`-37`) | -30.83 pp [-39.17, -21.67] | -68.33 pp [-75.83, -60.00] | +11.67 pp [+2.50, +21.67] | +0.02122 [+0.01087, +0.03324] |
| `sprc` | `edir_v03_holdout` | `internal_top4_minus_sham` | 2/4 (`-2`) | -1.67 pp [-5.83, +1.67] | -0.83 pp [-2.50, +0.00] | -1.67 pp [-5.83, +1.67] | +0.00073 [-0.00101, +0.00238] |
| `sprc` | `edir_v03_holdout` | `gallery_tok5_minus_sham` | 7/11 (`-4`) | -3.33 pp [-10.00, +3.33] | +2.50 pp [+0.00, +5.83] | -4.17 pp [-10.83, +2.50] | -0.00129 [-0.00516, +0.00238] |
| `sprc` | `edir_v03_holdout` | `roi_oracle_minus_sham` | 5/4 (`+1`) | +0.83 pp [-3.33, +5.83] | +0.83 pp [+0.00, +2.50] | +0.83 pp [-3.33, +5.83] | +0.00133 [-0.00160, +0.00479] |
| `sprc` | `edir_v03_holdout` | `roi_clip_minus_sham` | 6/4 (`+2`) | +1.67 pp [-3.33, +6.67] | +0.83 pp [+0.00, +2.50] | +1.67 pp [-3.33, +6.67] | +0.00088 [-0.00128, +0.00379] |
| `sprc` | `edir_v03_holdout` | `vis_zero_minus_baseline` | 5/38 (`-33`) | -27.50 pp [-36.67, -18.33] | -64.17 pp [-72.50, -55.81] | +11.67 pp [+1.67, +20.83] | +0.03314 [+0.02083, +0.04568] |
| `clip4cir` | `test_v03` | `roi_oracle_minus_sham` | 10/4 (`+6`) | +5.00 pp [-0.83, +10.83] | -5.00 pp [-10.00, +0.00] | +6.67 pp [+0.83, +12.50] | +0.00417 [+0.00181, +0.00679] |
| `clip4cir` | `test_v03` | `roi_clip_minus_sham` | 8/6 (`+2`) | +1.67 pp [-4.17, +7.50] | +0.00 pp [-4.17, +4.17] | +0.00 pp [-5.83, +5.83] | +0.00177 [-0.00067, +0.00427] |
| `clip4cir` | `test_v03` | `vis_zero_minus_baseline` | 1/32 (`-31`) | -25.83 pp [-33.35, -17.50] | -90.00 pp [-95.00, -84.17] | +9.17 pp [-0.83, +19.17] | +0.00789 [+0.00293, +0.01357] |
| `clip4cir` | `edir_v03_holdout` | `roi_oracle_minus_sham` | 6/8 (`-2`) | -1.67 pp [-7.50, +4.17] | -5.00 pp [-10.83, +0.00] | +3.33 pp [-2.50, +9.17] | +0.00533 [+0.00208, +0.00864] |
| `clip4cir` | `edir_v03_holdout` | `roi_clip_minus_sham` | 8/7 (`+1`) | +0.83 pp [-5.83, +6.67] | +3.33 pp [-0.83, +8.33] | +0.83 pp [-5.83, +6.67] | +0.00093 [-0.00159, +0.00323] |
| `clip4cir` | `edir_v03_holdout` | `vis_zero_minus_baseline` | 1/31 (`-30`) | -25.00 pp [-33.33, -17.50] | -71.67 pp [-79.17, -63.33] | +10.83 pp [+0.00, +20.83] | +0.01758 [+0.01005, +0.02603] |

### 3.3. Phân Tầng `test_v03` Theo `by_stratum` (Đủ Cả `conesep`, `sprc`, VÀ `clip4cir` Non-QFormer Control)

| Model | Stratum (`n`) | `baseline R@1 / R@10 / FWS` | `top4_mask R@1 / FWS` | `sham4 R@1 / FWS` | `vis_zero R@1 / R@10 / FWS` | `vis_zero ΔFWS vs base` | `vis_zero ΔR@10 vs base` |
|---|---|---|---|---|---|---|---|
| `conesep` | `blip_hit_clip_miss` (`30`) | 70.00% / 100.00% / 70.00% | 63.33% / 63.33% | 70.00% / 70.00% | 0.00% / 0.00% / 53.33% | -16.67 pp [-36.67, +6.67] | -100.00 pp [-100.00, -100.00] |
| `conesep` | `clip_hit_blip_miss` (`30`) | 0.00% / 93.33% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% / 10.00% | +10.00 pp [+0.00, +23.33] | -93.33 pp [-100.00, -83.33] |
| `conesep` | `regression_q1665` (`1`) | 0.00% / 100.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | +0.00 pp [+0.00, +0.00] | -100.00 pp [-100.00, -100.00] |
| `conesep` | `representative` (`59`) | 32.20% / 100.00% / 32.20% | 33.90% / 33.90% | 35.59% / 35.59% | 1.69% / 10.17% / 37.29% | +5.08 pp [-11.86, +22.03] | -89.83 pp [-96.61, -81.36] |
| `sprc` | `blip_hit_clip_miss` (`30`) | 70.00% / 100.00% / 70.00% | 73.33% / 73.33% | 76.67% / 76.67% | 10.00% / 40.00% / 73.33% | +3.33 pp [-13.33, +20.00] | -60.00 pp [-76.67, -40.00] |
| `sprc` | `clip_hit_blip_miss` (`30`) | 0.00% / 96.67% / 3.33% | 0.00% / 3.33% | 0.00% / 3.33% | 0.00% / 6.67% / 26.67% | +23.33 pp [+10.00, +40.00] | -90.00 pp [-100.00, -76.67] |
| `sprc` | `regression_q1665` (`1`) | 0.00% / 100.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% / 100.00% | +100.00 pp [+100.00, +100.00] | -100.00 pp [-100.00, -100.00] |
| `sprc` | `representative` (`59`) | 38.98% / 96.61% / 38.98% | 42.37% / 42.37% | 42.37% / 42.37% | 6.78% / 35.59% / 47.46% | +8.47 pp [-5.08, +23.73] | -61.02 pp [-74.58, -49.15] |
| `clip4cir` | `blip_hit_clip_miss` (`30`) | 0.00% / 100.00% / 0.00% | `unsupported` | `unsupported` | 0.00% / 10.00% / 40.00% | +40.00 pp [+20.00, +56.67] | -90.00 pp [-100.00, -76.67] |
| `clip4cir` | `clip_hit_blip_miss` (`30`) | 53.33% / 100.00% / 53.33% | `unsupported` | `unsupported` | 0.00% / 6.67% / 33.33% | -20.00 pp [-40.00, -3.33] | -93.33 pp [-100.00, -83.33] |
| `clip4cir` | `regression_q1665` (`1`) | 0.00% / 100.00% / 0.00% | `unsupported` | `unsupported` | 0.00% / 0.00% / 100.00% | +100.00 pp [+100.00, +100.00] | -100.00 pp [-100.00, -100.00] |
| `clip4cir` | `representative` (`59`) | 28.81% / 98.31% / 28.81% | `unsupported` | `unsupported` | 3.39% / 10.17% / 35.59% | +6.78 pp [-6.78, +20.34] | -88.14 pp [-94.92, -79.66] |

## 4. Bảng Theo Từng Seed (`42, 43, 44`) Cho `V06`, `E16` & Hồ Sơ Định Lượng `F24`

### 4.1. `V06 / F14` EDIR (`63/63` Runs Train Strictly Trên `n=322/3,500` [`9.20%`] `caliper_schema=v2.1`) & Direct Ep1 `Scene@1`

> **Phân biệt hai bộ số liệu `322` vs `1,066`:** Toàn bộ `63/63` run lịch sử trong `v06_training/edir/*/*.json` đều dùng `caliper_schema = v2.1` với `n_train_caliper_queries = 322` (`9.20%`), cho ra các delta ở bảng bên dưới trên full EDIR test `n=1,003`. Kiểm toán CPU hậu kiểm `v06_e17_reanalysis.json` chỉ đếm khả năng ghép all-sibling caliper-`0.06` (`1,066/3,500 = 30.46%`; `741` post-prune `SMD=0.0500`; `2,434` unmatched) với **`0` mô hình nào được train hoặc đánh giá lại trên `1,066` hay `741`**.

| Model | Seed | `hard_samescene_25% R@1` | `hard_other_25% R@1` | `ΔF14` | Đạt `>=2.00 pp`? | Base Ep1 `Scene@1` | Base Ep1 `CondR@1` (`denom`) | Base Ep1 `FWS_R@1` |
|---|---|---:|---:|---:|---|---:|---|---:|
| `clip4cir` | `42` | 26.12% | 25.82% | +0.30 pp | `False` | 95.71% | 26.46% (`960`) | 26.52% |
| `clip4cir` | `43` | 24.53% | 25.52% | -1.00 pp | `False` | 95.31% | 27.51% (`956`) | 27.22% |
| `clip4cir` | `44` | 26.42% | 25.32% | +1.10 pp | `False` | 95.31% | 27.82% (`956`) | 27.72% |
| **`clip4cir` mean** | `3 seeds` | - | - | **+0.13 pp** *(std `+1.06 pp`)* | **`False`** (`positive_below_2pp_threshold`) | 95.45% | 27.26% | 27.15% |
| `conesep` | `42` | 39.68% | 37.79% | +1.89 pp | `False` | 78.96% | 38.76% (`792`) | 41.08% |
| `conesep` | `43` | 39.48% | 37.09% | +2.39 pp | `True` | 80.06% | 39.60% (`803`) | 41.67% |
| `conesep` | `44` | 38.19% | 37.99% | +0.20 pp | `False` | 78.96% | 39.14% (`792`) | 41.48% |
| **`conesep` mean** | `3 seeds` | - | - | **+1.50 pp** *(std `+1.15 pp`)* | **`False`** (`positive_below_2pp_threshold`) | 79.33% | 39.17% | 41.41% |
| `sprc` | `42` | 34.50% | 36.09% | -1.60 pp | `False` | 24.83% | 46.59% (`249`) | 48.16% |
| `sprc` | `43` | 35.00% | 35.59% | -0.60 pp | `False` | 23.43% | 48.51% (`235`) | 47.16% |
| `sprc` | `44` | 34.40% | 37.39% | -2.99 pp | `False` | 25.82% | 45.17% (`259`) | 47.96% |
| **`sprc` mean** | `3 seeds` | - | - | **-1.73 pp** *(std `+1.20 pp`)* | **`False`** (`negative_reversal`) | 24.69% | 46.76% | 47.76% |

### 4.2. `V06 / F26` PinPoint (`corpus_full 109,598`) & `E16` PinPoint (`corpus_test 8,609` Read-Only)

| Model | Seed | PP Base `NoRef mAP@10 / RefCopy@1` | PP `ref_neg NoRef mAP@10 / RefCopy@1` | PP Proxy `both_ok` Base -> RefNeg | E16 Balanced (`8.6k`) | E16 PCGrad (`8.6k`) | `Δ(PCGrad - Bal)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `clip4cir` | `42` | 0.1238 / 86.91% | 0.0486 / 0.67% | 65.91% -> 72.73% | 0.2319 | 0.2268 | -0.0050 |
| `clip4cir` | `43` | 0.1241 / 86.16% | 0.0454 / 0.75% | 59.09% -> 75.00% | 0.2304 | 0.2283 | -0.0022 |
| `clip4cir` | `44` | 0.1256 / 88.41% | 0.0500 / 0.97% | 56.82% -> 64.77% | 0.2317 | 0.2265 | -0.0052 |
| `conesep` | `42` | 0.2016 / 50.19% | 0.0913 / 0.45% | 67.05% -> 76.14% | 0.3517 | 0.3522 | +0.0004 |
| `conesep` | `43` | 0.2009 / 50.79% | 0.0879 / 0.37% | 71.59% -> 80.68% | 0.3497 | 0.3520 | +0.0022 |
| `conesep` | `44` | 0.1917 / 48.24% | 0.0810 / 0.45% | 64.77% -> 76.14% | 0.3491 | 0.3499 | +0.0007 |
| `sprc` | `42` | 0.1740 / 14.96% | 0.0754 / 0.75% | 76.14% -> 71.59% | 0.3115 | 0.3128 | +0.0013 |
| `sprc` | `43` | 0.1745 / 19.15% | 0.0916 / 0.52% | 73.86% -> 72.73% | 0.2997 | 0.2893 | -0.0104 |
| `sprc` | `44` | 0.1631 / 16.01% | 0.0773 / 0.52% | 71.59% -> 72.73% | 0.2987 | 0.2988 | +0.0001 |

### 4.3. `F24 (Limb Pose Blindness)` — Tách Bạch 3 Phép Đo (`E10 I_ref ROI`, `E04 text_tag_only`, `E05 F24 n=45 vs Non-F24 n=958`)

- **E10 `I_ref` diff-ROI masking (`n=45` EDIR regex episodes, box `0.38×0.38` area med=0.1440):** `mean_delta_roi_mask` med=+0.000816, `mean_delta_3rand_sham` med=+0.004062, `roi_minus_3sham` med=-0.001346 (`11/16 < 0`, `5/16 > 0`); chứa `11/45` (24.44%) ca regex false positive rõ rệt (VD: `query_id`: `1045`, `1273`, `1330`, `1998`, `2351`, `3165`).
- **E04 `F24_is_pose_text` (`text_tag_only`):** `16/16` fixed B=999, `5/5` refit B=99; native bal_acc `0.7273–0.8713` (med `0.8326`) vs lexical `0.7906`; `image_only_control` yếu `0.5801–0.6838` (med `0.5887`).
- **E05 kiểm tra mô tả trên EDIR `F24 (n=45)` vs `Non-F24 (n=958)` (`16` raw JSONLs):** `14/16` model đạt full-gallery `R@1` cao hơn trên `F24` (med `36.67%` vs `26.36%`, per-model diff med `+9.74 pp`); `score_add_dev R@1` med `61.11%` vs `39.09%`; pairwise med `63.33%` vs `57.25%`. **Lưu ý kỷ luật suy diễn:** đây **chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`11/45` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — do đó **KHÔNG đóng vai trò phản chứng bác bỏ `F24`** (tương tự E10 `I_ref` ROI-masking null không bác bỏ `F24`); nó chỉ cho thấy lát cắt EDIR `n=45` hiện có không ghi nhận suy giảm `R@1` thô và không xác nhận được `F24`, củng cố **`undetermined`**.

| Model | `F24 R@1 (n=45)` | `Non-F24 R@1 (n=958)` | `ΔR@1 (F24 - Non)` | `F24 adddev R@1` | `Non adddev R@1` | `F24 pair` vs `Non pair` | E10 `roi - 3sham` |
|---|---:|---:|---:|---:|---:|---|---:|
| `clip4cir` | 35.56% | 26.62% | +8.94 pp | 44.44% | 27.87% | 64.44% vs 58.14% | -0.00030 |
| `encoder` | 11.11% | 16.39% | -5.28 pp | 33.33% | 29.23% | 46.67% vs 49.58% | +0.00912 |
| `tgcir` | 17.78% | 17.64% | +0.14 pp | 35.56% | 25.89% | 44.44% vs 49.27% | +0.00338 |
| `limn` | 28.89% | 22.76% | +6.13 pp | 46.67% | 35.07% | 60.00% vs 56.26% | +0.00054 |
| `clvcnet` | 8.89% | 13.57% | -4.68 pp | 8.89% | 12.11% | 53.33% vs 45.93% | +0.00480 |
| `dcnet` | 22.22% | 14.20% | +8.03 pp | 13.33% | 13.57% | 46.67% vs 47.18% | -0.28393 |
| `qure` | 46.67% | 28.29% | +18.38 pp | 64.44% | 36.33% | 82.22% vs 59.81% | +0.00013 |
| `sprc` | 48.89% | 35.59% | +13.29 pp | 71.11% | 44.26% | 77.78% vs 66.49% | -0.00133 |
| `mtst_ptha` | 55.56% | 37.58% | +17.98 pp | 71.11% | 42.38% | 84.44% vs 66.08% | -0.00098 |
| `csmcir` | 40.00% | 25.16% | +14.84 pp | 57.78% | 36.95% | 73.33% vs 57.10% | -0.00328 |
| `hint` | 37.78% | 27.77% | +10.01 pp | 48.89% | 42.07% | 66.67% vs 59.39% | -0.00168 |
| `habit` | 40.00% | 26.72% | +13.28 pp | 64.44% | 41.23% | 60.00% vs 56.68% | -0.00554 |
| `intent` | 35.56% | 26.10% | +9.46 pp | 64.44% | 41.34% | 62.22% vs 57.41% | -0.00462 |
| `conesep` | 31.11% | 24.84% | +6.27 pp | 71.11% | 42.80% | 60.00% vs 56.78% | -0.00469 |
| `airknow` | 37.78% | 27.04% | +10.74 pp | 66.67% | 41.75% | 64.44% vs 59.19% | -0.00382 |
| `tme` | 53.33% | 33.92% | +19.41 pp | 66.67% | 41.75% | 84.44% vs 63.26% | -0.00136 |

## 5. `V05` Legacy 4-Combination & Leave-One-Combination-Out (LOO) Sensitivity (`effective_independent_units = 4`)

| Model | Method | `black+long_sleeve` | `blue+printed` | `red+solid` | `white+sleeveless` | Macro Mean | LOO Range (`[min, max]`) |
|---|---|---:|---:|---:|---:|---:|---|
| `clip4cir` | `atomic_mean` | 58.33% | 43.33% | 55.00% | 48.33% | **51.25%** | `[48.89%, 53.89%]` |
| `clip4cir` | `atomic_min` | 55.00% | 38.33% | 66.67% | 46.67% | **51.67%** | `[46.67%, 56.11%]` |
| `clip4cir` | `atomic_softmin` | 61.67% | 40.00% | 65.00% | 51.67% | **54.58%** | `[51.11%, 59.44%]` |
| `clip4cir` | `atomic_z_mean` | 58.33% | 46.67% | 60.00% | 53.33% | **54.58%** | `[52.78%, 57.22%]` |
| `clip4cir` | `atomic_z_min` | 60.00% | 45.00% | 58.33% | 48.33% | **52.92%** | `[50.56%, 55.56%]` |
| `clip4cir` | `atomic_z_softmin` | 63.33% | 45.00% | 56.67% | 50.00% | **53.75%** | `[50.56%, 56.67%]` |
| `clip4cir` | `joint` | 63.33% | 66.67% | 70.00% | 61.67% | **65.42%** | `[63.89%, 66.67%]` |
| `clip4cir` | `joint_BA` | 58.33% | 53.33% | 75.00% | 53.33% | **60.00%** | `[55.00%, 62.22%]` |
| `conesep` | `atomic_mean` | 63.33% | 55.00% | 55.00% | 58.33% | **57.92%** | `[56.11%, 58.89%]` |
| `conesep` | `atomic_min` | 75.00% | 63.33% | 60.00% | 65.00% | **65.83%** | `[62.78%, 67.78%]` |
| `conesep` | `atomic_softmin` | 75.00% | 63.33% | 60.00% | 65.00% | **65.83%** | `[62.78%, 67.78%]` |
| `conesep` | `atomic_z_mean` | 63.33% | 56.67% | 56.67% | 61.67% | **59.58%** | `[58.33%, 60.56%]` |
| `conesep` | `atomic_z_min` | 76.67% | 65.00% | 50.00% | 61.67% | **63.33%** | `[58.89%, 67.78%]` |
| `conesep` | `atomic_z_softmin` | 75.00% | 65.00% | 51.67% | 65.00% | **64.17%** | `[60.56%, 68.33%]` |
| `conesep` | `joint` | 78.33% | 66.67% | 75.00% | 65.00% | **71.25%** | `[68.89%, 73.33%]` |
| `conesep` | `joint_BA` | 75.00% | 63.33% | 71.67% | 66.67% | **69.17%** | `[67.22%, 71.11%]` |

### 5.2. `E15 Part B` Finite Absent-Target Pools (`top1_score` vs `margin`: `AUROC` & `FAR@90TPR`)

| Dataset (`provenance`) | `n_models` | `top1_score` `AUROC` med `[min, max]` | `top1_score` `FAR@90TPR` med `[min, max]` | `margin` `AUROC` med `[min, max]` | `margin` `FAR@90TPR` med `[min, max]` | Trạng thái nhãn |
|---|---:|---|---|---|---|---|
| PP `pool=16` (`100% official qrels`, `0` leaks) | 16 | **0.7170** `[0.4776, 0.7741]` | **64.50%** `[57.00%, 96.25%]` | 0.5108 `[0.4491, 0.5779]` | 90.50% `[84.50%, 95.00%]` | `confirmed_in_scope` |
| EDIR `pool=6` (`same-scene proxy` — chờ 120 blind items) | 16 | **0.5143** `[0.4987, 0.5539]` | **90.25%** `[82.00%, 94.00%]` | 0.5227 `[0.4893, 0.5553]` | 89.25% `[83.50%, 93.00%]` | `proxy_awaiting_human` |
| FIQ `pool=12` (`contradicting-caption proxy`, `14` unified) | 14 | **0.9251** `[0.7983, 0.9493]` | **25.62%** `[18.33%, 66.25%]` | 0.8768 `[0.7950, 0.8964]` | 39.79% `[27.08%, 74.58%]` | `proxy_awaiting_human` |

## 6. `E04 BH-FDR` Đối Chiếu Đầy Đủ Theo Tác Vụ & Danh Sách Đảo Trạng Thái (`11` & `10` Flips)

| Dataset / Task (`label_scope`) | Tổng ô | v2 `p_onesided` (`201/212`) | v3 `fixed_perm B=999` (`201/212`) | v3 `refit_perm B=99` (`57/60`) | Lexical Baseline |
|---|---:|---:|---:|---|---|
| `edir` / `F01_is_negation_text` | 16 | 16/16 | **16/16** | 5/5 | bal_acc 95.43% |
| `edir` / `F04_is_complex_text` | 16 | 16/16 | **16/16** | 5/5 | bal_acc 93.53% |
| `edir` / `F08_geom_vs_color` | 16 | 16/16 | **16/16** | 5/5 | bal_acc 95.16% |
| `edir` / `F09_cardinality_1to4` | 16 | 12/16 | **8/16** | 4/5 | MAE 0.5086 |
| `edir` / `F10_has_ocr_text` | 16 | 16/16 | **16/16** | 5/5 | bal_acc 93.65% |
| `edir` / `F23_is_genuine_subject_gaze` | 16 | 11/16 | **16/16** | 3/5 | bal_acc 89.95% |
| `edir` / `F24_is_pose_text` | 16 | 16/16 | **16/16** | 5/5 | bal_acc 79.06% |
| `fashioniq` / `collar` | 20 | 18/20 | **17/20** | 5/5 | - |
| `fashioniq` / `floral_print` | 20 | 20/20 | **20/20** | 5/5 | - |
| `fashioniq` / `graphic_logo` | 20 | 20/20 | **20/20** | 5/5 | - |
| `fashioniq` / `sleeves` | 20 | 20/20 | **20/20** | 5/5 | - |
| `fashioniq` / `stripes` | 20 | 20/20 | **20/20** | 5/5 | - |

- **Các ô thất bại trong `full_pipeline_refit_perm (B=99)` (`3/60`):** `edir|qure|F09_cardinality_1to4` (`p=0.59, q=0.5900`), `edir|qure|F23_is_genuine_subject_gaze` (`p=0.07, q=0.0712`), `edir|conesep|F23_is_genuine_subject_gaze` (`p=0.05, q=0.0517`).
- **10 ô đảo trạng thái giữa v2 `p_onesided` vs v3 `fixed B=999`:** `edir|clip4cir|F23_is_genuine_subject_gaze` (`v2=False -> v3=True, q=0.0012`), `edir|encoder|F09_cardinality_1to4` (`v2=True -> v3=False, q=0.0679`), `edir|tgcir|F23_is_genuine_subject_gaze` (`v2=False -> v3=True, q=0.0172`), `edir|limn|F23_is_genuine_subject_gaze` (`v2=False -> v3=True, q=0.0236`), `edir|dcnet|F23_is_genuine_subject_gaze` (`v2=False -> v3=True, q=0.0012`), `edir|csmcir|F09_cardinality_1to4` (`v2=True -> v3=False, q=0.0634`), `edir|hint|F09_cardinality_1to4` (`v2=True -> v3=False, q=0.0652`), `edir|habit|F09_cardinality_1to4` (`v2=True -> v3=False, q=0.0553`), `edir|conesep|F23_is_genuine_subject_gaze` (`v2=False -> v3=True, q=0.0153`), `fiq_v01|clvcnet|collar|dress` (`v2=True -> v3=False, q=0.0504`).

## 7. Ví Dụ & Phản Ví Dụ Per-Query Thực Trích Trực Tiếp Từ Raw JSONLs

### 7.1. `V03 edir_v03_holdout (n=120)` — Cân Bằng Giữa Neo Ảnh Gốc (`Scene@1`) & Sắp Hạng Nội Cảnh (`FWS_R@1`)

| Model | Trường hợp | `query_id` (`cat`) | `baseline` (`rk / r1 / fws / marg`) | `vis_zero` (`rk / r1 / fws / marg`) | `top4_mask` vs `sham4` (`r1 / marg`) | Diễn giải |
|---|---|---|---|---|---|---|
| `conesep` | **Rescue `FWS_R@1`** (`vis_zero`) | `1929` (`replace`) | `rk=48, r1=0, fws=0, m=-0.3412` | `rk=1678, r1=0, fws=1, m=+0.0279` | - | Bỏ `I_ref` phá neo cảnh (`rk` văng xa top-1) nhưng đảo đúng ứng viên tốt nhất **bên trong cảnh** (`fws=0->1`, margin dương mạnh) |
| `conesep` | **Phản ví dụ (`Scene@1` sập)** | `561` (`material`) | `rk=1, r1=1, fws=1, m=+0.0102` | `rk=10217, r1=0, fws=1, m=+0.0004` | - | Xóa `I_ref` vẫn giữ đúng thứ hạng trong cảnh (`fws=1`) nhưng kéo `rank` từ `1 -> 10217` do không còn nhận diện được cảnh |
| `conesep` | `top4_mask` vs `sham4` | `2463` (`spatial`) | `rk=2, r1=0, m=-0.0039` | - | `top4 r1=1 (+0.0080)` vs `sham r1=0 (-0.0046)` | Dao động đơn lẻ giữa top4-norm và rand4-sham mang tính đối xứng hai chiều |
| `sprc` | **Rescue `FWS_R@1`** (`vis_zero`) | `127` (`color`) | `rk=19, r1=0, fws=0, m=-0.1263` | `rk=160, r1=0, fws=1, m=+0.1810` | - | Bỏ `I_ref` phá neo cảnh (`rk` văng xa top-1) nhưng đảo đúng ứng viên tốt nhất **bên trong cảnh** (`fws=0->1`, margin dương mạnh) |
| `sprc` | **Phản ví dụ (`Scene@1` sập)** | `3462` (`style`) | `rk=1, r1=1, fws=1, m=+0.0199` | `rk=13612, r1=0, fws=1, m=+0.0149` | - | Xóa `I_ref` vẫn giữ đúng thứ hạng trong cảnh (`fws=1`) nhưng kéo `rank` từ `1 -> 13612` do không còn nhận diện được cảnh |
| `sprc` | `top4_mask` vs `sham4` | `3462` (`style`) | `rk=1, r1=1, m=+0.0199` | - | `top4 r1=1 (+0.0161)` vs `sham r1=0 (-0.0021)` | Dao động đơn lẻ giữa top4-norm và rand4-sham mang tính đối xứng hai chiều |

### 7.2. `E05 Minimal Shortlist K=50` (EDIR) & `V07 GME PinPoint corpus_full (109,598)`

| Nguồn JSONL | Trường hợp | `query_id` (`cat`) | Chỉ số thực tế trích từ JSONL | Ghi chú kỹ thuật |
|---|---|---|---|---|
| `e05_shortlist_k50_conesep_edir` | **Pure Scorer Defect (`F29`)** | `36` (`color`) | `hit@50=True`, `fus R@1=0 -> score_add_dev R@1=1` | GT đã có trong Top-50 của fusion nhưng `fusion_native` xếp sau sibling; `score_add_dev` đặt đúng top-1 |
| `e05_shortlist_k50_conesep_edir` | **Phản ví dụ (Fusion thắng)** | `86` (`color`) | `fus R@1=1 -> score_add_dev R@1=0` | `fusion_native` thắng được `score_add_dev` (không phải fusion luôn tệ ở mọi câu) |
| `e05_shortlist_k50_conesep_edir` | **Shortlist Miss (giữ mẫu số)** | `1892` (`replace`) | `shortlist_hit=False`, `rerank R@1=0` | Không ép chèn positive vào pool `K=50` |
| `e05_shortlist_k50_sprc_edir` | **Pure Scorer Defect (`F29`)** | `33` (`color`) | `hit@50=True`, `fus R@1=0 -> score_add_dev R@1=1` | GT đã có trong Top-50 của fusion nhưng `fusion_native` xếp sau sibling; `score_add_dev` đặt đúng top-1 |
| `e05_shortlist_k50_sprc_edir` | **Phản ví dụ (Fusion thắng)** | `14` (`color`) | `fus R@1=1 -> score_add_dev R@1=0` | `fusion_native` thắng được `score_add_dev` (không phải fusion luôn tệ ở mọi câu) |
| `e05_shortlist_k50_sprc_edir` | **Shortlist Miss (giữ mẫu số)** | `207` (`color`) | `shortlist_hit=False`, `rerank R@1=0` | Không ép chèn positive vào pool `K=50` |
| `pinpoint_corpus_full` (GME-2B) | **`RefCopy@1` Fail trên 109k** | `query_00019` (`Context Fit/Travel`) | `ref_copy_at1=True`, `raw_ap10=0.0250`, `noref_ap10=0.0333`, `pos_ranks_noref=[3, 80, 116]` | GME-2B vẫn tự sao chép chính `I_ref` ở hạng 1 trong kho `109,598` |
| `v07_gme_pp_e05` (GME-2B) | **Hiếm `F29` (`I+ T+ F-`)** | `query_01866` (`Complement`) | `m_img=+0.0593, m_txt=+0.0280, m_fus=-0.0343` | `6/589` (`1.02%`) trường hợp hiếm GME bị `F29` ở cặp verified |
| `v07_gme_pp_e05` (GME-2B) | **Synergy (`I- T- F+`)** | `query_00571` (`Context Fit`) | `m_img=-0.0215, m_txt=-0.0503, m_fus=+0.0245` | Cả img-only & txt-only đều âm nhưng fusion dương (`22` ca trên PP 109k) |

## 8. Bảng Kiểm Định Sống Bắt Buộc Mục 13 (`T01–T22` — `22/22 PASSED`)

| `test_id` | Mục 13 | Tiêu đề | Input tóm tắt | Kỳ vọng (`Expected`) | Thực đo (`Actual`) | Trạng thái |
|---|---|---|---|---|---|---|
| **T01** | `1` | 11th positive best & qrels order invariance | `n_positives=11, pos_10_score=0.95` | `best_pos_id=pos_10, qrels_order_invariant=True` | `orig=pos_10, shuf=pos_10, cos=1.0` | `PASS` |
| **T02** | `2` | Multi-positive ties by global ID, ref==pos raw vs NoRef, missing image guard | `gallery=['img_b', 'img_a', 'ref_0', 'neg_1'], tied_scores=[0.8, 0.8, 0.8, 0.4], ref_in_pos=True` | `top1=img_a, raw_eff_pos=3, noref_eff_pos=2, missing_caught=True` | `raw_top1=img_a, raw_eff_pos=3, noref_eff_pos=2, missing_caught=True` | `PASS` |
| **T03** | `3` | E13 positive-preserving monotonicity (oracle>=full, oracle-random<0, zero-pos in denom) | `pos=0.8, same_neg=0.9, other=[0.2, 0.1]` | `r1_full=0.0, r1_oracle=0.0, r1_random=1.0, oracle_minus_rand=-1.0` | `r1_full=0.0, r1_oracle=0.0, r1_random=1.0, oracle_minus_rand=-1.0` | `PASS` |
| **T04** | `4` | Gallery nested prefixes & rank monotonicity under fixed scorer/ties | `sizes=[10, 25, 50, 101]` | `nested=True, monotonic_tie_ranks=True` | `nested=True, ranks_mixed=[10, 25, 50, 101], monotonic=True` | `PASS` |
| **T05** | `5` | E05 rescue/harm identity & ties separated from wrong | `n_synth=6` | `identity_gap=0.0, n_any_tie=2, q1665_ok=True` | `vs_baseline={'n_non_tie': 4, 'n_any_tie': 2, 'rescue': 1, 'harm': 2, 'both_right': 1, 'both_wrong': 0, 'acc_F_non_tie': 0.5, 'acc_B_non_tie': 0.75, 'delta_acc_F_minus_B': -0.25, 'rescue_minus_harm_over_N': -0.25}, n_Ipos_Tpos_Ftie=1, q1665_ok=True` | `PASS` |
| **T06** | `6` | Overlapping valid sets allow same pick; disjoint sets require forced flip | `overlap=[['L20', 'L40'], ['L20']], disjoint=[['L60'], ['L20']]` | `overlap_both_valid=True, disjoint_same_valid=False, disjoint_flip=True` | `overlap=True, disjoint_same=False, disjoint_flip=True` | `PASS` |
| **T07** | `7` | printed+long_sleeve valid for BOTH axes; missing caption -> unknown (never absent) | `cap_both=is black, printed, and has long sleeves, cap_missing=is a black dress` | `sleeve_valid=True, pattern_valid=True, missing_valid=unknown` | `sleeve_valid=True, pattern_valid=True, missing_valid=unknown` | `PASS` |
| **T08** | `8` | E08 valid-set atomic success != designated target, unknown bounds, drop union identity | `n_episodes=3, ep1_non_designated_atomics=True, ep2_unknown_top1=True` | `D=2, bounds_unknown=[0.5, 1.0], identity_gap_lt_1e-12=True, legacy_all_n=1` | `D=2, conditional_joint_drop={'k_invalid': 1, 'k_unknown': 1, 'k_valid': 0, 'n_D': 2, 'point_verified': 0.5, 'bounds_unknown': [0.5, 1.0]}, identity_gap=0.0, legacy_all={'k': 1, 'n': 1, 'rate': 1.0}` | `PASS` |
| **T09** | `9` | V04 3-clause compensation, 2-clause mean=0.595 check & extreme logit soft-min stability | `cand0_3cl=[0.99, 0.99, 0.2], cand1_3cl=[0.7, 0.7, 0.7], extreme=[10000.0, -10000.0]` | `argmax_mean_3cl=0, argmax_min_3cl=1, argmax_softmin_3cl=1, extreme_finite=True` | `mean_3cl=[0.7267, 0.7], softmin_3cl=[0.2549, 0.7], mean_2cl_0=0.595, extreme_softmin=[-9999.989013877113, -10000.0, 5000.0]` | `PASS` |
| **T10** | `10` | V05 catches synonym leak ('longer sleeves'), unknown blocks cert, combination_id cluster=4 + LOO | `syn_cap=is longer with longer sleeves and is shiny black, n_combos=4, n_episodes=80` | `syn_leaks_ge_1=True, zero_leak_cert=False, n_clusters_combo=4, loo_count=4` | `syn_leaks=1, zero_leak_cert=False, n_clusters_combo=4, loo_count=4` | `PASS` |
| **T11** | `11` | Multi-positive masked atomic InfoNCE keeps distinct valid IDs positive, penalizes preserve_ok=False, masks unknown | `relevance_expected=[1, 1, -1, 0, -1]` | `rel=[1, 1, -1, 0, -1], unk_grad=0.0, both_pos_grad_lt_0=True` | `rel=[1, 1, -1, 0, -1], grads=[-14.0448, -0.046327, 14.091127, 0.0, 0.0], stats={'n_rows': 1, 'n_active': 1, 'n_skipped_no_supervision': 0, 'frac_pos': 0.4, 'frac_neg': 0.4, 'frac_unknown': 0.2, 'mean_pos_per_active_row': 2.0}` | `PASS` |
| **T12** | `12` | F26 rejects proxy_heuristic in production; requested category change is NOT a preserve error | `query=Make a cozy home accessory based on this coat` | `proxy_rejected=True, preserve_violated=0, both_ok=1` | `proxy_rejected=True, f26_counts={'edit_satisfied': 1, 'preserve_satisfied': 1, 'preserve_violated': 0, 'preserve_unknown': 0, 'preserve_not_applicable': 0, 'both_ok': 1}, n_req_cat_chg=1` | `PASS` |
| **T13** | `13` | V03 real _blip2_qformer_query_hook noop==0.0, 0:32 mask & 32: bit-identical, gallery 5th-order tag guard | `qformer_shape=[2, 40, 16], single_vec_shape=[2, 16]` | `noop_diff_0=True, txt_slice_diff_0=True, n_zeroed_q_tokens=4, pass2_untouched=True, gallery_mislabel_blocked=True` | `noop_diff_qf=0.0, noop_diff_sv=0.0, n_zeroed_q_tokens_b0=4, txt_slice_diff=0.0, pass2_diff=0.0, gal_mislabel_blocked=True` | `PASS` |
| **T14** | `14` | Scene@1 != R@10>=0.90 proxy; ForcedWithinScene_R@1 vs CondR@1_given_Scene1 denominators separated | `n_queries=4, r10=1.0, n_scene1_hits=2` | `scene_at_1=0.5, fws_denom=4, cond_denom=2, product_equals_full_r1=True` | `n_queries=4, R@1=0.25, R@10=1.0, epoch_1_val_r10_ge_090_proxy=True, Scene@1=0.5, ForcedWithinScene_R@1=0.5, fws_denom=4, CondR@1_given_Scene1=0.5, CondR@1_denom=2, e17_renamed_proxy_count=1` | `PASS` |
| **T15** | `15` | E04 hand-computed BH-FDR match, empirical perm p=(1+b)/(B+1), group-preserving permutation guard | `p_raw=[0.001, 0.01, 0.04, 0.2]` | `q_bh=[0.004, 0.02, 0.053333, 0.2], reject=[True, True, False, False], group_split_rejected=True` | `q_bh_ind=[0.004, 0.02, 0.053333, 0.2], q_bh_prod=[0.004, 0.02, 0.053333, 0.2], reject=[True, True, False, False], perms_preserve_20seeds=True, p_perm=0.03` | `PASS` |
| **T16** | `16` | E16 wraparound detection (24 unique != 192 draws) via audit_e16_readonly & seed init_hash check | `n_unique=24, n_batches=12, batch_size=16` | `wraparound=True, reset_hashes_unique=1, per_seed_hashes_unique=3` | `audit_vehicles={'n_batches': 12, 'total_draws': 192, 'n_unique_queries': 24, 'wraparound': True, 'strictly_disjoint': False}, prod_e16_vehicles={'n_queries': 24, 'n_batches': 12, 'batch_size': 16, 'wraparound': True, 'total_draws': 192, 'min_repeated_query_slots': 168, 'max_unique_queries_possible': 24, 'pigeonhole_overlap_ratio': 0.875, 'iid_bootstrap_invalid_due_to_wraparound': True}, reset_unique=1, per_seed_unique=3` | `PASS` |
| **T17** | `17` | E15 multi-positive absent replaces all pos, equal pool size, rank>1 top1 unchanged, unknown blocks cert | `n_pos=3, pool_size=12, top1_neg=0.9, pos_scores=[0.5, 0.45, 0.4]` | `absent_pos=0, top1_equal=True, unknown_certified_absent=0` | `absent_pos=0, top1_pres=0.9, top1_abs=0.9, agg_unk={'n_total': 1, 'n_episodes_with_bank_scores': 1, 'e15_bank_status': 'locked_e15_float_bank_loaded', 'n_certified_present': 1, 'n_certified_absent': 0, 'n_unverified_due_to_unknown': 1, 'n_contaminated_valid_in_absent': 0, 'n_certified_pairs': 0, 'auroc_top1_certified': None, 'auroc_margin_certified': None}` | `PASS` |
| **T18** | `18` | Blind pack zero-leak + single-rater no agreement + order-invariant unresolved + synthetic rejected | `n_items=3` | `clean=True, dirty=False, single_agree=not_applicable_single_rater, unresolved=1, synth_blocked=True` | `clean=True, dirty=False, single_agree=not_applicable_single_rater, dual_unresolved=[1, 1], synth_blocked=True` | `PASS` |
| **T19** | `19` | Save->load->eval parity < 1e-6 (1-vec & multi-vec), per_episode_records retained, config mismatch blocked | `dim=64, mv_tokens=32` | `max_diff_lt_1e-6=True, n_records=6, mismatch_blocked=True` | `diff_1v=0.0, diff_mv=0.0, n_records=6, mismatch_blocked=True` | `PASS` |
| **T20** | `20` | CLI filters, idempotent skip, non-overwriting cohort invalidation, deferred job guard | `run_id=t20_run` | `deferred=deferred_out_of_scope, idempotent=skipped_idempotent, old_untouched=True` | `deferred=deferred_out_of_scope, run2_status=skipped_idempotent, run3_invalidated=['recompute_only'], old_untouched=True` | `PASS` |
| **T21** | `21` | E05 minimal K=5 shortlist: no pos injection, misses stay in denom, same_score parity, 1-vec & multi-vec | `n_queries=4, k_shortlist=5` | `recall_at_5=0.5, direct_R1=0.25, same_score_parity=True` | `res_1v={'n_queries': 4, 'k_shortlist': 5, 'shortlist_recall_at_K': 0.5, 'rerank_R1_conditional_on_hit': 0.5, 'direct_end_to_end_R1': 0.25, 'same_score_control_R1': 0.0, 'baseline_full_R1': 0.0}, res_mv_same_score_parity=True` | `PASS` |
| **T22** | `22` | Injected headline error caught, semantic_confirmed gate, import/recompute CLI & 1-vec/multi-vec smoke | `injected_delta=0.05, real_slice_n=5` | `inj_caught=True, cov_blocked=1, selftest_passed=True, cli_ok=True, scorer_smoke=True` | `inj={'caught': True, 'injected_delta': 0.05, 'detected_errors': ['f29_cond mismatch: raw=0.333333 vs rep=0.383333']}, cov_errs=['Coverage cell `F04_E08` claims `semantic_confirmed` while label_status=`awaiting_human`!'], selftest={'passed': True, 'prod_rejected_synthetic': True, 'synth_summary': {'n_items': 4, 'cohens_kappa': 0.8181818181818182, 'n_disagreements_pre': 2, 'n_unresolved': 1, 'agg_gpu_calls': 0}, 'real_slice_summary': {'n_items': 5, 'n_slots_resolved': 34, 'used_real_locked_bank_items': 5, 'agg_gpu_calls': 0}}, cli_ok=True, scorer_smoke=True` | `PASS` |

## 9. Kiểm Chứng Đối Chiếu Reducer Độc Lập, Import/Recompute Selftest & Artifact SHA-256

### 9.1. Kết Quả Chạy Trực Tiếp Reducer Độc Lập (`verify_v3` pure functions)

| Hạng mục kiểm chứng | Kết quả | Chi tiết đo được |
|---|---|---|
| E05 v2 JSONL vs summary (48 models -> 52 entries) | **`PASS`** | 52/52 parity < 1e-4 |
| V07 GME EDIR E05 JSONL vs summary | **`PASS`** | errors=0 |
| V07 GME PinPoint corpus_full (109,598) E05 + Gallery + K=50 JSONLs | **`PASS`** | errors=0 |
| V03 mechanism + holdout (6 JSONLs) | **`PASS`** | errors=0 |
| E05 minimal K=50 shortlist (3 JSONLs) | **`PASS`** | errors=0 |
| E04 Family 1 BH-FDR (212 tests) | **`PASS`** | q_bh mismatches=0 |
| Injected +0.05 headline error fixture catch (T22) | **`PASS`** | caught=True, errs=['f29_cond mismatch: raw=0.333333 vs rep=0.383333'] |

### 9.2. Selftest Pipeline Nhập Nhãn & Tái Tính Không GPU (`import_recompute_selftest_v3.json`)

- **`passed = True`**, **`prod_rejected_synthetic = True`** (production mode từ chối thành công nhãn `synthetic_test_only`).
- **Fixture tổng hợp (`synth_summary`):** `4` items, Cohen's `kappa = 0.8182`, phát hiện `2` bất đồng trước trọng tài, giữ `1` bất đồng không tự giải bằng thứ tự CSV, `agg_gpu_calls = 0`.
- **Lát dữ liệu thật (`real_slice_summary`):** `5` items thật (`34` slots, ghép thành công `5` candidate score banks khóa thật trên đĩa), **`agg_gpu_calls = 0`**.

### 9.3. Sổ SHA-256 Đầy Đủ Toàn Bộ Artifact Chính (`20261201_repair_v3`)

| Đường dẫn artifact | Bytes | Full SHA-256 |
|---|---:|---|
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/manifest_blind.json` `` | 436 | `b37282a70e323d43e69432fdfc5f75ad96efcfd430c6f1326aa5ea8397570460` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/e04_fdr/e04_fdr_v3.json` `` | 438,364 | `bf80ab9a17e58d90da57064e0c8c8a1e247527808baf5ffa975b1867e889bc62` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json` `` | 88,349 | `ceb5c7e55bdfca68e94a4123390d37e3690c84b18c19da5372d7315bc66b5597` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/e08_fiq_4state_stratified_split.json` `` | 8,523 | `cbce6cf7bb66e7229f51b19a878a8a1391a9a2ed8a7426b2607aba525bb4ddbb` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/locked_candidate_banks_summary.json` `` | 35,115 | `a04acc581c92f6894088538f023f5903b3c959c7f7d89baa85be23d37b51f425` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/manifest/test_v3_results.json` `` | 17,754 | `d7f0d1d0c06bf87762f91249903f51c5ea420ce6fbc6b4ef8e26f8162cab0615` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json` `` | 1,330,513 | `ff62cb29b136f3d3b7b9f51bd8bf5be8b0b4eae2b343134ff89ad197d7f515e9` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e05_independent_recompute.json` `` | 465,857 | `302f51d22b3e92818853025235ef9734c233550652db4662e4eb77b862bd72ca` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json` `` | 302,982 | `c2e7a9a34ab2b536cb1657b4c3c4f1be3339f2dac3763c0395a066b2e3ea4334` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e13_reanalysis.json` `` | 24,432 | `e94a6bf4c9e81717c6eb242675d5ab863b4b6c836dc25f0b66d90fc3f0ae62f0` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e16_readonly_audit.json` `` | 49,878 | `6773d6a18b5060418856c77fa36529583132e034c3458b5f7ff7741efafa8e09` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/recompute_core_v3_summary.json` `` | 2,093 | `f61f55cf7b16ade46f66c50514f8559414103f7193ae93ffe7088c465423965f` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json` `` | 272,380 | `360180079be012f56d07a1decf2eb36d600ca4309ee8d6f9a970f054c0ab7c83` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute_only_v3.json` `` | 12,357 | `ca3cbfdcbbbc3fdd51a8f26cf2c2e6a2baa67ce080b81064ec280319cadd28be` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/edir_v03_holdout_manifest.json` `` | 126,502 | `3df9ec501d78f06e9976cb220464fd10319e5b00aaaf1ad92bad28a4adbdd5ff` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_mechanism_and_holdout_summary.json` `` | 719,073 | `dda4b0bc65b4186c17a93cfb891f4f34848bcb69f2b4e4d0fbb7f41cd9390c6d` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/embedding_cache_manifest.json` `` | 2,223 | `3c6eadea441127505cfda437a54e35f6dc82749b6fdee213aa29a2cf530bcc11` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/pinpoint_corpus_test_parity.json` `` | 5,109 | `ef40b028d1ad311f1e5d393939a3d9418f7d3c781d8b23741c8bd4a836d2123f` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50.json` `` | 37,946 | `dbac04afb2d7268eb620ce35f0a6164cbd6b01210dad8a36948a83c8b4e8e328` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json` `` | 87,948 | `d097996c26d241264e27544f7b1ec576e0e26469ccf85b6a9c311b24d2611eea` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/verification/import_recompute_selftest_v3.json` `` | 353 | `8bd100209daf0ad1c7b7707b37105e14ac1f2e6b107749a61922a9ac360674f8` |