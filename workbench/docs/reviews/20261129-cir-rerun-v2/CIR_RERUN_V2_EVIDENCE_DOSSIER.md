# Hồ Sơ Bằng Chứng Thực Nghiệm Rerun v2 (`CIR_RERUN_V2_EVIDENCE_DOSSIER`)

> Tài liệu đối chứng toàn bộ 16 mô hình × 3 tập dữ liệu, V03, V05, V06 (99+18 runs), V07 GME, E04 dev-locked, và kiểm toán truy nguyên từng query cho [CIR_RERUN_V2_REPORT.md](CIR_RERUN_V2_REPORT.md).

## 1. Kiểm Toán Nguồn Gốc, SHA-256 Digest & Unit Tests (`UT01–UT15`)

- **Git HEAD:** `e1638a9b55654b1ff890939162858c0f105d6290` | **Base v1 commit:** `e1638a9b55654b1ff890939162858c0f105d6290` | **v1 untouched:** `doc_clean=True`, `art_clean=True`.
- **Cross-check độc lập E05 raw JSONL:** `52` ô khớp tuyệt đối (`0` mismatch).

| Artifact v2 (nguồn local gitignored / bản sao tracked) | SHA-256 |
|---|---|
| [run_manifest_v2.json](run_manifest_v2.json) (nguồn local: `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/run_manifest_v2.json`) | `39e322b73b912883...aec3ba14` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/reuse_manifest_v2.json` *(local gitignored artifact)* | `a87bbb4d77e8d0ab...7e575207` |
| [unit_test_results.json](unit_test_results.json) (nguồn local: `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/unit_test_results.json`) | `5e3c2b605d921082...ccbc09a9` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/cohorts_v2.json` *(local gitignored artifact)* | `c35c151caeb370d5...b3bc71e0` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v05_compositional/v05_clip4cir.json` *(local gitignored artifact)* | `b57fd333de38a3fb...3f1c1a12` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v05_compositional/v05_conesep.json` *(local gitignored artifact)* | `3fd6c97216d23e68...e08563e7` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v06_training/v06_edir_caliper_match.json` *(local gitignored artifact)* | `946f105e8f0cac6f...1f82ce85` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v07_gme_generalist/DONE.json` *(local gitignored artifact)* | `a194566aa8ec7f62...36db45dc` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v07_gme_generalist/v07_gme_edir.json` *(local gitignored artifact)* | `43873492ec751855...f27f50ed` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v07_gme_generalist/v07_gme_fashioniq.json` *(local gitignored artifact)* | `3dc18f376b95f182...b0a80529` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v07_gme_generalist/v07_gme_pinpoint.json` *(local gitignored artifact)* | `cd75cf4b30482f4e...e6ca165b` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/e18_v2_blind_audit/sealed_admin/v08_status.json` *(local gitignored artifact)* | `41b33cfe1f1bc1f9...a678de37` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/e18_v2_blind_audit/sealed_admin/self_test_audit.json` *(local gitignored artifact)* | `60d168529b735c30...ea40293b` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/e18_v2_blind_audit/blind_release/rating_sheet_template.csv` *(local gitignored artifact)* | `5ff6ec133a472c7c...f9847513` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v1_reanalysis/v1_e05_reanalysis.json` *(local gitignored artifact)* | `1691e32a49f69f87...4d4e3dbd` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v1_reanalysis/v1_e08_reanalysis.json` *(local gitignored artifact)* | `f783c28b4afc82d3...ead91736` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v1_reanalysis/v1_e16_fairness_reanalysis.json` *(local gitignored artifact)* | `5eea23cf2c341741...32c46330` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/v1_reanalysis/v1_e17_history_reanalysis.json` *(local gitignored artifact)* | `8a67dfe07bc20f99...5d4d0706` |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/aggregated/e04_probes_v2.json` *(local gitignored artifact)* | `30d8d6d0d46ce0bd...e7229456` |

| Test ID | Mô tả kiểm thử bắt buộc | Trạng thái | Kết quả đo thực tế |
|---|---|---|---|
| `UT01_E01_11th_positive` | 11 positives (#11 best), qrels order invariance | `PASS` | `{"orig_best":"pos_10","shuf_best":"pos_10","macro_diff":0.0}` |
| `UT02_E03_prefix_nesting_ties` | Strict subset nesting, full equality, monotonic ties | `PASS` | `{"nested":true,"tie_ranks_mixed":[10,25,50,101],"monotonic":true}` |
| `UT03_E05_rescue_harm_q1665` | Acc(F)-Acc(B)==(rescue-harm)/N, tie accounting & ConeSep q1665 regression | `PASS` | `{"vs_baseline":{"n_non_tie":4,"n_any_tie":2,"rescue":1,"harm":2,"both_right":1,"both_wrong":0,"acc_F_non_tie":0.5,"acc_B_n...` |
| `UT04_E06_valid_sets` | Overlapping natural darker vs disjoint 1-step ladder forced flip | `PASS` | `{"overlap":{"valid_sets_disjoint":false,"forced_flip_required":false,"ok_r1":true,"ok_r2":true,"both_valid":true,"same_cho...` |
| `UT05_E07_polarity_validation` | Rejects scope/polarity mismatch, detects ties & strict bidirectional flip | `PASS` | `{"bad_scope":false,"same_pol":false,"tie":"tie","bidir":"strict_bidirectional_ok"}` |
| `UT06_E08_any_all_drop_identity` | A=T,B=F,AB=F enters ANY only; drop_any==drop_A+drop_B-drop_both | `PASS` | `{"any":{"k":2,"n":3,"rate":0.6666666666666666},"all":{"k":1,"n":2,"rate":0.5},"4state":{"D":4,"N":5,"D_over_N":0.8,"state_...` |
| `UT07_V04_compensation_mean_vs_min` | (0.99,0.99,0.20) vs (0.70,0.70,0.70): mean fails, min & soft-min pass | `PASS` | `{"mean":[0.7267,0.7],"min":[0.2,0.7],"soft_min":[0.2549,0.7]}` |
| `UT08_E15_finite_multipos_pools` | Equal-size present/ctrl/absent pools, 0 pos in absent, 3 pos in ctrl | `PASS` | `{"sizes":[12,12,12],"pos_counts":[3,3,0]}` |
| `UT09_E18_dup_rater_ties_ht_ci` | Duplicate rater blocked, 1-1 tie unresolved (order-invariant), exact HT weight | `PASS` | `{"dup_blocked":1,"item_0002":"unresolved","ht_model_error":0.4545}` |
| `UT10_E02_mask_gradient_isolation` | Inactive extra-neg has 0.0 grad; active extra-neg has nonzero grad | `PASS` | `{"inactive_grad_max":0.0,"active_grad_min":0.1810254603624344}` |
| `UT11_E01_zero_shift_nan_and_keys` | E01 returns best_mag_ratio & is_zero_shift; zero-shift NaN never poisons non-deg macro | `PASS` | `{"zero_deg":true,"best_deg_macro_mr":1.999999999999999,"best_ok_mr":1.999999999999999,"best_ok_deg":false}` |
| `UT12_V05_latin_square_split_integrity` | V05 seen_test/dev ⊆ train_combo_keys, train∩unseen==∅, 0 image leaks, striped/short_sleeve in train | `PASS` | `{"seen_test_in_train":true,"seen_dev_in_train":true,"train_unseen_overlap":0,"counts":{"train_combo":1175,"train_single":6...` |
| `UT13_E03_multipos_hypgeom_and_multiseed` | Multi-pos HypGeom uses N-n_pos & sz-n_pos; crossfit obs_fold averages all seeds | `PASS` | `{"exact_rank":8.1579,"mc_rank_800seeds":8.1675,"exact_zp10":0.0852,"mc_zp10_800seeds":0.0775,"oos_mean_obs":0.6333}` |
| `UT14_E13_independent_list_and_sz_pool` | Independent pred pool never force-injects missed pi; size-matched random pool always keeps pi | `PASS` | `{"len_pred_pool":25,"pi4_in_pred":true,"pi5_not_injected":true,"sz_pool_always_has_pi":true}` |
| `UT15_E14_csls_self_exclusion` | Self-excluded CSLS r_t removes calibration vs non-calibration self-similarity bias | `PASS` | `{"naive_rt0":0.4667,"naive_rt10":0.2,"unbiased_rt0":0.2,"unbiased_rt10":0.2,"unbiased_score_diff":0.0}` |

## 2. Bảng Toàn Bộ 16 Mô Hình — Parity, `E05` Full Gallery, Sign Cube `(I, T, F)` & Shortlist `K=50`

| Model | Family / Note | EDIR Parity1 | EDIR Fus R@1 | EDIR AddDev R@1 | EDIR CompatAdd | EDIR F29 cond | EDIR Resc/Harm | FIQ Fus R@10* | FIQ AddDev R@10* | PP Parity1 | PP Fus mAP10* | PP AddDev mAP10* | PP F29 cond |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **clip4cir** | `clip` | 100.00% | 27.02% | 28.61% | N/A | 0.00% | 48/18 | 43.33% | 42.33% | 99.63% | 0.1092 | 0.1138 | 0.16% |
| **encoder** | `clip` | 100.00% | 16.15% | 29.41% | N/A | 6.62% | 47/92 | 48.00% | 46.33% | 100.00% | 0.1643 | 0.1599 | 0.00% |
| **tgcir** | `clip` | 100.00% | 17.65% | 26.32% | N/A | 0.38% | 28/96 | 40.00% | 33.67% | 100.00% | 0.1449 | 0.1302 | 0.47% |
| **limn** | `clip` *(3ckpt)* | 100.00% | 23.03% | 35.59% | N/A | 1.72% | 42/31 | 46.33% | 46.17% | 100.00% | 0.1923 | 0.2102 | 0.32% |
| **clvcnet** | `classic` *(3ckpt)* | 100.00% | 13.36% | 11.96% | N/A | 6.63% | 113/120 | 20.33% | 12.50% | 100.00% | 0.0055 | 0.0252 | 11.91% |
| **dcnet** | `classic` | 100.00% | 14.56% | 13.56% | N/A | 11.86% | 57/44 | 26.33% | 2.67% | 99.85% | 0.0100 | 0.0217 | 13.82% |
| **qure** | `blip2_vitl` | 100.00% | 29.11% | 37.59% | 37.69% | 8.22% | 74/124 | 51.83% | 45.83% | 100.00% | 0.1674 | 0.1912 | 2.29% |
| **sprc** | `blip2_evag` | 100.00% | 36.19% | 45.46% | 46.16% | 10.00% | 109/105 | 50.17% | 44.17% | 100.00% | 0.1821 | 0.2006 | 1.82% |
| **mtst_ptha** | `blip2_evag` *(CIRR→FIQ)* | 100.00% | 38.38% | 43.67% | 43.77% | 7.89% | 104/99 | 36.50% | 36.67% | 100.00% | 0.1813 | 0.1874 | 3.16% |
| **csmcir** | `blip2_evag` | 100.00% | 25.82% | 37.89% | 39.48% | 10.83% | 88/116 | 54.33% | 50.33% | 100.00% | 0.2330 | 0.1959 | 0.63% |
| **hint** | `blip2_evag` | 100.00% | 28.22% | 42.37% | 40.78% | 8.64% | 67/140 | 52.33% | 48.00% | 100.00% | 0.1882 | 0.1904 | 1.32% |
| **habit** | `blip2_evag` | 100.00% | 27.32% | 42.27% | 42.57% | 7.21% | 54/167 | 52.83% | 48.33% | 100.00% | 0.1852 | 0.1970 | 1.85% |
| **intent** | `blip2_evag` | 100.00% | 26.52% | 42.37% | 43.27% | 5.81% | 62/173 | 53.33% | 50.17% | 100.00% | 0.2220 | 0.2087 | 1.54% |
| **conesep** | `blip2_evag` | 100.00% | 25.12% | 44.07% | 44.17% | 7.14% | 47/176 | 54.50% | 49.83% | 100.00% | 0.2482 | 0.2275 | 0.15% |
| **airknow** | `blip2_evag` | 100.00% | 27.52% | 42.87% | 42.17% | 7.94% | 62/159 | 50.83% | 48.50% | 100.00% | 0.2211 | 0.2065 | 0.47% |
| **tme** | `blip2_evag` | 99.90% | 34.80% | 42.87% | 43.27% | 9.29% | 98/127 | 53.00% | 50.83% | 100.00% | 0.1948 | 0.2078 | 1.70% |

*Chú thích: `FIQ` báo `ref_excluded` trên `N=600` (`limn`/`clvcnet` gộp 3 category); `PP` báo `ref_excluded` trên `109,598` (`N=1,337`); `dcnet` EDIR `native_txt` có 49 query tie tại best positive (`mm_ties=0`).*

| Model (EDIR) | `(I+,T+)/(I+,T+,F-)` | `I+T+F+` | Synergy `I-T-F+` | EmptyTxt Acc | BlackImg Acc | ShufRef Acc | ShufTxt Acc | K=50 Fus→Fus | K=50 Fus→Add50 | F29 tol=0 | F29 tol=1e-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clip4cir | 299/0 | 299 | 2 | 47.76% | 61.22% | 62.91% | 46.86% | 27.32% | 24.40% | 0.00% | 0.00% |
| encoder | 272/18 | 254 | 10 | 46.36% | 58.52% | 55.63% | 47.26% | 16.23% | 22.04% | 6.62% | 6.62% |
| tgcir | 265/1 | 264 | 1 | 45.46% | 52.14% | 59.22% | 45.76% | 17.95% | 23.02% | 0.38% | 0.38% |
| limn | 291/5 | 286 | 3 | 45.06% | 58.92% | 63.61% | 48.45% | 23.40% | 25.13% | 1.71% | 1.74% |
| clvcnet | 196/13 | 183 | 21 | 46.06% | 53.94% | 49.65% | 45.36% | 16.92% | 11.62% | 6.63% | 6.67% |
| dcnet | 236/28 | 208 | 30 | 46.56% | 49.45% | 50.55% | 47.06% | 17.34% | 15.80% | 11.86% | 11.86% |
| qure | 292/24 | 268 | 19 | 47.56% | 67.20% | 62.61% | 46.56% | 29.23% | 37.34% | 8.16% | 8.28% |
| sprc | 340/34 | 306 | 28 | 48.06% | 74.28% | 69.99% | 48.95% | 36.48% | 41.31% | 10.00% | 9.76% |
| mtst_ptha | 317/25 | 292 | 22 | 45.36% | 69.39% | 68.00% | 47.46% | 38.54% | 39.64% | 7.89% | 7.57% |
| csmcir | 277/30 | 247 | 20 | 45.36% | 68.10% | 61.91% | 47.66% | 26.16% | 28.99% | 10.83% | 10.83% |
| hint | 301/26 | 275 | 14 | 45.66% | 69.29% | 65.60% | 50.85% | 28.30% | 39.10% | 8.64% | 8.67% |
| habit | 305/22 | 283 | 16 | 45.86% | 70.59% | 60.62% | 47.16% | 27.45% | 40.98% | 7.21% | 7.26% |
| intent | 310/18 | 292 | 17 | 46.46% | 70.99% | 65.80% | 47.06% | 26.60% | 41.70% | 5.81% | 5.52% |
| conesep | 308/22 | 286 | 8 | 45.66% | 71.78% | 63.21% | 47.46% | 25.20% | 43.30% | 7.14% | 6.86% |
| airknow | 315/25 | 290 | 12 | 46.26% | 70.89% | 64.41% | 49.35% | 27.57% | 41.06% | 7.94% | 7.99% |
| tme | 312/29 | 283 | 21 | 46.06% | 66.70% | 67.30% | 49.65% | 35.40% | 39.45% | 9.29% | 9.00% |

| Model | FIQ `(I+T+)/(F-)` | FIQ Syn | FIQ CompatAdd R@10 | FIQ Empty/Black | PP `α_dev` | PP `(I+T+)/(F-)` | PP Syn | PP CompatAdd mAP10 | PP Fus Rec K=10/50/100 | PP K=50 e2e Fus vs Add |
|---|---|---|---|---|---|---|---|---|---|---|
| clip4cir | 332/0 (0.00%) | 0 | N/A | 79.11% / 97.33% | 0.30 | 633/1 (0.16%) | 2 | N/A | 54.67% / 76.07% / 83.10% | 0.087 vs 0.075 |
| encoder | 339/0 (0.00%) | 0 | N/A | 77.33% / 96.89% | 0.30 | 611/0 (0.00%) | 2 | N/A | 60.43% / 80.25% / 85.79% | 0.126 vs 0.091 |
| tgcir | 330/0 (0.00%) | 1 | N/A | 73.56% / 96.22% | 0.35 | 641/3 (0.47%) | 1 | N/A | 58.86% / 81.08% / 86.46% | 0.111 vs 0.094 |
| limn | 344/0 (0.00%) | 0 | N/A | 78.22% / 96.00% | 0.25 | 620/2 (0.32%) | 5 | N/A | 65.15% / 83.17% / 88.18% | 0.151 vs 0.115 |
| clvcnet | 295/2 (0.68%) | 4 | N/A | 71.78% / 93.78% | 0.85 | 487/58 (11.91%) | 31 | N/A | 9.50% / 25.88% / 35.83% | 0.006 vs 0.010 |
| dcnet | 227/1 (0.44%) | 40 | N/A | 70.22% / 95.33% | 0.65 | 427/59 (13.82%) | 72 | N/A | 10.55% / 26.33% / 36.72% | 0.009 vs 0.013 |
| qure | 325/0 (0.00%) | 0 | 43.67% | 79.11% / 95.78% | 0.50 | 655/15 (2.29%) | 7 | 0.1883 | 63.13% / 81.60% / 88.11% | 0.142 vs 0.149 |
| sprc | 331/0 (0.00%) | 1 | 44.50% | 80.44% / 98.00% | 0.35 | 660/12 (1.82%) | 17 | 0.1979 | 66.12% / 83.84% / 89.38% | 0.171 vs 0.156 |
| mtst_ptha | 327/0 (0.00%) | 0 | 37.33% | 73.33% / 95.56% | 0.35 | 632/20 (3.16%) | 20 | 0.1813 | 64.55% / 83.55% / 88.48% | 0.164 vs 0.146 |
| csmcir | 362/0 (0.00%) | 0 | 50.33% | 81.56% / 96.67% | 0.45 | 632/4 (0.63%) | 10 | 0.1932 | 70.01% / 88.78% / 91.77% | 0.198 vs 0.159 |
| hint | 335/0 (0.00%) | 0 | 44.33% | 81.33% / 97.11% | 0.55 | 605/8 (1.32%) | 24 | 0.1840 | 65.30% / 84.67% / 89.53% | 0.172 vs 0.159 |
| habit | 343/0 (0.00%) | 0 | 48.83% | 81.11% / 96.89% | 0.40 | 647/12 (1.85%) | 8 | 0.1951 | 65.37% / 84.97% / 89.90% | 0.169 vs 0.166 |
| intent | 344/1 (0.29%) | 1 | 47.50% | 81.33% / 97.33% | 0.45 | 648/10 (1.54%) | 14 | 0.2017 | 71.43% / 87.81% / 91.62% | 0.195 vs 0.173 |
| conesep | 345/0 (0.00%) | 0 | 48.00% | 81.78% / 97.11% | 0.45 | 648/1 (0.15%) | 10 | 0.2166 | 72.70% / 88.18% / 92.52% | 0.215 vs 0.183 |
| airknow | 339/0 (0.00%) | 0 | 45.17% | 80.89% / 97.78% | 0.45 | 634/3 (0.47%) | 10 | 0.1882 | 71.35% / 87.51% / 91.10% | 0.191 vs 0.179 |
| tme | 362/0 (0.00%) | 0 | 51.00% | 83.33% / 96.67% | 0.30 | 648/11 (1.70%) | 12 | 0.2118 | 67.91% / 83.84% / 89.15% | 0.179 vs 0.159 |

| Shortlist K | `fusion_topK` Rec | `union_matched_K` Rec | e2e `Fus -> Fus` | e2e `Fus -> Add50` |
|---|---|---|---|---|
| EDIR `K=10` | 96.71% (67.00%..98.40%) | 82.75% (60.32%..85.24%) | 26.77% (13.36%..38.38%) | 38.09% (10.57%..43.07%) |
| EDIR `K=50` | 99.35% (78.96%..99.80%) | 97.96% (77.77%..98.70%) | 26.77% (13.36%..38.38%) | 37.99% (9.17%..43.17%) |
| EDIR `K=100` | 99.65% (83.45%..100.00%) | 98.75% (81.75%..99.60%) | 26.77% (13.36%..38.38%) | 37.99% (8.47%..43.07%) |
| PinPoint `K=10 / 50 / 100` (Fus Rec & e2e mAP) | K=10 `65.22%` | K=100 `88.82%` | K=10/100 Fus `0.1667` / `0.1667` | K=10/100 Add `0.1638` / `0.1481` |

## 3. V03 — Bảng Đầy Đủ Can Thiệp Toàn Gallery (`test_v03`, `n=120`, EDIR `28,645`)

| Model | Base R@1 | Base FWS_R@1 | noop max_abs(Δ) | ROI / MLP0 ΔR@1 | Sham ΔR@1 | `vis_zero` / `convex0` | `vis_zero` ΔMargin | Q-Former Top4 ΔR@1 |
|---|---|---|---|---|---|---|---|---|
| clip4cir | 27.50% | 27.50% | 0.0000001 | mlp0: +0.00 pp | sham: +0.00 pp | convex0: -27.50 pp | convex0 mg: -0.0050 | N/A |
| encoder | 16.67% | 16.67% | 0.00 | N/A (non-BLIP2) | N/A | vis0_txt: -16.67 pp | txt0_img: -5.83 pp | N/A |
| tgcir | 16.67% | 16.67% | 0.00 | N/A (non-BLIP2) | N/A | vis0_txt: -16.67 pp | txt0_img: +0.00 pp | N/A |
| limn | 15.00% | 15.83% | 0.00 | N/A (non-BLIP2) | N/A | vis0_txt: -8.33 pp | txt0_img: -3.33 pp | N/A |
| clvcnet | 16.67% | 20.00% | 0.00 | N/A (non-BLIP2) | N/A | vis0_txt: -16.67 pp | txt0_img: -5.00 pp | N/A |
| dcnet | 10.00% | 13.33% | 0.00 | N/A (non-BLIP2) | N/A | vis0_txt: -10.00 pp | txt0_img: +1.67 pp | N/A |
| qure | 31.67% | 32.50% | 0.00 | -0.83 pp | -0.83 pp | -29.17 pp / FWS +7.50 pp | +0.0070 | -5.00 pp |
| sprc | 36.67% | 37.50% | 0.00 | +1.67 pp | +1.67 pp | -30.83 pp / FWS +11.67 pp | +0.0238 | +0.83 pp |
| mtst_ptha | 38.33% | 40.00% | 0.00 | +0.83 pp | +1.67 pp | -36.67 pp / FWS +3.33 pp | +0.0133 | -2.50 pp |
| csmcir | 28.33% | 28.33% | 0.00 | -0.83 pp | -5.00 pp | -28.33 pp / FWS -3.33 pp | +0.0018 | -4.17 pp |
| hint | 34.17% | 34.17% | 0.00 | +3.33 pp | -1.67 pp | -34.17 pp / FWS -3.33 pp | +0.0065 | +1.67 pp |
| habit | 35.00% | 35.00% | 0.00 | -2.50 pp | -1.67 pp | -32.50 pp / FWS +4.17 pp | +0.0212 | -1.67 pp |
| intent | 30.83% | 30.83% | 0.00 | +2.50 pp | +0.00 pp | -26.67 pp / FWS +10.00 pp | +0.0214 | +2.50 pp |
| conesep | 33.33% | 33.33% | 0.00 | +0.83 pp | +1.67 pp | -32.50 pp / FWS +0.83 pp | +0.0098 | -1.67 pp |
| airknow | 35.00% | 35.00% | 0.00 | +0.83 pp | -0.83 pp | -31.67 pp / FWS +5.00 pp | +0.0227 | -4.17 pp |
| tme | 35.00% | 35.83% | 0.00 | -0.83 pp | +2.50 pp | -32.50 pp / FWS +5.00 pp | +0.0102 | -1.67 pp |

| BLIP-2 Arm (`10` models) | `clip_hit_blip_miss (n=30)` | `blip_hit_clip_miss (n=30)` | `representative (n=59)` |
|---|---|---|---|
| oracle_roi_drop | +0.00 pp; mg +0.00165 (9/10>0) | +0.00 pp; mg +0.00033 (7/10>0) | +0.85 pp; mg +0.00123 (9/10>0) |
| non_oracle_roi_drop | +0.00 pp; mg +0.00025 (7/10>0) | +0.00 pp; mg -0.00024 (4/10>0) | +0.00 pp; mg +0.00016 (6/10>0) |
| random_sham_drop | +0.00 pp; mg +0.00035 (6/10>0) | -3.33 pp; mg -0.00115 (1/10>0) | +1.69 pp; mg -0.00016 (4/10>0) |
| saliency_sham_drop | +0.00 pp; mg -0.00032 (4/10>0) | -1.67 pp; mg -0.00005 (4/10>0) | +1.69 pp; mg +0.00084 (9/10>0) |
| vis_zero | +0.00 pp; mg +0.00267 (6/10>0) | -70.00 pp; mg +0.01708 (9/10>0) | -28.81 pp; mg +0.01608 (10/10>0) |
| qformer_top4_tok_drop | +3.33 pp; mg +0.00350 (9/10>0) | -10.00 pp; mg -0.00290 (1/10>0) | -1.69 pp; mg -0.00090 (2/10>0) |
| qformer_sham4_tok_drop | +0.00 pp; mg -0.00006 (4/10>0) | +0.00 pp; mg -0.00039 (3/10>0) | +0.00 pp; mg -0.00000 (5/10>0) |

## 4. V07 — Chi Tiết Thực Đo Generalist MLLM `gme-Qwen2-VL-2B-Instruct`

- **Revision:** `9cfa6413f704a7c1cf5064d240748e10c876b286` | **Config:** `"224x224"`, `image_tokens=64`, `eval_mode=frozen_zero_shot_generalist`.
- **EDIR (`N=1,003` / `28,645` ảnh):** Fusion R@1=`38.38%`, R@10=`94.62%`, `Scene@1=93.52%`, `FWS_R@1=41.67%` vs `score_add_dev` R@1=`32.40%` (rescue/harm=`106/46`). E07 verified bidir=`16.49%`; E08 EDIR `ALL_drop=28.57% (2/7)`, V04 `min/mean=33.81%/25.18%`.
- **FashionIQ (`N=600`) & PinPoint (`corpus_test 8,609` ảnh; chưa chạy `corpus_full 109,598`):** FIQ Fusion R@10 ref_excl=`44.17%` vs `add_dev=37.67%`, E08 4-state exact11=`50.98%`, V04 raw `min/mean=34.09%/19.32%` (z-cal `35.23%/19.32%`), E07 ww=`37.50%`, E09 shared=`46.88%`, E06 forced flip=`9.17%`. PinPoint Fusion `noref_mAP@10=0.3497` vs `add_dev=0.2717`, E09 F26 `edit_only_viol_cat=3.41%`.

## 5. V06 — Bảng Caliper Balance, 20 Cặp Audit Thủ Công (`audit_sample_20_pairs`), & Dữ Liệu Từng Seed

| Biến kiểm soát | Trước match Sib vs Oth (`N=3500`) | Trước SMD | Sau match Sib vs Oth (`N=322`) | Sau SMD | Nhóm bị loại (`N=3178`) Sib vs Oth |
|---|---|---|---|---|---|
| `sim_ref` | 0.7666 vs 0.5170 | +2.1457 | 0.5486 vs 0.5416 | +0.0495 | 0.7887 vs 0.5145 |
| `edit_margin` | 0.0234 vs 0.0421 | -0.4302 | 0.0350 vs 0.0350 | +0.0011 | 0.0222 vs 0.0428 |

| QID | Cat | Query Text | Sibling / Other-Hard ID | `sim_ref` Sib/Oth | `edit_margin` Sib/Oth | MahaDist |
|---|---|---|---|---|---|---|
| 4374 | complex | With a pomegranate leaf on a dark wooden surface, sligh... | `524_007660729_1.png` / `524_007674759_6.png` | 0.9200 / 0.9173 | 0.0119 / 0.0107 | 0.0374 |
| 2304 | cardinality | Find pomegranates but with an increased number of loose... | `524_007674759_2.png` / `524_007660729_2.png` | 0.9043 / 0.8877 | -0.0070 / 0.0120 | 0.4708 |
| 3986 | weather | I need a different weather, except for a sunny day with... | `536_007845905_2.png` / `525_007675775_3.png` | 0.8368 / 0.7889 | 0.0122 / 0.0011 | 0.4897 |
| 2635 | spatial | I want to find a similar scence but a picture of a tree... | `528_007721318_4.png` / `523_007653478_2.png` | 0.7435 / 0.7864 | -0.0013 / -0.0124 | 0.4152 |
| 3794 | time | I don't want the scene to be set at sunset. | `543_007945326_3.png` / `537_007850061_2.png` | 0.8037 / 0.7759 | -0.0558 / -0.0046 | 1.2551 |
| 616 | shape | Find a wolf but with a subtly widened face. | `552_008068831_3.png` / `544_007960515_6.png` | 0.7829 / 0.7752 | 0.0101 / -0.0135 | 0.5876 |
| 3133 | viewpoint | Find a picture but with the camera angle moved closer t... | `552_008064361_3.png` / `522_007640290_6.png` | 0.7206 / 0.7733 | 0.0147 / 0.0233 | 0.4866 |
| 1712 | remove | Look for a photo with bungalows and water but without t... | `540_007898767_2.png` / `555_008107108_5.png` | 0.7834 / 0.7630 | -0.0282 / -0.0102 | 0.4541 |
| 2712 | action | Find a performer but with their gaze directed at the ca... | `508_007434658_5.png` / `505_007384504_2.png` | 0.7316 / 0.7630 | 0.0089 / 0.0111 | 0.2608 |
| 4980 | complex | Look for a scene with a building and trees in the backg... | `559_008160912_6.png` / `547_007999013_4.png` | 0.7583 / 0.7613 | 0.0075 / 0.0436 | 0.8875 |
| 817 | shape | Find me a picture that shows a spherical teapot. | `569_008303014_2.png` / `563_008229081_6.png` | 0.7114 / 0.7556 | -0.0089 / 0.0163 | 0.7398 |
| 762 | shape | I need the base with a different shape. | `562_008210582_3.png` / `510_007467065_6.png` | 0.7447 / 0.6905 | 0.0109 / 0.0195 | 0.4606 |
| 1964 | replace | Replace the grass with a desert landscape. | `556_008126768_5.png` / `552_008064057_1.png` | 0.6521 / 0.6418 | -0.0143 / 0.0193 | 0.8213 |
| 1008 | texture | I want to see a picture that shows a dress with linen t... | `525_007684035_3.png` / `553_008076097_5.png` | 0.6748 / 0.6210 | 0.0124 / 0.0559 | 1.1098 |
| 3661 | time | I need a picture of a sunrise. | `543_007948153_6.png` / `559_008165141_1.png` | 0.5725 / 0.5836 | 0.0664 / 0.0268 | 0.9658 |
| 4624 | complex | A similar picture with a clutch that has an oval shape,... | `536_007845463_4.png` / `549_008028014_3.png` | 0.5774 / 0.5516 | 0.0817 / 0.1064 | 0.6192 |
| 1317 | addition | A similar scene with a planter that has a layer of deco... | `529_007746663_1.png` / `552_008062056_4.png` | 0.5680 / 0.5138 | 0.1085 / 0.0492 | 1.5569 |
| 2568 | spatial | Find me a picture that shows shavings near the edge of ... | `538_007876663_6.png` / `540_007904638_1.png` | 0.4383 / 0.4842 | -0.0066 / 0.0018 | 0.4363 |
| 3367 | style | With a vintage distressed image. | `501_007336868_5.png` / `532_007788582_5.png` | 0.4425 / 0.4203 | -0.0611 / -0.0317 | 0.7256 |
| 992 | texture | I need a picture of a concrete bridge surface. | `558_008145537_6.png` / `544_007955953_5.png` | 0.3110 / 0.3373 | 0.0363 / 0.0552 | 0.5257 |

| Model | EDIR Arm | BestEp (42/43/44) | Mean Val R@1 | Test best-dev R@1 (42/43/44) | Scene@1 (42/43/44) | FWS_R@1 (42/43/44) |
|---|---|---|---|---|---|---|
| clip4cir | baseline_0pct | 1/1/1 | 24.41% | 25.3%/26.2%/26.5% | 95.7%/95.3%/95.3% | 26.5%/27.2%/27.7% |
| clip4cir | rand_other_25pct | 1/1/1 | 24.28% | 25.7%/26.3%/26.9% | 95.7%/95.3%/95.5% | 26.7%/27.5%/28.2% |
| clip4cir | hard_other_matched_25pct | 1/1/1 | 24.21% | 25.8%/25.5%/25.3% | 94.8%/95.1%/95.3% | 27.3%/27.1%/26.2% |
| clip4cir | hard_samescene_matched_25pct | 1/1/1 | 24.95% | 26.1%/24.5%/26.4% | 94.9%/94.7%/95.2% | 27.4%/26.0%/28.1% |
| clip4cir | samescene_10pct | 1/1/1 | 24.21% | 24.7%/24.8%/25.6% | 94.7%/94.5%/94.8% | 26.1%/26.3%/27.1% |
| clip4cir | samescene_50pct | 1/1/1 | 26.16% | 26.3%/27.3%/26.5% | 94.5%/95.2%/95.0% | 27.7%/28.7%/27.9% |
| clip4cir | samescene_100pct | 1/8/10 | 27.16% | 27.3%/27.5%/26.5% | 94.6%/96.0%/95.2% | 28.9%/28.6%/28.0% |
| conesep | baseline_0pct | 16/20/20 | 35.61% | 34.6%/34.9%/34.1% | 97.4%/97.9%/97.7% | 35.8%/35.8%/35.3% |
| conesep | rand_other_25pct | 16/20/20 | 36.69% | 34.4%/33.9%/36.2% | 97.0%/97.8%/97.6% | 36.1%/34.7%/37.4% |
| conesep | hard_other_matched_25pct | 12/20/20 | 37.22% | 37.8%/37.1%/38.0% | 96.3%/97.2%/97.5% | 39.6%/38.7%/39.4% |
| conesep | hard_samescene_matched_25pct | 10/10/12 | 39.91% | 39.7%/39.5%/38.2% | 94.6%/94.2%/93.2% | 42.8%/42.2%/41.9% |
| conesep | samescene_10pct | 16/20/10 | 37.63% | 38.4%/38.5%/37.3% | 96.0%/96.2%/96.0% | 40.5%/40.4%/39.5% |
| conesep | samescene_50pct | 12/8/16 | 41.25% | 39.0%/38.9%/39.4% | 92.0%/90.1%/91.6% | 43.6%/44.0%/43.6% |
| conesep | samescene_100pct | 20/16/20 | 39.37% | 40.2%/39.1%/39.9% | 84.0%/83.7%/83.5% | 48.0%/47.9%/48.7% |
| sprc | baseline_0pct | 10/20/20 | 38.10% | 35.4%/36.4%/36.2% | 81.8%/86.8%/88.4% | 44.2%/43.2%/42.0% |
| sprc | rand_other_25pct | 20/12/20 | 37.29% | 37.5%/37.1%/37.0% | 88.3%/87.8%/87.9% | 42.5%/43.6%/43.4% |
| sprc | hard_other_matched_25pct | 12/20/20 | 36.69% | 36.1%/35.6%/37.4% | 85.3%/84.5%/86.0% | 43.2%/43.9%/44.4% |
| sprc | hard_samescene_matched_25pct | 20/20/16 | 36.08% | 34.5%/35.0%/34.4% | 78.3%/77.3%/77.8% | 45.0%/47.7%/45.9% |
| sprc | samescene_10pct | 20/20/20 | 37.09% | 37.6%/35.7%/35.9% | 84.1%/82.1%/85.9% | 45.5%/45.2%/43.1% |
| sprc | samescene_50pct | 12/20/20 | 31.05% | 29.6%/33.1%/32.5% | 64.4%/74.2%/72.0% | 47.3%/47.0%/46.2% |
| sprc | samescene_100pct | 20/20/20 | 24.21% | 24.4%/25.1%/25.2% | 50.3%/52.0%/52.7% | 50.0%/49.3%/49.5% |

### 5.1. PinPoint E02 Per-Seed (`36` runs: `corpus_test 8,609` vs `corpus_full 109,598`)

| Model | PinPoint Arm | `corpus_test` raw mAP (42/43/44) | `corpus_full` raw mAP (42/43/44) | Full noref mAP@10 | Full RefCopy@1 | F26 both_ok | F26 viol_cat |
|---|---|---|---|---|---|---|---|
| clip4cir | pp_baseline | 0.174/0.176/0.172 | 0.088/0.089/0.090 | 0.1245 | 87.16% | 60.61% | 8.71% |
| clip4cir | pp_random_extra_neg | 0.174/0.179/0.176 | 0.093/0.093/0.094 | 0.1285 | 85.99% | 61.74% | 9.85% |
| clip4cir | pp_explicit_neg | 0.188/0.190/0.188 | 0.082/0.085/0.086 | 0.1079 | 63.05% | 64.39% | 11.74% |
| clip4cir | pp_ref_negative | 0.147/0.145/0.148 | 0.048/0.045/0.049 | 0.0480 | 0.80% | 70.83% | 13.64% |
| conesep | pp_baseline | 0.288/0.286/0.290 | 0.168/0.169/0.163 | 0.1981 | 49.74% | 67.80% | 4.55% |
| conesep | pp_random_extra_neg | 0.290/0.283/0.286 | 0.172/0.163/0.161 | 0.1968 | 50.89% | 68.18% | 5.30% |
| conesep | pp_explicit_neg | 0.331/0.312/0.311 | 0.159/0.140/0.139 | 0.1622 | 27.15% | 76.89% | 11.36% |
| conesep | pp_ref_negative | 0.244/0.233/0.233 | 0.091/0.087/0.080 | 0.0867 | 0.42% | 77.65% | 12.88% |
| sprc | pp_baseline | 0.303/0.302/0.299 | 0.164/0.161/0.153 | 0.1705 | 16.70% | 73.86% | 4.55% |
| sprc | pp_random_extra_neg | 0.298/0.302/0.301 | 0.159/0.166/0.161 | 0.1735 | 19.27% | 71.97% | 5.30% |
| sprc | pp_explicit_neg | 0.290/0.304/0.300 | 0.120/0.132/0.129 | 0.1333 | 10.37% | 73.86% | 8.33% |
| sprc | pp_ref_negative | 0.200/0.206/0.202 | 0.075/0.091/0.077 | 0.0814 | 0.60% | 72.35% | 14.39% |

### 5.2. PinPoint E16 12-Batch Gradient Cosine CI & 3-Seed Balanced vs PCGrad (`18` runs trên `corpus_test 8,609`; `corpus_full 109,598` chưa chạy cho E16)

| Model | Checkpoint | Mean Cos | Mean<0 / CI<0 | Lowest Pair Cos (95% CI) | Highest Pair Cos | Grad Norm Range | Wraparound Domains |
|---|---|---|---|---|---|---|---|
| clip4cir | init_pretrained | +0.0060 | 9/21 ; 1/21 | `Art__vs__Entertainment` `-0.1810` [-0.3687, -0.0024] | `Beauty__vs__Animals` `+0.2059` | 295.68..568.96 | Vehicles, Animals |
| clip4cir | trained_pinpoint_best | +0.0090 | 11/21 ; 1/21 | `Women's Fashion__vs__Art` `-0.2453` [-0.4265, -0.0510] | `Women's Fashion__vs__Entertainment` `+0.1757` | 236.84..458.04 | Vehicles, Animals |
| conesep | init_pretrained | +0.1084 | 0/21 ; 0/21 | `Beauty__vs__Vehicles` `+0.0152` [-0.0112, +0.0412] | `Art__vs__Entertainment` `+0.2014` | 18.73..23.07 | Vehicles, Animals |
| conesep | trained_pinpoint_best | -0.0000 | 10/21 ; 2/21 | `Women's Fashion__vs__Art` `-0.0082` [-0.0181, -0.0001] | `Entertainment__vs__Vehicles` `+0.0066` | 6.23..13.28 | Vehicles, Animals |
| sprc | init_pretrained | +0.3789 | 0/21 ; 0/21 | `Women's Fashion__vs__Beauty` `+0.3076` [+0.2105, +0.3924] | `Home Decor__vs__Vehicles` `+0.4797` | 25.67..34.39 | Vehicles, Animals |
| sprc | trained_pinpoint_best | +0.0218 | 0/21 ; 0/21 | `Art__vs__Entertainment` `+0.0056` [-0.0063, +0.0165] | `Home Decor__vs__Animals` `+0.0348` | 4.53..9.14 | Vehicles, Animals |

| Model | E16 Arm | raw mAP@10 (`corpus_test 8,609`, 42/43/44) | raw Mean ± Std | noref mAP@10 (`corpus_test 8,609`, 42/43/44) | RefCopy@1 (`corpus_test`) | Conflict steps / 240 |
|---|---|---|---|---|---|---|
| clip4cir | mixed_balanced_top7 | 0.1691/0.1674/0.1676 | 0.1680 +- 0.0008 | 0.2319/0.2304/0.2317 | 84.97% | 0.0 |
| clip4cir | mixed_pcgrad_top7 | 0.1649/0.1648/0.1647 | 0.1648 +- 0.0001 | 0.2268/0.2283/0.2265 | 86.51% | 122.3 |
| conesep | mixed_balanced_top7 | 0.2937/0.2951/0.2898 | 0.2929 +- 0.0022 | 0.3517/0.3497/0.3491 | 46.90% | 0.0 |
| conesep | mixed_pcgrad_top7 | 0.2958/0.2963/0.2897 | 0.2939 +- 0.0030 | 0.3522/0.3520/0.3499 | 46.75% | 102.0 |
| sprc | mixed_balanced_top7 | 0.2798/0.2791/0.2743 | 0.2777 +- 0.0025 | 0.3115/0.2997/0.2987 | 20.14% | 0.0 |
| sprc | mixed_pcgrad_top7 | 0.2814/0.2720/0.2752 | 0.2762 +- 0.0039 | 0.3128/0.2893/0.2988 | 18.67% | 92.7 |

### 5.3. E17 — Quỹ Đạo Đa Mốc `V06` (`init / ep1 / mid / best_dev / final`) & Tái Phân Tích Lịch Sử 16 Mô Hình

| Model | EDIR Arm (`N=322`, 3-seed mean) | `init` (`R@1 / Sc@1 / FWS`) | `ep1` (`R@1 / Sc@1 / FWS`) | `mid` (`R@1 / Sc@1 / FWS`) | `best_dev` (`R@1 / Sc@1 / FWS`) | `final` (`R@1 / Sc@1 / FWS`) |
|---|---|---|---|---|---|---|
| clip4cir | baseline_0pct | 28.8% / 83.1% / 35.3% | 26.0% / 95.4% / 27.2% | 18.4% / 97.6% / 19.0% | 26.0% / 95.4% / 27.2% | 17.8% / 97.7% / 18.3% |
| clip4cir | hard_other_matched_25pct | 29.0% / 82.2% / 36.1% | 25.6% / 95.1% / 26.9% | 19.0% / 97.5% / 19.5% | 25.6% / 95.1% / 26.9% | 18.2% / 97.5% / 18.9% |
| clip4cir | hard_samescene_matched_25pct | 29.0% / 82.2% / 36.1% | 25.7% / 94.9% / 27.2% | 20.0% / 97.1% / 20.8% | 25.7% / 94.9% / 27.2% | 19.4% / 97.1% / 20.1% |
| clip4cir | samescene_100pct | 29.0% / 82.2% / 36.1% | 27.2% / 94.9% / 28.7% | 26.3% / 95.3% / 27.8% | 27.1% / 95.3% / 28.5% | 25.4% / 95.0% / 26.9% |
| conesep | baseline_0pct | 14.6% / 38.2% / 39.7% | 31.1% / 79.3% / 41.4% | 34.0% / 97.4% / 35.2% | 34.5% / 97.7% / 35.6% | 34.3% / 97.8% / 35.3% |
| conesep | hard_other_matched_25pct | 14.6% / 38.2% / 39.7% | 31.0% / 78.1% / 41.6% | 37.0% / 97.0% / 38.6% | 37.6% / 97.0% / 39.2% | 37.1% / 97.3% / 38.4% |
| conesep | hard_samescene_matched_25pct | 14.6% / 38.2% / 39.7% | 30.6% / 76.9% / 41.8% | 39.2% / 93.7% / 42.6% | 39.1% / 94.0% / 42.3% | 39.2% / 94.7% / 41.9% |
| conesep | samescene_100pct | 14.6% / 38.2% / 39.7% | 28.4% / 70.1% / 42.3% | 38.3% / 82.5% / 47.5% | 39.7% / 83.8% / 48.2% | 39.8% / 83.9% / 48.1% |
| sprc | baseline_0pct | 3.2% / 9.7% / 25.1% | 11.5% / 24.7% / 47.8% | 36.2% / 83.5% / 44.2% | 36.0% / 85.7% / 43.1% | 36.9% / 87.2% / 43.1% |
| sprc | hard_other_matched_25pct | 3.2% / 9.7% / 25.1% | 11.6% / 25.0% / 47.2% | 35.6% / 80.6% / 45.2% | 36.4% / 85.3% / 43.8% | 36.6% / 85.1% / 44.1% |
| sprc | hard_samescene_matched_25pct | 3.2% / 9.7% / 25.1% | 12.0% / 25.2% / 47.3% | 32.8% / 72.7% / 46.3% | 34.6% / 77.8% / 46.2% | 34.6% / 78.5% / 45.7% |
| sprc | samescene_100pct | 3.2% / 9.7% / 25.1% | 11.5% / 24.5% / 48.2% | 21.7% / 45.6% / 49.4% | 24.9% / 51.7% / 49.6% | 24.9% / 51.7% / 49.6% |

| Model (`16/16` histories) | EDIR Ep | EDIR Val R@1 (`ep0→ep1→best→final`) | EDIR Test R@1 | EDIR Ep1 Lock | PP Ep | PP Val mAP@10 (`ep0→ep1→best→final`) | PP Test mAP@10 |
|---|---|---|---|---|---|---|---|
| clip4cir | 23 | 29.6%→34.2%→32.4%→26.8% | 27.02% | `True` | 30 | 0.177→0.243→0.253→0.237 | 0.0860 |
| encoder | 13 | 0.2%→15.3%→16.9%→16.1% | 16.15% | `True` | 9 | 0.001→0.217→0.229→0.226 | 0.1251 |
| tgcir | 19 | 14.7%→15.7%→17.9%→17.7% | 17.65% | `True` | 12 | 0.076→0.207→0.240→0.235 | 0.1106 |
| limn | 6 | 24.3%→20.1%→24.3%→15.9% | 23.03% | `True` | 9 | 0.140→0.264→0.297→0.284 | 0.1494 |
| clvcnet | 22 | 0.0%→11.9%→15.1%→14.9% | 13.36% | `False` | 15 | 0.001→0.013→0.049→0.045 | 0.0055 |
| dcnet | 14 | 10.5%→12.7%→13.9%→12.1% | 14.56% | `False` | 9 | 0.037→0.017→0.048→0.046 | 0.0082 |
| qure | 13 | 8.2%→28.0%→30.2%→29.2% | 29.11% | `True` | 15 | 0.123→0.239→0.303→0.262 | 0.1401 |
| sprc | 23 | 7.2%→29.2%→36.8%→34.0% | 36.19% | `False` | 22 | 0.067→0.246→0.398→0.386 | 0.1690 |
| mtst_ptha | 21 | 7.0%→29.2%→37.4%→33.4% | 38.38% | `False` | 20 | 0.075→0.235→0.364→0.348 | 0.1631 |
| csmcir | 7 | 5.6%→24.3%→24.3%→22.9% | 25.82% | `True` | 14 | 0.084→0.288→0.360→0.353 | 0.1963 |
| hint | 12 | 23.5%→29.2%→28.8%→27.0% | 28.22% | `True` | 12 | 0.184→0.314→0.373→0.364 | 0.1701 |
| habit | 11 | 23.5%→19.9%→24.7%→19.1% | 27.32% | `True` | 16 | 0.184→0.274→0.365→0.334 | 0.1670 |
| intent | 9 | 23.5%→23.5%→27.6%→24.3% | 26.52% | `True` | 11 | 0.184→0.322→0.367→0.342 | 0.1929 |
| conesep | 8 | 23.5%→21.7%→25.2%→22.9% | 25.12% | `True` | 11 | 0.184→0.336→0.384→0.353 | 0.2128 |
| airknow | 7 | 23.5%→26.4%→26.4%→25.8% | 27.52% | `True` | 15 | 0.184→0.368→0.382→0.364 | 0.1891 |
| tme | 12 | 23.3%→35.6%→36.2%→35.4% | 34.90% | `True` | 13 | 0.162→0.316→0.375→0.375 | 0.1781 |

- **Chú thích E17:** `12/16` mô hình EDIR gắn cờ `epoch_1_scene_lock_flag=True` (so với `0/16` trên PinPoint) từ `workbench/artifacts/probe_runs/20261129_rerun_v2/v1_reanalysis/v1_e17_history_reanalysis.json` *(local gitignored artifact, SHA-256 `8a67dfe07bc2...`)*.

## 6. E08 / V04 (16 Models) & V05 Unseen-Combo Per-Seed Audit

| Model | EDIR ANY drop | EDIR ALL drop | EDIR 1viol>all | EDIR V04 raw (mean→min) | EDIR V04 z-cal (mean→min) | FIQ D/N | FIQ exact11 (on D) | FIQ drop_any | FIQ Primacy Δ | FIQ V04 raw (mean→min / ho) | FIQ V04 z-cal (mean→min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clip4cir | 37.74% (20/53) | 0.00% (0/10) | 50.59% | 20.86% -> 25.18% | 20.86% -> 21.58% | 63/88 (71.59%) | 71.43% | 28.57% | +1.14 pp | 38.64% -> 47.73% (ho 38.64%) | 40.91% -> 43.18% |
| encoder | 12.50% (4/32) | 0.00% (0/22) | 58.82% | 17.99% -> 19.42% | 17.99% -> 20.14% | 34/88 (38.64%) | 52.94% | 47.06% | -1.70 pp | 13.64% -> 15.91% (ho 11.36%) | 13.64% -> 17.05% |
| tgcir | 22.50% (9/40) | 0.00% (0/23) | 54.12% | 21.58% -> 21.58% | 21.58% -> 20.86% | 52/88 (59.09%) | 50.00% | 50.00% | -3.98 pp | 28.41% -> 31.82% (ho 29.55%) | 30.68% -> 30.68% |
| limn | 34.69% (17/49) | 0.00% (0/17) | 55.29% | 21.58% -> 20.14% | 20.86% -> 23.02% | 60/88 (68.18%) | 58.33% | 41.67% | -4.55 pp | 30.68% -> 37.50% (ho 31.11%) | 30.68% -> 38.64% |
| clvcnet | 30.00% (9/30) | 10.00% (2/20) | 55.29% | 12.95% -> 13.67% | 12.95% -> 12.23% | 76/88 (86.36%) | 64.47% | 35.53% | +9.66 pp | 50.00% -> 54.55% (ho 44.44%) | 50.00% -> 53.41% |
| dcnet | 18.52% (5/27) | 0.00% (0/21) | 56.47% | 15.11% -> 15.83% | 15.11% -> 15.11% | 78/88 (88.64%) | 55.13% | 44.87% | +1.70 pp | 43.18% -> 47.73% (ho 38.64%) | 43.18% -> 50.00% |
| qure | 46.03% (29/63) | 16.67% (2/12) | 56.47% | 25.90% -> 23.74% | 25.18% -> 23.02% | 59/88 (67.05%) | 64.41% | 35.59% | -1.14 pp | 27.27% -> 40.91% (ho 36.36%) | 28.41% -> 42.05% |
| sprc | 45.45% (30/66) | 0.00% (0/6) | 52.94% | 24.46% -> 28.06% | 23.74% -> 27.34% | 71/88 (80.68%) | 63.38% | 36.62% | +0.57 pp | 34.09% -> 43.18% (ho 34.09%) | 35.23% -> 43.18% |
| mtst_ptha | 33.87% (21/62) | 0.00% (0/4) | 52.94% | 26.62% -> 28.06% | 26.62% -> 28.06% | 58/88 (65.91%) | 50.00% | 50.00% | +3.41 pp | 27.27% -> 38.64% (ho 36.36%) | 27.27% -> 31.82% |
| csmcir | 49.09% (27/55) | 10.00% (1/10) | 60.00% | 22.30% -> 23.74% | 22.30% -> 22.30% | 56/88 (63.64%) | 64.29% | 35.71% | +2.27 pp | 36.36% -> 36.36% (ho 29.55%) | 36.36% -> 36.36% |
| hint | 36.84% (21/57) | 0.00% (0/9) | 52.94% | 25.18% -> 23.74% | 26.62% -> 23.74% | 59/88 (67.05%) | 66.10% | 33.90% | -1.14 pp | 36.36% -> 37.50% (ho 25.00%) | 35.23% -> 37.50% |
| habit | 22.45% (11/49) | 11.76% (2/17) | 54.12% | 20.14% -> 21.58% | 20.14% -> 20.86% | 56/88 (63.64%) | 58.93% | 41.07% | +0.00 pp | 25.00% -> 31.82% (ho 31.82%) | 26.14% -> 32.95% |
| intent | 29.09% (16/55) | 6.25% (1/16) | 60.00% | 22.30% -> 26.62% | 22.30% -> 26.62% | 60/88 (68.18%) | 61.67% | 38.33% | -1.14 pp | 31.82% -> 39.77% (ho 31.82%) | 32.95% -> 39.77% |
| conesep | 35.85% (19/53) | 0.00% (0/14) | 56.47% | 19.42% -> 24.46% | 22.30% -> 18.71% | 51/88 (57.95%) | 56.86% | 43.14% | -0.57 pp | 27.27% -> 27.27% (ho 29.55%) | 27.27% -> 28.41% |
| airknow | 27.08% (13/48) | 0.00% (0/11) | 58.82% | 18.71% -> 20.14% | 19.42% -> 21.58% | 53/88 (60.23%) | 62.26% | 37.74% | +0.57 pp | 29.55% -> 29.55% (ho 29.55%) | 29.55% -> 27.27% |
| tme | 36.21% (21/58) | 0.00% (0/4) | 52.94% | 24.46% -> 22.30% | 23.74% -> 18.71% | 65/88 (73.86%) | 64.62% | 35.38% | +1.14 pp | 35.23% -> 39.77% (ho 31.82%) | 34.09% -> 37.50% |

*Tóm tắt `V04 raw vs z-cal`: EDIR `raw` `min > mean` đạt `11/16` (`1T/4L`), nhưng **`v04_z` z-cal đảo dấu còn `8/16`** (`2T/6L`; `conesep` đảo từ `24.46%>19.42%` raw thành `18.71%<22.30%` z-cal). Trên FIQ 10 BLIP-2: `raw` `min>=mean` ở `10/10` (`7W/3T`), `heldout` `6W/2T/2L`, `v04_z` `8W/1T/1L`.*

### 6.1. V05 Per-Seed (`42/43/44`) Seen vs Unseen & Paired Delta 95% CIs

| Backbone | Seed | `joint` Seen/Unseen | `v04_learned` Seen/Unseen | `atomic_min` Seen/Unseen | `atomic_mean` Seen/Unseen | `min − mean` Unseen (CI) | `min − joint` Unseen (CI) | `v04_learned − joint` Unseen (CI) |
|---|---|---|---|---|---|---|---|---|
| clip4cir | 42 | 65.00% / 58.75% | 51.25% / 45.00% | 48.75% / 43.75% | 51.25% / 46.25% | -2.50 pp [-8.75%, +3.75%] | -15.00 pp [-25.00%, -5.00%] | -13.75 pp [-23.75%, -3.75%] |
| clip4cir | 43 | 71.25% / 71.25% | 71.25% / 63.75% | 72.50% / 58.75% | 65.00% / 60.00% | -1.25 pp [-11.25%, +8.75%] | -12.50 pp [-22.50%, -2.50%] | -7.50 pp [-16.25%, +1.25%] |
| clip4cir | 44 | 70.00% / 66.25% | 60.00% / 56.25% | 62.50% / 52.50% | 60.00% / 47.50% | +5.00 pp [-3.75%, +13.75%] | -13.75 pp [-23.75%, -3.75%] | -10.00 pp [-20.00%, -1.25%] |
| conesep | 42 | 73.75% / 61.25% | 62.50% / 53.75% | 61.25% / 48.75% | 52.50% / 41.25% | +7.50 pp [+1.25%, +15.00%] | -12.50 pp [-21.28%, -3.75%] | -7.50 pp [-18.75%, +2.50%] |
| conesep | 43 | 83.75% / 85.00% | 82.50% / 85.00% | 81.25% / 81.25% | 77.50% / 77.50% | +3.75 pp [-5.00%, +12.50%] | -3.75 pp [-12.50%, +5.00%] | +0.00 pp [-7.50%, +7.50%] |
| conesep | 44 | 76.25% / 67.50% | 67.50% / 63.75% | 68.75% / 67.50% | 70.00% / 55.00% | +12.50 pp [+3.75%, +21.28%] | +0.00 pp [-7.50%, +7.50%] | -3.75 pp [-11.25%, +3.75%] |

## 7. E04 Dev-Locked Probing (`EDIR`, `F09 Pre/Post`, `FIQ V01`)

- **BH-FDR & Giao thức E04:** `201/212` phép thử đạt `q_FDR < 0.05` (`K=25` permutations, chọn `(layer, PCA, C)` 100% trên dev).

### 7.1. Bảng EDIR Đầy Đủ 16 Mô Hình (`F01, F04, F08, F09, F10, F23 n=5, F24` & `F09 Pre -> Post Pooling`)

| Model | F01 Neg | F04 Cplx | F08 Geom | F09 MAE | F09 Gal Pre->Post (Δ) | F10 OCR | F23 Gaze(n=5) | F24 Pose |
|---|---|---|---|---|---|---|---|---|
| clip4cir | 89.6%* | 94.4%* | 95.9%* | 0.472* | 1.000->0.829 (-0.171) | 90.2%* | 69.7%(q=0.09) | 81.2%* |
| encoder | 83.5%* | 95.6%* | 93.4%* | 0.767* | 1.023->0.766 (-0.257) | 93.4%* | 89.1%* | 87.8%* |
| tgcir | 84.5%* | 94.5%* | 93.4%* | 0.671* | 0.956->0.879 (-0.077) | 93.4%* | 59.9%(q=0.10) | 82.8%* |
| limn | 90.9%* | 97.2%* | 94.9%* | 0.633* | 0.886->0.832 (-0.054) | 92.1%* | 59.8%(q=0.32) | 82.8%* |
| clvcnet | 88.4%* | 79.1%* | 80.8%* | 0.761(q=0.09) | 0.868->1.043 (+0.175) | 75.3%* | 79.6%* | 72.7%* |
| dcnet | 94.4%* | 94.1%* | 94.3%* | 0.966(q=0.66) | 0.890->0.944 (+0.054) | 95.7%* | 69.9%(q=0.09) | 86.9%* |
| qure | 91.5%* | 94.9%* | 94.5%* | 0.924(q=0.64) | 0.959->0.997 (+0.038) | 86.3%* | 59.9%* | 84.9%* |
| sprc | 93.1%* | 97.5%* | 89.9%* | 0.639* | 0.891->0.732 (-0.159) | 94.0%* | 79.9%* | 82.4%* |
| mtst_ptha | 91.9%* | 97.5%* | 92.3%* | 0.678* | 0.891->0.711 (-0.180) | 91.3%* | 79.9%* | 84.7%* |
| csmcir | 91.9%* | 96.9%* | 91.0%* | 0.750* | 0.891->0.720 (-0.171) | 94.1%* | 69.9%* | 82.4%* |
| hint | 91.0%* | 97.5%* | 89.1%* | 0.749* | 0.891->0.723 (-0.168) | 94.5%* | 69.7%* | 77.0%* |
| habit | 91.1%* | 91.9%* | 88.5%* | 0.752* | 0.891->0.743 (-0.148) | 90.8%* | 69.9%* | 82.4%* |
| intent | 91.2%* | 96.5%* | 92.0%* | 0.693* | 0.891->0.725 (-0.166) | 94.0%* | 59.9%* | 84.7%* |
| conesep | 92.5%* | 97.4%* | 89.6%* | 0.678* | 0.891->0.724 (-0.166) | 90.8%* | 59.9%(q=0.11) | 83.8%* |
| airknow | 91.1%* | 97.3%* | 89.6%* | 0.701* | 0.891->0.706 (-0.185) | 95.5%* | 69.9%* | 81.5%* |
| tme | 89.2%* | 96.4%* | 93.0%* | 0.824(q=0.13) | 0.888->0.705 (-0.183) | 92.1%* | 59.7%* | 87.1%* |

*Chú thích: dấu `*` biểu thị bác bỏ rỗng tại `q_FDR < 0.05`; các ô không đạt FDR hiển thị trực tiếp `q_bh`. Trên `F23_is_genuine_subject_gaze` (`n=5` positive test), `13/16` mô hình chọn layer thuần văn bản (`qry_text_only_cls` / `qry_txt_final`) trên dev, TF-IDF đạt `89.95%` vs native med `69.85%` và `Vision-Only ViT` `50.00%`.*

### 7.2. Bảng FashionIQ V01 Đầy Đủ 16 Mô Hình × 5 Thuộc Tính Gallery (`sleeves, floral_print, stripes, graphic_logo, collar`)

| Model (`16/16` incl. `3ckpt`) | `sleeves` BalAcc (Δ) | `floral_print` BalAcc (Δ) | `stripes` BalAcc (Δ) | `graphic_logo` BalAcc (Δ) | `collar` BalAcc (Δ) |
|---|---|---|---|---|---|
| clip4cir | 95.9% (+47.3 pp) | 89.9% (+38.0 pp) | 85.4% (+33.7 pp) | 84.4% (+34.7 pp) | 79.0% (+29.2 pp) |
| encoder | 96.7% (+47.8 pp) | 96.3% (+46.7 pp) | 87.7% (+37.3 pp) | 91.4% (+41.3 pp) | 81.5% (+32.6 pp) |
| tgcir | 97.6% (+49.5 pp) | 94.3% (+44.2 pp) | 89.3% (+37.3 pp) | 87.2% (+37.7 pp) | 75.1% (+24.6 pp) |
| limn | 97.2% (+44.4 pp) | 93.7% (+36.1 pp) | 91.4% (+42.2 pp) | 90.1% (+40.8 pp) | 70.4% (+22.0 pp) |
| clvcnet | 88.6% (+36.6 pp) | 89.7% (+33.3 pp) | 87.8% (+38.8 pp) | 80.8% (+31.8 pp) | 74.9% (+16.8 pp) |
| dcnet | 95.8% (+47.8 pp) | 86.7% (+37.5 pp) | 86.1% (+36.3 pp) | 83.0% (+33.5 pp) | 74.2% (+22.7 pp) |
| qure | 97.5% (+49.8 pp) | 93.4% (+42.2 pp) | 90.0% (+39.0 pp) | 87.3% (+36.5 pp) | 81.1% (+31.5 pp) |
| sprc | 96.7% (+50.0 pp) | 92.8% (+40.5 pp) | 89.2% (+37.6 pp) | 87.3% (+36.8 pp) | 81.1% (+31.2 pp) |
| mtst_ptha | 97.5% (+49.5 pp) | 93.3% (+41.8 pp) | 85.4% (+35.3 pp) | 88.6% (+39.1 pp) | 81.5% (+30.5 pp) |
| csmcir | 97.5% (+50.2 pp) | 97.0% (+45.4 pp) | 89.2% (+37.9 pp) | 88.6% (+40.8 pp) | 79.4% (+30.4 pp) |
| hint | 97.5% (+49.4 pp) | 93.3% (+42.2 pp) | 88.5% (+38.6 pp) | 89.3% (+41.1 pp) | 81.5% (+31.1 pp) |
| habit | 97.5% (+48.4 pp) | 93.3% (+42.3 pp) | 87.7% (+37.1 pp) | 90.0% (+41.6 pp) | 81.5% (+32.1 pp) |
| intent | 96.7% (+49.6 pp) | 93.3% (+41.6 pp) | 88.5% (+38.0 pp) | 88.6% (+40.9 pp) | 82.8% (+33.0 pp) |
| conesep | 95.9% (+48.1 pp) | 93.3% (+43.6 pp) | 87.7% (+36.7 pp) | 88.6% (+40.9 pp) | 81.5% (+31.3 pp) |
| airknow | 96.7% (+48.4 pp) | 93.3% (+42.2 pp) | 88.4% (+37.8 pp) | 90.7% (+43.1 pp) | 81.5% (+32.1 pp) |
| tme | 97.5% (+49.8 pp) | 93.3% (+42.0 pp) | 86.2% (+35.3 pp) | 90.0% (+41.8 pp) | 85.0% (+35.3 pp) |

## 8. Bảng Toàn Bộ 16 Mô Hình Cho Các Suite Sửa Lỗi (`E01, E03, E06, E07, E09, E10, E11, E12, E13, E14, E15`)

| Model | E01 EDIR cos | E03 28k ZP@10 | E03 OOS abs(err) | E06 1step flip | E06 F20 gain | E07 EDIR bidir | E07 FIQ ww | E09 FIQ shared | E09 PP viol_cat |
|---|---|---|---|---|---|---|---|---|---|
| clip4cir | 0.1239 | 4.49% | 0.0146 | 8.33% | -14.05 pp | 0.00% | 41.91% | 53.12% | 5.68% |
| encoder | -0.0854 | 3.09% | 0.0164 | 9.17% | -16.90 pp | 0.00% | 48.53% | 46.88% | 6.82% |
| tgcir | 0.1129 | 4.89% | 0.0138 | 8.33% | -15.95 pp | 0.00% | 48.53% | 40.62% | 6.82% |
| limn | 0.1084 | 3.99% | 0.0101 | 10.83% | -25.48 pp | 0.00% | 52.57% | 65.62% | 6.82% |
| clvcnet | 0.1329 | 33.00% | 0.0351 | 7.50% | -15.95 pp | 0.00% | 25.37% | 78.12% | 15.91% |
| dcnet | N/A | 25.12% | 0.0486 | 8.33% | -7.38 pp | 0.00% | 48.53% | 65.62% | 27.27% |
| qure | 0.3019 | 2.09% | 0.0114 | 10.83% | -14.05 pp | 4.12% | 49.63% | 56.25% | 7.95% |
| sprc | 0.2629 | 3.49% | 0.0174 | 6.67% | -11.19 pp | 8.25% | 47.43% | 56.25% | 6.82% |
| mtst_ptha | 0.2372 | 2.69% | 0.0129 | 4.17% | -31.19 pp | 2.06% | 40.44% | 31.25% | 7.95% |
| csmcir | 0.1617 | 5.38% | 0.0184 | 7.50% | -8.33 pp | 2.06% | 43.01% | 37.50% | 7.95% |
| hint | 0.2883 | 1.60% | 0.0095 | 5.83% | -6.43 pp | 1.03% | 52.57% | 59.38% | 7.95% |
| habit | 0.3409 | 1.89% | 0.0159 | 6.67% | -9.29 pp | 1.03% | 44.85% | 34.38% | 9.09% |
| intent | 0.3685 | 1.89% | 0.0134 | 6.67% | -5.48 pp | 3.09% | 43.75% | 46.88% | 2.27% |
| conesep | 0.3506 | 1.79% | 0.0144 | 7.50% | -7.38 pp | 1.03% | 49.26% | 31.25% | 3.41% |
| airknow | 0.3209 | 1.99% | 0.0149 | 4.17% | -10.24 pp | 1.03% | 47.06% | 34.38% | 5.68% |
| tme | 0.1849 | 5.28% | 0.0126 | 5.83% | -10.24 pp | 5.15% | 56.99% | 43.75% | 3.41% |

| Model | E10 F24 ROI-3shm | E11 F10 336ΔR1 | E12 PP para flip | E12 FIQ true_hom | E13 FIQ sem_gain | E13 PP sem_gain | E14 FIQ CSLS ΔR10 | E15 EDIR PartB AU/FAR | E15 FIQ PartB AU/FAR |
|---|---|---|---|---|---|---|---|---|---|
| clip4cir | -0.00030 | fixed-grid | 53.76% | -0.0127 | -13.53 pp | -0.3381 | -0.58 pp | 0.520 / 91.75% | 0.798 / 66.25% |
| encoder | +0.00912 | fixed-grid | 34.96% | -0.0255 | -12.62 pp | -0.3624 | +1.18 pp | 0.502 / 94.00% | 0.930 / 27.92% |
| tgcir | +0.00338 | -1.82 pp | 33.08% | -0.0125 | -12.72 pp | -0.3674 | +0.70 pp | 0.509 / 92.25% | 0.884 / 48.75% |
| limn | +0.00054 | +1.82 pp | 32.33% | -0.0321 | 3ckpt-N/A | -0.3698 | +1.44 pp | 0.507 / 89.00% | 0.936 / 16.67% |
| clvcnet | +0.00480 | -3.64 pp | 92.11% | -0.0028 | 3ckpt-N/A | -0.1697 | +0.77 pp | 0.499 / 87.50% | 0.886 / 31.67% |
| dcnet | -0.28393 | fixed-grid | 73.68% | -0.3342 | -12.82 pp | -0.1626 | +0.41 pp | 0.507 / 92.50% | 0.812 / 64.58% |
| qure | +0.00013 | -3.64 pp | 59.40% | -0.0494 | -9.67 pp | -0.2997 | +0.24 pp | 0.519 / 89.25% | 0.927 / 25.42% |
| sprc | -0.00133 | +0.00 pp | 79.70% | -0.0274 | -12.97 pp | -0.2910 | +0.31 pp | 0.552 / 82.00% | 0.922 / 27.08% |
| mtst_ptha | -0.00098 | +5.45 pp | 80.45% | -0.0225 | -10.89 pp | -0.3059 | +2.69 pp | 0.554 / 88.50% | 0.870 / 35.42% |
| csmcir | -0.00328 | -1.82 pp | 56.77% | -0.0178 | -12.23 pp | -0.3256 | +0.26 pp | 0.506 / 90.00% | 0.919 / 22.92% |
| hint | -0.00168 | +3.64 pp | 75.94% | -0.0228 | -10.90 pp | -0.2903 | +0.29 pp | 0.523 / 87.50% | 0.923 / 25.83% |
| habit | -0.00554 | -5.45 pp | 75.19% | -0.0333 | -11.95 pp | -0.2932 | +0.10 pp | 0.515 / 93.00% | 0.946 / 18.75% |
| intent | -0.00462 | +1.82 pp | 66.92% | -0.0389 | -12.57 pp | -0.3202 | +0.43 pp | 0.517 / 90.75% | 0.949 / 18.33% |
| conesep | -0.00469 | +1.82 pp | 60.15% | -0.0298 | -12.13 pp | -0.3214 | -0.17 pp | 0.509 / 90.75% | 0.946 / 24.17% |
| airknow | -0.00382 | +1.82 pp | 53.38% | -0.0229 | -12.83 pp | -0.3329 | +0.36 pp | 0.514 / 90.50% | 0.946 / 18.75% |
| tme | -0.00136 | -3.64 pp | 78.95% | -0.0334 | -11.74 pp | -0.3003 | +0.05 pp | 0.538 / 85.50% | 0.940 / 22.92% |

### 8.1. `E11` Verified `[3,336,336]` Tensor & 5 Tag Chẩn Đoán (`F08, F09, F10, F23 n=5, F28`)

| Model | Native Shape | 336 Check | `F08_geom (n=40)` | `F09_card (n=35)` | `F10_ocr (n=55)` | `F23_gaze (n=5)` | `F28_blind (n=35)` |
|---|---|---|---|---|---|---|---|
| clip4cir | [3, 288, 288] | fixed-grid | R1 30.0%; Δ336 fix; ROI-shm -0.0109 | R1 28.6%; Δ336 fix; ROI-shm -0.0091 | R1 32.7%; Δ336 fix; ROI-shm -0.0213 | R1 0.0%; Δ336 fix; ROI-shm -0.0084 | R1 51.4%; Δ336 fix; ROI-shm -0.0183 |
| encoder | [3, 224, 224] | fixed-grid | R1 25.0%; Δ336 fix; ROI-shm +0.0018 | R1 14.3%; Δ336 fix; ROI-shm -0.0389 | R1 18.2%; Δ336 fix; ROI-shm -0.0970 | R1 20.0%; Δ336 fix; ROI-shm +0.0988 | R1 17.1%; Δ336 fix; ROI-shm -0.0401 |
| tgcir | [3, 224, 224] | verified 336 | R1 12.5%; Δ336 +5.00 pp; ROI-shm +0.0147 | R1 20.0%; Δ336 +0.00 pp; ROI-shm -0.0631 | R1 21.8%; Δ336 -1.82 pp; ROI-shm -0.0983 | R1 20.0%; Δ336 +0.00 pp; ROI-shm +0.0830 | R1 34.3%; Δ336 -17.14 pp; ROI-shm -0.0426 |
| limn | [3, 224, 224] | verified 336 | R1 20.0%; Δ336 -2.50 pp; ROI-shm +0.0213 | R1 17.1%; Δ336 +8.57 pp; ROI-shm -0.0022 | R1 16.4%; Δ336 +1.82 pp; ROI-shm -0.0696 | R1 20.0%; Δ336 -20.00 pp; ROI-shm +0.0467 | R1 25.7%; Δ336 -8.57 pp; ROI-shm -0.0062 |
| clvcnet | [3, 224, 224] | verified 336 | R1 20.0%; Δ336 +2.50 pp; ROI-shm -0.0204 | R1 20.0%; Δ336 -5.71 pp; ROI-shm -0.0443 | R1 25.5%; Δ336 -3.64 pp; ROI-shm -0.0976 | R1 40.0%; Δ336 -20.00 pp; ROI-shm -0.0251 | R1 22.9%; Δ336 -2.86 pp; ROI-shm -0.0473 |
| dcnet | [3, 224, 224] | fixed-grid | R1 22.5%; Δ336 fix; ROI-shm -2.3346 | R1 14.3%; Δ336 fix; ROI-shm -6.2464 | R1 16.4%; Δ336 fix; ROI-shm -7.8723 | R1 20.0%; Δ336 fix; ROI-shm +3.3536 | R1 17.1%; Δ336 fix; ROI-shm -5.2994 |
| qure | [3, 224, 224] | verified 336 | R1 20.0%; Δ336 +5.00 pp; ROI-shm -0.0317 | R1 28.6%; Δ336 -8.57 pp; ROI-shm +0.0004 | R1 32.7%; Δ336 -3.64 pp; ROI-shm -0.0565 | R1 20.0%; Δ336 -20.00 pp; ROI-shm -0.0621 | R1 0.0%; Δ336 +20.00 pp; ROI-shm -0.0223 |
| sprc | [3, 224, 224] | verified 336 | R1 22.5%; Δ336 +12.50 pp; ROI-shm -0.0097 | R1 42.9%; Δ336 -5.71 pp; ROI-shm +0.0071 | R1 29.1%; Δ336 +0.00 pp; ROI-shm -0.0323 | R1 20.0%; Δ336 +0.00 pp; ROI-shm -0.0531 | R1 2.9%; Δ336 +11.43 pp; ROI-shm +0.0012 |
| mtst_ptha | [3, 224, 224] | verified 336 | R1 35.0%; Δ336 +0.00 pp; ROI-shm +0.0030 | R1 31.4%; Δ336 +2.86 pp; ROI-shm +0.0012 | R1 25.5%; Δ336 +5.45 pp; ROI-shm -0.0373 | R1 20.0%; Δ336 +0.00 pp; ROI-shm -0.0086 | R1 2.9%; Δ336 +14.29 pp; ROI-shm -0.0154 |
| csmcir | [3, 224, 224] | verified 336 | R1 30.0%; Δ336 -12.50 pp; ROI-shm +0.0129 | R1 28.6%; Δ336 +2.86 pp; ROI-shm -0.0095 | R1 21.8%; Δ336 -1.82 pp; ROI-shm -0.0448 | R1 20.0%; Δ336 +0.00 pp; ROI-shm -0.0212 | R1 0.0%; Δ336 +11.43 pp; ROI-shm -0.0096 |
| hint | [3, 224, 224] | verified 336 | R1 22.5%; Δ336 -7.50 pp; ROI-shm -0.0051 | R1 22.9%; Δ336 +8.57 pp; ROI-shm -0.0116 | R1 29.1%; Δ336 +3.64 pp; ROI-shm -0.0434 | R1 20.0%; Δ336 +0.00 pp; ROI-shm +0.0093 | R1 0.0%; Δ336 +14.29 pp; ROI-shm -0.0186 |
| habit | [3, 224, 224] | verified 336 | R1 30.0%; Δ336 -5.00 pp; ROI-shm -0.0018 | R1 25.7%; Δ336 +5.71 pp; ROI-shm -0.0095 | R1 29.1%; Δ336 -5.45 pp; ROI-shm -0.0707 | R1 20.0%; Δ336 +0.00 pp; ROI-shm +0.0180 | R1 0.0%; Δ336 +2.86 pp; ROI-shm -0.0238 |
| intent | [3, 224, 224] | verified 336 | R1 20.0%; Δ336 +2.50 pp; ROI-shm +0.0008 | R1 20.0%; Δ336 +5.71 pp; ROI-shm -0.0041 | R1 30.9%; Δ336 +1.82 pp; ROI-shm -0.0570 | R1 20.0%; Δ336 +0.00 pp; ROI-shm +0.0020 | R1 0.0%; Δ336 +5.71 pp; ROI-shm -0.0210 |
| conesep | [3, 224, 224] | verified 336 | R1 22.5%; Δ336 -2.50 pp; ROI-shm -0.0004 | R1 20.0%; Δ336 -2.86 pp; ROI-shm -0.0048 | R1 32.7%; Δ336 +1.82 pp; ROI-shm -0.0619 | R1 20.0%; Δ336 +0.00 pp; ROI-shm +0.0058 | R1 0.0%; Δ336 +8.57 pp; ROI-shm -0.0207 |
| airknow | [3, 224, 224] | verified 336 | R1 15.0%; Δ336 +12.50 pp; ROI-shm +0.0001 | R1 25.7%; Δ336 -5.71 pp; ROI-shm -0.0036 | R1 27.3%; Δ336 +1.82 pp; ROI-shm -0.0507 | R1 20.0%; Δ336 +0.00 pp; ROI-shm -0.0141 | R1 0.0%; Δ336 +5.71 pp; ROI-shm -0.0136 |
| tme | [3, 224, 224] | verified 336 | R1 37.5%; Δ336 -5.00 pp; ROI-shm +0.0045 | R1 31.4%; Δ336 -2.86 pp; ROI-shm +0.0053 | R1 30.9%; Δ336 -3.64 pp; ROI-shm -0.0424 | R1 40.0%; Δ336 -20.00 pp; ROI-shm -0.0261 | R1 2.9%; Δ336 +11.43 pp; ROI-shm -0.0067 |

*Chú thích E11: `ROI-shm = Δmargin` được đo theo raw logit trên `dcnet` và theo cosine score trên các họ còn lại (không so trực tiếp độ lớn tuyệt đối giữa hai thang).*

### 8.2. `E14` Hubness Non-Transductive (`EDIR`, `FashionIQ*`, `PinPoint`) — Raw vs CSLS

| Model | EDIR R@1 Raw→CSLS | EDIR DevHub Raw→CSLS | FIQ* R@10 Raw→CSLS | PP mAP10 Raw→CSLS | PP DevHub Raw→CSLS | PP CSLS Top10 (Pos/ExpNeg/Unj) | PP Center ΔmAP |
|---|---|---|---|---|---|---|---|
| clip4cir | 27.02% -> 26.92% | 1.83% -> 0.70% | 41.16% -> 40.59% | 0.0866 -> 0.0893 | 2.57% -> 0.82% | 13.5% / 14.1% / 72.4% | -0.0246 |
| encoder | 16.15% -> 16.45% | 0.85% -> 0.48% | 44.93% -> 46.10% | 0.1259 -> 0.1283 | 3.79% -> 1.43% | 17.2% / 16.1% / 66.6% | -0.0009 |
| tgcir | 17.65% -> 17.45% | 0.85% -> 0.54% | 36.58% -> 37.28% | 0.1112 -> 0.1185 | 3.92% -> 1.42% | 16.5% / 15.2% / 68.2% | +0.0004 |
| limn | 23.03% -> 23.93% | 1.76% -> 0.70% | 47.16% -> 48.60% | 0.1507 -> 0.1556 | 2.89% -> 0.99% | 20.3% / 17.2% / 62.5% | +0.0007 |
| clvcnet | 13.36% -> 13.86% | 1.30% -> 0.53% | 19.53% -> 20.29% | 0.0056 -> 0.0065 | 6.57% -> 2.05% | 1.4% / 5.1% / 93.5% | -0.0002 |
| dcnet | 14.56% -> 13.96% | 2.64% -> 0.87% | 24.51% -> 24.92% | 0.0089 -> 0.0093 | 14.74% -> 3.90% | 1.5% / 6.8% / 91.7% | N/A |
| qure | 29.11% -> 29.11% | 0.94% -> 0.42% | 47.40% -> 47.64% | 0.1421 -> 0.1674 | 3.25% -> 1.02% | 19.4% / 14.8% / 65.8% | N/A |
| sprc | 36.19% -> 36.39% | 0.78% -> 0.35% | 48.48% -> 48.79% | 0.1706 -> 0.1740 | 2.04% -> 0.80% | 19.5% / 11.8% / 68.6% | N/A |
| mtst_ptha | 38.38% -> 36.99% | 0.97% -> 0.54% | 34.66% -> 37.35% | 0.1645 -> 0.1703 | 2.44% -> 0.92% | 19.2% / 12.5% / 68.3% | N/A |
| csmcir | 25.82% -> 26.42% | 0.92% -> 0.58% | 53.63% -> 53.90% | 0.1977 -> 0.2064 | 2.60% -> 1.21% | 23.2% / 15.9% / 60.9% | N/A |
| hint | 28.22% -> 28.32% | 1.25% -> 0.53% | 49.89% -> 50.18% | 0.1718 -> 0.1899 | 2.47% -> 0.71% | 21.7% / 12.4% / 65.9% | N/A |
| habit | 27.32% -> 26.82% | 0.67% -> 0.44% | 53.06% -> 53.15% | 0.1690 -> 0.1694 | 2.49% -> 0.58% | 19.8% / 12.3% / 68.0% | N/A |
| intent | 26.52% -> 27.02% | 0.55% -> 0.30% | 52.53% -> 52.96% | 0.1948 -> 0.1911 | 2.26% -> 0.81% | 22.1% / 14.4% / 63.6% | N/A |
| conesep | 25.12% -> 24.43% | 0.55% -> 0.32% | 53.37% -> 53.20% | 0.2148 -> 0.2048 | 1.82% -> 0.62% | 23.1% / 14.9% / 62.0% | N/A |
| airknow | 27.52% -> 26.02% | 0.72% -> 0.39% | 51.36% -> 51.72% | 0.1909 -> 0.1906 | 1.43% -> 0.59% | 21.9% / 15.9% / 62.1% | N/A |
| tme | 34.80% -> 34.90% | 1.18% -> 0.50% | 52.63% -> 52.67% | 0.1794 -> 0.1808 | 2.58% -> 0.68% | 19.9% / 13.2% / 66.9% | N/A |

*Lưu ý E14: `EDIR` & `PinPoint` fit strictly non-transductive trên corpus train rời (`strict_nontransductive=True`); `FashionIQ*` gắn nhãn `transductive_val_gallery`; chỉ 5 model single-vector CLIP chạy thêm `centering/zca`.*

### 8.3. `E15` Hai Câu Hỏi (`Part A Hit/Miss` & `Part B Finite Pool @ Dev-90%TPR` & `orig_rank=1 vs >1`)

| Model | EDIR Part A (AU/AURC/ECE) | EDIR Part B (AU 95%CI; TPR/FAR) | EDIR OrigRk=1 / >1 (Unchg) | FIQ Part A & Part B | PP Part B (AU; TPR/FAR) | PP OrigRk=1 / >1 (Unchg) |
|---|---|---|---|---|---|---|
| clip4cir | 0.573 / 0.675 / ECE 0.022 | AU 0.520 [+0.512, +0.529]; TPR/FAR 93.2%/91.8% | 0.578 / 0.490 (85.2% unch) | PA 0.559; PB AU 0.798; TPR/FAR 92.1%/66.2% | AU 0.614; TPR/FAR 89.8%/78.0% | 0.671 / 0.486 (83.6%) |
| encoder | 0.512 / 0.833 / ECE 0.029 | AU 0.502 [+0.494, +0.510]; TPR/FAR 94.0%/94.0% | 0.572 / 0.485 (83.3% unch) | PA 0.501; PB AU 0.930; TPR/FAR 92.9%/27.9% | AU 0.669; TPR/FAR 88.0%/72.2% | 0.729 / 0.491 (93.3%) |
| tgcir | 0.529 / 0.814 / ECE 0.176 | AU 0.509 [+0.501, +0.517]; TPR/FAR 92.2%/92.2% | 0.586 / 0.487 (83.9% unch) | PA 0.475; PB AU 0.884; TPR/FAR 92.9%/48.8% | AU 0.660; TPR/FAR 88.2%/80.0% | 0.726 / 0.488 (93.8%) |
| limn | 0.571 / 0.742 / ECE 0.230 | AU 0.507 [+0.501, +0.513]; TPR/FAR 89.5%/89.0% | 0.551 / 0.491 (86.5% unch) | PA 0.539; PB AU 0.936; TPR/FAR 85.8%/16.7% | AU 0.683; TPR/FAR 89.5%/75.8% | 0.746 / 0.498 (95.1%) |
| clvcnet | 0.496 / 0.871 / ECE 0.008 | AU 0.499 [+0.492, +0.505]; TPR/FAR 87.2%/87.5% | 0.555 / 0.485 (83.1% unch) | PA 0.517; PB AU 0.886; TPR/FAR 87.5%/31.7% | AU 0.541; TPR/FAR 95.8%/93.8% | 0.635 / 0.479 (81.6%) |
| dcnet | 0.505 / 0.851 / ECE 0.172 | AU 0.507 [+0.484, +0.532]; TPR/FAR 92.0%/92.5% | 0.560 / 0.492 (0.0% unch) | PA 0.536; PB AU 0.812; TPR/FAR 94.6%/64.6% | AU 0.478; TPR/FAR 95.5%/96.2% | 0.559 / 0.417 (0.0%) |
| qure | 0.617 / 0.635 / ECE 0.026 | AU 0.519 [+0.510, +0.528]; TPR/FAR 91.5%/89.2% | 0.588 / 0.484 (82.7% unch) | PA 0.554; PB AU 0.927; TPR/FAR 89.6%/25.4% | AU 0.679; TPR/FAR 93.5%/84.0% | 0.717 / 0.475 (74.6%) |
| sprc | 0.700 / 0.455 / ECE 0.027 | AU 0.552 [+0.538, +0.566]; TPR/FAR 88.0%/82.0% | 0.639 / 0.485 (81.0% unch) | PA 0.597; PB AU 0.922; TPR/FAR 91.7%/27.1% | AU 0.762; TPR/FAR 89.2%/61.8% | 0.815 / 0.491 (89.0%) |
| mtst_ptha | 0.700 / 0.438 / ECE 0.045 | AU 0.554 [+0.540, +0.568]; TPR/FAR 91.8%/88.5% | 0.650 / 0.484 (79.8% unch) | PA 0.582; PB AU 0.870; TPR/FAR 89.6%/35.4% | AU 0.708; TPR/FAR 85.0%/65.5% | 0.770 / 0.474 (80.6%) |
| csmcir | 0.564 / 0.691 / ECE 0.030 | AU 0.506 [+0.501, +0.511]; TPR/FAR 90.8%/90.0% | 0.547 / 0.491 (85.1% unch) | PA 0.567; PB AU 0.919; TPR/FAR 89.6%/22.9% | AU 0.726; TPR/FAR 81.5%/57.0% | 0.775 / 0.484 (84.1%) |
| hint | 0.626 / 0.631 / ECE 0.041 | AU 0.523 [+0.513, +0.533]; TPR/FAR 89.8%/87.5% | 0.595 / 0.491 (88.4% unch) | PA 0.584; PB AU 0.923; TPR/FAR 88.8%/25.8% | AU 0.751; TPR/FAR 83.0%/57.2% | 0.802 / 0.478 (79.1%) |
| habit | 0.580 / 0.682 / ECE 0.034 | AU 0.515 [+0.506, +0.525]; TPR/FAR 94.2%/93.0% | 0.588 / 0.486 (85.7% unch) | PA 0.561; PB AU 0.946; TPR/FAR 91.2%/18.8% | AU 0.768; TPR/FAR 88.5%/58.0% | 0.828 / 0.494 (93.4%) |
| intent | 0.597 / 0.688 / ECE 0.050 | AU 0.517 [+0.509, +0.526]; TPR/FAR 92.5%/90.8% | 0.586 / 0.488 (85.7% unch) | PA 0.590; PB AU 0.949; TPR/FAR 91.2%/18.3% | AU 0.731; TPR/FAR 84.0%/63.5% | 0.793 / 0.490 (84.8%) |
| conesep | 0.581 / 0.706 / ECE 0.003 | AU 0.509 [+0.501, +0.518]; TPR/FAR 91.2%/90.8% | 0.573 / 0.486 (85.0% unch) | PA 0.570; PB AU 0.946; TPR/FAR 94.2%/24.2% | AU 0.746; TPR/FAR 85.0%/61.8% | 0.800 / 0.488 (87.0%) |
| airknow | 0.583 / 0.672 / ECE 0.027 | AU 0.514 [+0.504, +0.524]; TPR/FAR 91.0%/90.5% | 0.591 / 0.485 (84.3% unch) | PA 0.553; PB AU 0.946; TPR/FAR 92.1%/18.8% | AU 0.774; TPR/FAR 85.8%/63.0% | 0.854 / 0.457 (76.2%) |
| tme | 0.648 / 0.521 / ECE 0.026 | AU 0.538 [+0.526, +0.551]; TPR/FAR 88.0%/85.5% | 0.618 / 0.484 (79.5% unch) | PA 0.592; PB AU 0.940; TPR/FAR 90.8%/22.9% | AU 0.735; TPR/FAR 84.5%/58.5% | 0.796 / 0.486 (90.0%) |

## 9. Bằng Chứng Từng Query (`q1665`, `e08_4s_black_long_sleeves_dress_0`, Top Rescue/Harm/F29) & Toàn Vẹn E18

- **Kiểm tra chéo `ConeSep/EDIR q1665` (`group=567_008274942`, `pos=567_008274942_1.png`, `neg=567_008274942_2.png`):** `m_img=+0.00935`, `m_txt=+0.01364`, `m_add50=+0.01149` (rank `1`), `m_img_compat=+0.00574`, `m_add50_compat=+0.00969` → **`m_fus=-0.01605` (rớt hạng `5`)**! Hiện tượng lặp lại trên `sprc` (`m_fus=-0.02703`), trong khi V07 GME trên `q1665` có cả hai nhánh đơn âm (`m_img=-0.01462`, `m_txt=-0.02883`, rank `6`).

| Model/DS | Loại ca | Query ID | Neg Type | `m_img` | `m_txt` | `m_add50` | `m_fus` | Full-Gallery Rank (add50→fus) |
|---|---|---|---|---|---|---|---|---|
| edir_conesep | F29 `(I+,T+,F-)` | 927 | neg_same_scene | +0.0117 | +0.0336 | +0.0226 | -0.0307 | 2 -> 6 |
| edir_conesep | F29 `(I+,T+,F-)` | 1601 | neg_same_scene | +0.0147 | +0.0002 | +0.0074 | -0.0257 | 2 -> 4 |
| edir_conesep | Harm vs add50 | 1340 | neg_same_scene | -0.2989 | +0.4064 | +0.0537 | -0.2224 | 1 -> 7 |
| edir_conesep | Harm vs add50 | 2634 | neg_same_scene | -0.1588 | +0.4279 | +0.1346 | -0.0681 | 21 -> 4 |
| edir_conesep | Rescue vs add50 | 3672 | neg_same_scene | +0.0609 | -0.2051 | -0.0721 | +0.0347 | 2 -> 1 |
| edir_conesep | Rescue vs add50 | 1988 | neg_same_scene | +0.0084 | -0.1672 | -0.0794 | +0.0200 | 6 -> 1 |
| edir_sprc | F29 `(I+,T+,F-)` | 935 | neg_same_scene | +0.0071 | +0.0322 | +0.0196 | -0.0410 | 1 -> 5 |
| edir_sprc | F29 `(I+,T+,F-)` | 617 | neg_same_scene | +0.0366 | +0.0071 | +0.0219 | -0.0330 | 3 -> 8 |
| edir_sprc | Harm vs add50 | 313 | neg_same_scene | -0.0271 | +0.3063 | +0.1396 | -0.0065 | 1 -> 2 |
| edir_sprc | Harm vs add50 | 4528 | neg_same_scene | +0.1185 | +0.1160 | +0.1172 | -0.0107 | 1 -> 2 |
| edir_sprc | Rescue vs add50 | 4636 | neg_same_scene | -0.4773 | +0.1131 | -0.1821 | +0.0883 | 7 -> 1 |
| edir_sprc | Rescue vs add50 | 1662 | neg_same_scene | -0.0566 | -0.3404 | -0.1985 | +0.0220 | 22 -> 5 |
| edir_clip4cir | Harm vs add50 | 1079 | neg_same_scene | +0.1465 | -0.0696 | +0.0384 | -0.0030 | 2 -> 4 |
| edir_clip4cir | Harm vs add50 | 1040 | neg_same_scene | +0.1069 | -0.0937 | +0.0066 | -0.0165 | 6 -> 12 |
| edir_clip4cir | Rescue vs add50 | 1450 | neg_same_scene | -0.2120 | +0.1741 | -0.0189 | +0.0282 | 3 -> 1 |
| edir_clip4cir | Rescue vs add50 | 3198 | neg_same_scene | -0.1204 | +0.1143 | -0.0030 | +0.0328 | 2 -> 1 |
| fashioniq_conesep | Rescue vs add50 | dress:853 | neg_verified | -0.0509 | +0.0074 | -0.0218 | +0.2447 | 554 -> 49 |
| fashioniq_conesep | Rescue vs add50 | dress:1650 | neg_verified | -0.2052 | +0.1570 | -0.0241 | +0.0157 | 443 -> 771 |
| pinpoint_conesep | F29 `(I+,T+,F-)` | query_01302 | neg_id | +0.1404 | +0.0892 | +0.1148 | -0.0077 | 42 -> 80 |
| pinpoint_conesep | Harm vs add50 | query_01646 | neg_id | +0.3972 | -0.2564 | +0.0704 | -0.3124 | 3 -> 1 |
| pinpoint_conesep | Harm vs add50 | query_00963 | neg_id | -0.1888 | +0.2525 | +0.0318 | -0.1687 | 1 -> 3 |
| pinpoint_conesep | Rescue vs add50 | query_00199 | neg_id | -0.3419 | +0.0998 | -0.1210 | +0.1989 | 160 -> 3 |
| pinpoint_conesep | Rescue vs add50 | query_02403 | neg_id | -0.4389 | -0.0960 | -0.2675 | +0.0349 | 303 -> 3 |

*Chú thích bảng từng query: các cột `m_*` là **pairwise margin** `score(pos) − score(1 verified neg)`, còn `Full-Gallery Rank (add50→fus)` là **hạng trên toàn bộ gallery** — do đó margin cặp âm vẫn có thể đi kèm hạng toàn gallery tốt hơn `add50` (hoặc ngược lại).*

- **Ghim `e08_4s_black_long_sleeves_dress_0` (opaque E18 ID = `AUD-0074`) & E18/V08:** V07 GME chọn `pick_A=10`, `pick_B=11`, `pick_AB=10`, `pick_BA=10`. Toàn bộ `181` phiếu mù đã vượt qua kiểm toán zero-leak (`0/184` leak), dry-run Kappa=`0.8184`, và giữ nguyên `status=awaiting_human` (`human_ratings_received=0`).

Tất cả tệp JSON kiểm chứng máy đọc được nằm cùng thư mục: [run_manifest_v2.json](run_manifest_v2.json), [coverage_matrix_v2.json](coverage_matrix_v2.json), [v1_to_v2_delta.json](v1_to_v2_delta.json), [per_query_audit_sample.json](per_query_audit_sample.json), [unit_test_results.json](unit_test_results.json).
