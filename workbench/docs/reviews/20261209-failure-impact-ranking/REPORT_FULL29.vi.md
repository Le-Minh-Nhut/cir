# BÁO CÁO ĐO ĐẠC VÀ XẾP HẠNG ẢNH HƯỞNG ĐẦY ĐỦ 29 FAILURE CIR (`F01–F29`)

- **Run ID:** `20261209_failure_impact_ranking`
- **Phạm vi dữ liệu & mô hình:** EDIR (`1,003` test / `28,645` gallery), PinPoint (`1,337` test / `109,598` corpus_full), FashionIQ (`6,016` val / `15,415` gallery); `16` specialist CIR + `GME-Qwen2-VL-2B` (`17` models thuộc `5` họ kiến trúc).
- **Strong Cohort (khóa trước khi xếp hạng):** `clip4cir, conesep, mtst_ptha, qure, sprc, tme, v07_gme_2b` *(chỉ gọi là mạnh trong cohort hiện tại, không gọi là SOTA toàn ngành)*.
- **Nguồn nhãn AI chẩn đoán:** `label_source=ai_codex_6_1_sol_high`, `human_verified=false`. Toàn bộ verdict khoa học `v1–v4` và ranh giới thiếu `validated_labels_v3.json` được giữ nguyên tuyệt đối.

## 1. Cấu hình & Chứng cứ kiểm định Codex 6.1-sol-high
- **Model / Reasoning yêu cầu:** `codex 6.1-sol-high` (`model_slug=gpt-6.1-sol`, `reasoning_effort=high`)
- **CLI runner:** `codex-cli 0.177.3`
- **Command template (đã khử secrets):** `codex exec -m gpt-6.1-sol -c model_reasoning_effort="high" -s read-only --ephemeral --skip-git-repo-check -C <empty_sandbox> --output-schema <dense_output_schema.json> --json -o <out.json> -i <ref.jpg> [-i <c_k.jpg> ...] -`
- **Actual model ID quan sát được:** `null` — *requested_config_verified_only_served_model_not_reported_by_cli*
- **Thống kê lượt chấm:** Mẫu đại diện `dense_v2` = `180/180` query (`683/683` cuộc gọi hợp lệ, Pass C = `205` batch / `157` query, thiếu ô = `0`); mẫu chẩn đoán tách riêng `sparse_v1` = `120/120` query; đồng thuận Pass A↔B relevance = `0.8637` (Cohen's κ = `0.7773`). Xem chi tiết độ ổn định từng mã tại [`tables/per_failure_ab_agreement.csv`](tables/per_failure_ab_agreement.csv), độ phủ tại [`tables/dense_coverage_and_counts.csv`](tables/dense_coverage_and_counts.csv), so sánh 3 trạng thái tại [`tables/three_state_comparison.csv`](tables/three_state_comparison.csv), và báo cáo sửa lỗi + kiểm toán tại [`BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md`](BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md).

## 2. Thiết kế lấy mẫu & Tách bạch 3 Track so sánh
- **Mẫu xác suất đại diện (`n=180`):** Phân tầng cân bằng EDIR (`60`), PinPoint (`60`), FashionIQ (`60`), bao gồm cả ca đúng và ca sai; ước lượng toàn tập dùng Horvitz-Thompson ($w_i = N_h/n_h$) với stratified cluster bootstrap 95% CI (`B=2,000`).
- **Mẫu chẩn đoán tập trung (`n=120`):** Tách biệt hoàn toàn (`overlap=0`), chọn các ca bất đồng giữa họ kiến trúc, đích hiếm và ứng viên failure ít phủ. **Tuyệt đối không gộp mẫu này vào tỷ lệ toàn tập.**
- **3 Track xếp hạng:** (1) `Track 1` đo trên toàn tập từ output tất định (`F02, F03, F14, F28, F29`), (2) `Track 2` đo qua AI chẩn đoán trọng số HT macro `1/3` mỗi dataset với cohort đồng nhất `Hit@1_raw` trên EDIR/PinPoint (`sprc, conesep, qure, clip4cir, v07_gme_2b`) và FashionIQ (`sprc, qure, clip4cir`) cho `19` model-retrieval failures ở đơn vị nguyên tử `(query, model, failure)` slot (`top1_id_noref` riêng cho `pinpoint_corpus_full_noref`, không bao giờ mượn nhãn raw), đồng thời tách riêng `F19` thành `T2-Annotation-Audit` mức query (kèm nhánh `insufficient_visual_evidence`); (3) `Track 3` đo các đơn vị chuyên biệt (`F05, F06, F07, F11, F15, F16, F17, F18, F27`). **Lưu ý missingness:** Track 2 đếm theo từng `(query, model, F_id)` slot gồm `N_known`, `N_not_flagged_sparse` (bỏ sót không gắn cờ dưới prompt thưa, tính là chưa biết thay vì 0), và `N_uncertain`; báo cáo cả `strict`, `explicit_inclusive` (`present + uncertain`), và Manski `miss_upper` (`present + uncertain + sparse`) vào identification band; khi `observed_burden=0` dùng cận trên Clopper-Pearson (Kish `n_eff`).

## 3. Bảng tổng hợp ĐẦY ĐỦ 29 Failure (`F01–F29`)

| F_id | Tên | Track & Rank/Status | v4 Status | Phổ biến | Observed Burden [95% CI] | % Ca sai | Cohort mạnh | Độ rộng (M / DS) | Khả thi | Nguồn nhãn |
|---|---|---|---|---:|---|---:|---|---|---|---|
| [`F01`](evidence_cards/F01.md) | Negation Inversion | `T2-Model#10 (samp 7-13; ident 10; exp-incl #10)` | `confirmed_in_scope` | 5.64% | **5.43%** [3.36%, 7.78%] | 7.40% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 4.44%..7.39%); EDIR+PP Strong=0.070 vs DCNet(1 non-strong)=0.066 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F02`](evidence_cards/F02.md) | Reference-Copy | `T1-PP-raw-only (PP#1, EDIR=NA_noref)` | `confirmed_in_scope` | 41.29% | **41.01%** [38.02%, 44.12%] | 48.80% | Strong=0.343 vs NonStrong=0.426 | 17/17 (fashioniq,pinpoint) | `high` | `deterministic_benchmark_output` |
| [`F03`](evidence_cards/F03.md) | Modality Imbalance | `T1-Common#2 (band 2; EDIR#3, PP#3)` | `confirmed_in_scope` | 20.03% | **19.57%** [18.47%, 20.78%] | 25.05% | Strong=0.170 vs NonStrong=0.215 | 17/17 (edir,fashioniq_v2_450,pinpoint) | `high` | `deterministic_benchmark_output` |
| [`F04`](evidence_cards/F04.md) | Multi-Constraint Interference | `T2-Model#2 (samp 1-5; ident 1-2; exp-incl #1)` | `qualified` | 26.15% | **24.28%** [19.86%, 28.62%] | 33.05% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 18.49%..30.50%); EDIR+PP Strong=0.226 vs DCNet(1 non-strong)=0.316 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F05`](evidence_cards/F05.md) | Attribute Misbinding | `T2-Model#14 (samp 13-19; ident 13-16; exp-incl #13)` | `confirmed_in_scope` | 1.29% | **0.98%** [0.22%, 1.93%] | 1.33% | Strong T2 cohort: 2/5 >1% (4/5 >0, range 0.00%..1.66%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.008 | 4/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F06`](evidence_cards/F06.md) | Caption Primacy Bias | `T2-Model#7 (samp 4-10; ident 6-9; exp-incl #7)` | `qualified` | 10.71% | **9.96%** [7.10%, 12.94%] | 13.56% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 8.91%..11.23%); EDIR+PP Strong=0.091 vs DCNet(1 non-strong)=0.118 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F07`](evidence_cards/F07.md) | Pseudo-Relative Reasoning | `T2-Model#6 (samp 4-9; ident 6-8; exp-incl #6)` | `confirmed_in_scope` | 11.73% | **11.37%** [8.20%, 14.75%] | 15.48% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 6.31%..15.20%); EDIR+PP Strong=0.080 vs DCNet(1 non-strong)=0.112 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F08`](evidence_cards/F08.md) | Geometric Blindness | `T2-Model#9 (samp 6-11; ident 7-9; exp-incl #9)` | `confirmed_in_scope` | 9.56% | **9.14%** [6.46%, 12.04%] | 12.44% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 6.64%..11.89%); EDIR+PP Strong=0.110 vs DCNet(1 non-strong)=0.181 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F09`](evidence_cards/F09.md) | Cardinality Blindness | `T2-Model#13 (samp 10-18; ident 13-14; exp-incl #14)` | `qualified` | 3.07% | **2.75%** [1.03%, 4.67%] | 3.74% | Strong T2 cohort: 4/5 >1% (5/5 >0, range 0.76%..2.76%); EDIR+PP Strong=0.016 vs DCNet(1 non-strong)=0.016 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F10`](evidence_cards/F10.md) | Fine-Grained Blindness | `T2-Model#4 (samp 2-7; ident 3-5; exp-incl #4)` | `confirmed_in_scope` | 17.07% | **16.08%** [12.44%, 19.91%] | 21.89% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 10.69%..22.74%); EDIR+PP Strong=0.159 vs DCNet(1 non-strong)=0.304 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F11`](evidence_cards/F11.md) | Paraphrase Brittleness | `not_comparable_unit (266 paraphrase groups / 2,620 pairs)` | `confirmed_in_scope` | NA | **NA** NA | NA | Observed in GME-2B (38.49% group-mean pair flip) and 16/16 specialists | 17/17 (pinpoint) | `high` | `v4_j03_and_v2_e12` |
| [`F12`](evidence_cards/F12.md) | Cross-Category Lock | `T2-Model#11 (samp 10-13; ident 11-12; exp-incl #12)` | `confirmed_in_scope` | 4.38% | **4.38%** [2.64%, 6.24%] | 5.96% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 2.41%..7.00%); EDIR+PP Strong=0.066 vs DCNet(1 non-strong)=0.050 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F13`](evidence_cards/F13.md) | Pragmatic Intent Blindness | `T2-Model#8 (samp 6-11; ident 6-9; exp-incl #8)` | `undetermined` | 9.14% | **9.14%** [6.78%, 11.98%] | 12.45% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 5.77%..15.06%); EDIR+PP Strong=0.123 vs DCNet(1 non-strong)=0.222 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F14`](evidence_cards/F14.md) | Same-Scene Lock | `T1-EDIR-only (EDIR#1, PP=NA)` | `qualified` | 68.95% | **68.95%** [67.24%, 70.49%] | 92.86% | Strong=0.640 vs NonStrong=0.742 | 17/17 (edir) | `high` | `deterministic_benchmark_output` |
| [`F15`](evidence_cards/F15.md) | Large-Scale Retrieval Degradation | `not_comparable_unit (gallery scaling & rarity separated, 17 models)` | `confirmed_in_scope` | NA | **NA** NA | NA | Gallery scaling: 16/16 spec drop 1k->109.6k noref (tracks Null A tail dilution) + GME-2B drops 8.6k->109.6k noref (2-point protocol); Rarity separated (16/16 spec R@1_raw; multi-positive & incomplete-qrel confounds) | 17/17 (pinpoint) | `high` | `v2_e03_v4_rarity_and_v3_gme_scaling` |
| [`F16`](evidence_cards/F16.md) | Embedding Hubness | `not_comparable_unit (hubness & CSLS k=10 split by dataset/protocol)` | `confirmed_in_scope` | NA | **NA** NA | NA | Protocol-split (no single pooled X/17 affected count: CSLS gain != hubness incidence & specialist deltas lack p-values): GME-2B shows non-sig ΔR@1 drops on EDIR/PP (FIQ untested); specialists: EDIR (8/16 ΔR@1>0); PP raw (12/16 ΔR@1>0, 13/16 ΔmAP@10>0; noref untested); FIQ transductive_val_gallery (14/16 ΔR@10>0, 16/16 Gini↓) | NA/17 (edir,pinpoint,fashioniq) | `high` | `v4_f16_gme_csls_and_v2_e14` |
| [`F17`](evidence_cards/F17.md) | Uncertainty Blindness | `not_comparable_unit (AUROC & FAR@TPR80 calibration)` | `qualified` | NA | **NA** NA | NA | 17/17 models have calibration AUROC < 0.75 with FAR@TPR80 ~58.9%-62.1% | 17/17 (edir,pinpoint) | `medium` | `v4_f17_detector_and_e15` |
| [`F18`](evidence_cards/F18.md) | Negative Transfer & Domain Disparity | `not_comparable_unit (36-run 2-domain training contrast)` | `qualified_domain_pair_tested` | NA | **NA** NA | NA | Tested on clip4cir, conesep, sprc (0 neg>1pp on A, 0 neg>1pp on B); wide CI on small Domain B (g=10) & far domains untested | 0/3 (pinpoint) | `medium` | `v4_j13_e16_aggregate` |
| [`F19`](evidence_cards/F19.md) | Annotation Noise & False Negative | `T2-Annotation-Audit (query-level; not ranked with model failures)` | `undetermined` | 61.75% | **51.75%** [46.72%, 56.51%] | 70.44% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 49.59%..52.98%); EDIR+PP Strong=0.500 vs DCNet(1 non-strong)=0.583 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F20`](evidence_cards/F20.md) | Open-Ended Difference | `T2-Model#12 (samp 8-14; ident 11-12; exp-incl #11)` | `confirmed_in_scope` | 4.37% | **4.37%** [2.00%, 6.94%] | 5.95% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 2.32%..7.05%); EDIR+PP Strong=0.046 vs DCNet(1 non-strong)=0.053 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F21`](evidence_cards/F21.md) | Photo-Presentation Gravity | `T2-Model#5 (samp 2-7; ident 4-5; exp-incl #5)` | `weakened` | 16.35% | **16.03%** [12.18%, 20.12%] | 21.82% | Strong T2 cohort: 5/5 >1% (5/5 >0, range 8.99%..22.94%); EDIR+PP Strong=0.186 vs DCNet(1 non-strong)=0.255 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `low` | `ai_codex_6_1_sol_high` |
| [`F22`](evidence_cards/F22.md) | Co-Occurring Object Leakage | `T2-Model#15 (samp 13-19; ident 14-16; exp-incl #15)` | `weakened` | 0.90% | **0.90%** [0.00%, 1.93%] | 1.22% | Strong T2 cohort: 3/5 >1% (5/5 >0, range 0.51%..1.80%); EDIR+PP Strong=0.013 vs DCNet(1 non-strong)=0.034 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F23`](evidence_cards/F23.md) | Gaze Direction Blindness | `zero_observed_dense (0/780 applicable; samp 12-19; ident 19)` | `weakened` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | Strong T2 cohort: 0/5 >1% (0/5 >0, range 0.00%..0.00%); EDIR+PP Strong=0.000 vs DCNet(1 non-strong)=0.000 | 0/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `low` | `ai_codex_6_1_sol_high` |
| [`F24`](evidence_cards/F24.md) | Limb Pose Blindness | `T2-Model#17 (samp 13-19; ident 17; exp-incl #17)` | `undetermined` | 0.51% | **0.51%** [0.00%, 1.52%] | 0.69% | Strong T2 cohort: 0/5 >1% (5/5 >0, range 0.51%..0.76%); EDIR+PP Strong=0.008 vs DCNet(1 non-strong)=0.008 | 5/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F25`](evidence_cards/F25.md) | Homophone Hijack | `T2-Model#18 (samp 14-19; ident 18; exp-incl #18)` | `confirmed_in_scope` | 0.46% | **0.46%** [0.00%, 0.93%] | 0.62% | Strong T2 cohort: 0/5 >1% (4/5 >0, range 0.00%..0.86%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.009 | 4/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F26`](evidence_cards/F26.md) | Gender-Identity Drop | `T2-Model#16 (samp 13-19; ident 14-16; exp-incl #16)` | `qualified` | 0.95% | **0.84%** [0.13%, 1.71%] | 1.14% | Strong T2 cohort: 1/5 >1% (4/5 >0, range 0.00%..1.77%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.023 | 4/5 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F27`](evidence_cards/F27.md) | Visual Edit-Distance Cliff | `not_comparable_unit (partial Spearman edit-distance)` | `confirmed_in_scope` | NA | **NA** NA | NA | 16/16 specialists show positive partial Spearman rank-distance correlation (CORRELATIONAL_ONLY; not causal) | 16/16 (edir) | `high` | `v4_e01_density_controlled` |
| [`F28`](evidence_cards/F28.md) | BLIP-2 Blind Spot | `T1-BLIP2-only (10 BLIP-2 models; EDIR#4, PP#4)` | `qualified` | 9.39% | **9.39%** [8.17%, 10.50%] | 12.87% | Strong=0.089 vs NonStrong=0.100 | 10/10 (edir,pinpoint) | `high` | `deterministic_benchmark_output` |
| [`F29`](evidence_cards/F29.md) | Pure Fusion Failure | `T1-Common#1 (band 1; EDIR#2, PP#2)` | `confirmed_in_scope` | 35.46% | **35.43%** [34.41%, 36.56%] | 44.20% | Strong=0.332 vs NonStrong=0.384 | 17/17 (edir,fashioniq_v2_450,pinpoint) | `high` | `deterministic_benchmark_output` |

## 3b. Phân rã theo Dataset, Họ kiến trúc & Strong Cohort (Track 1)

| F_id | Tên | EDIR Macro | PinPoint Macro | Strong Cohort | Non-Strong | Range (min..max model) |
|---|---|---:|---:|---:|---:|---|
| `F02` | Reference-Copy | NA | 41.01% | 34.31% | 42.58% | `11.07%..72.92%` |
| `F03` | Modality Imbalance | 26.64% | 12.49% | 16.99% | 21.52% | `7.70%..36.19%` |
| `F14` | Same-Scene Lock | 68.95% | NA | 63.97% | 74.16% | `57.33%..82.65%` |
| `F28` | BLIP-2 Blind Spot | 13.40% | 5.37% | 8.93% | 9.99% | `4.71%..16.25%` |
| `F29` | Pure Fusion Failure | 33.46% | 37.40% | 33.17% | 38.41% | `19.74%..55.80%` |
| `F01` | Negation Inversion | NA | 3.80% | 3.70% | 3.90% | `3.44%..3.96%` |
| `F12` | Cross-Category Lock | NA | 7.06% | 6.92% | 6.90% | `5.91%..7.70%` |

## 3c. Độ nhạy Trọng số & Giới hạn Strict vs Inclusive

| F_id | T1 Macro DS×Fam | T1 Equal-Model | T1 Strong-Only | T2 AI Stable-Only | T2 AI Strict | T2 AI Exp-Incl | T2 AI Miss-Upper | T2 AI Pop-Wt | T2 PP-Raw | T2 PP-NoRef | T2 3DS-NoRef | T2 FIQ-H10 | Rank (Strict / Samp / Ident) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `F01` | 3.80% | 3.82% | 3.70% | 5.21% | 5.43% | 7.71% | 7.71% | 3.66% | 6.78% | 4.43% | 4.65% | 5.25% | `#10 / 7-13 / 10` |
| `F02` | 41.01% | 39.17% | 34.31% | 20.60% | 20.60% | 22.08% | 22.08% | 19.59% | 39.76% | 1.38% | 7.81% | 19.51% | `#3 / 2-5 / 3-4` |
| `F03` | 19.57% | 19.66% | 16.99% | 27.01% | 28.86% | 32.85% | 32.85% | 23.18% | 46.85% | 17.43% | 19.05% | 27.58% | `#1 / 1-2 / 1-2` |
| `F04` | NA | NA | NA | 21.41% | 24.28% | 33.10% | 33.10% | 26.33% | 25.19% | 14.67% | 20.77% | 20.42% | `#2 / 1-5 / 1-2` |
| `F05` | NA | NA | NA | 0.00% | 0.98% | 3.20% | 3.20% | 1.33% | 0.69% | 1.75% | 1.33% | 0.45% | `#14 / 13-19 / 13-16` |
| `F06` | NA | NA | NA | 9.10% | 9.96% | 14.95% | 14.95% | 10.93% | 6.93% | 4.98% | 9.31% | 8.28% | `#7 / 4-10 / 6-9` |
| `F07` | NA | NA | NA | 10.47% | 11.37% | 15.41% | 15.41% | 15.25% | 8.32% | 2.07% | 9.29% | 10.30% | `#6 / 4-9 / 6-8` |
| `F08` | NA | NA | NA | 7.40% | 9.14% | 11.28% | 11.28% | 6.71% | 5.26% | 2.44% | 8.20% | 8.41% | `#9 / 6-11 / 7-9` |
| `F09` | NA | NA | NA | 2.06% | 2.75% | 2.75% | 2.75% | 4.06% | 1.38% | 1.38% | 2.75% | 2.57% | `#13 / 10-18 / 13-14` |
| `F10` | NA | NA | NA | 14.88% | 16.08% | 21.82% | 21.82% | 16.45% | 18.87% | 8.66% | 12.68% | 14.43% | `#4 / 2-7 / 3-5` |
| `F12` | 7.06% | 6.91% | 6.92% | 4.38% | 4.38% | 4.58% | 4.58% | 1.98% | 10.02% | 3.29% | 2.13% | 4.38% | `#11 / 10-13 / 11-12` |
| `F13` | NA | NA | NA | 8.44% | 9.14% | 12.23% | 12.23% | 6.02% | 24.53% | 10.33% | 4.41% | 9.14% | `#8 / 6-11 / 6-9` |
| `F14` | 68.95% | 69.96% | 63.97% | NA | NA | NA | NA | NA | NA | NA | NA | NA | `T1-only` |
| `F19` | NA | NA | NA | 45.51% | 51.75% | 63.31% | 63.31% | 54.54% | 67.68% | 61.36% | 49.64% | 47.49% | `Audit (query-level)` |
| `F20` | NA | NA | NA | 3.45% | 4.37% | 5.04% | 5.04% | 4.22% | 6.44% | 2.50% | 3.06% | 3.84% | `#12 / 8-14 / 11-12` |
| `F21` | NA | NA | NA | 12.46% | 16.03% | 17.93% | 17.93% | 13.44% | 27.58% | 4.54% | 8.35% | 14.93% | `#5 / 2-7 / 4-5` |
| `F22` | NA | NA | NA | 0.28% | 0.90% | 1.55% | 1.55% | 0.36% | 0.84% | 1.13% | 1.00% | 0.90% | `#15 / 13-19 / 14-16` |
| `F23` | NA | NA | NA | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | `zero_strict / 12-19 / 19` |
| `F24` | NA | NA | NA | 0.51% | 0.51% | 0.51% | 0.51% | 0.18% | 0.00% | 0.00% | 0.51% | 0.51% | `#17 / 13-19 / 17` |
| `F25` | NA | NA | NA | 0.46% | 0.46% | 0.46% | 0.46% | 0.22% | 1.38% | 1.72% | 0.57% | 0.46% | `#18 / 14-19 / 18` |
| `F26` | NA | NA | NA | 0.84% | 0.84% | 1.47% | 1.47% | 1.01% | 1.43% | 1.43% | 0.84% | 0.48% | `#16 / 13-19 / 14-16` |
| `F28` | 9.39% | 9.46% | 8.93% | NA | NA | NA | NA | NA | NA | NA | NA | NA | `T1-only` |
| `F29` | 35.43% | 36.25% | 33.17% | NA | NA | NA | NA | NA | NA | NA | NA | NA | `T1-only` |

## 3d. Bảng Track 2 riêng 19 Model-Retrieval Failures (bao gồm F02, F03; tách F19)
*Đơn vị đồng nhất: 780 cohort `(query, model)` slots trên `rep180` (`Hit@1_raw`). Các mục bằng 0 strict & thiếu nhãn hiển thị `zero_strict` thay vì thứ hạng ưu tiên.*

| F_id | Tên | Strict Rank (Samp / Ident) | Mode | Present / Absent / N/A / Unc / Sparse | Prevalence | Burden Strict [95% CI] | Exp-Incl | Miss-Upper | P(E|M) | PP Raw → NoRef | Breadth AI Cohort (>1% / >0) |
|---|---|---|---|---|---:|---|---:|---:|---:|---|---|
| `F03` | Modality Imbalance | `#1 (1-2 / 1-2)` | `dense_v2` | `240/500/0/40/0` | 29.37% | **28.86%** [25.09%, 32.96%] | 32.85% | 32.85% | 98.27% | 46.85% → 17.43% | `5/5` / `5/5` |
| `F04` | Multi-Constraint Interference | `#2 (1-5 / 1-2)` | `dense_v2` | `198/177/309/96/0` | 26.15% | **24.28%** [19.86%, 28.62%] | 33.10% | 33.10% | 92.83% | 25.19% → 14.67% | `5/5` / `5/5` |
| `F02` | Reference-Copy | `#3 (2-5 / 3-4)` | `dense_v2` | `161/591/10/18/0` | 20.60% | **20.60%** [17.02%, 24.43%] | 22.08% | 22.08% | 100.00% | 39.76% → 1.38% | `5/5` / `5/5` |
| `F10` | Fine-Grained Blindness | `#4 (2-7 / 3-5)` | `dense_v2` | `132/191/394/63/0` | 17.07% | **16.08%** [12.44%, 19.91%] | 21.82% | 21.82% | 94.24% | 18.87% → 8.66% | `5/5` / `5/5` |
| `F21` | Photo-Presentation Gravity | `#5 (2-7 / 4-5)` | `dense_v2` | `130/213/420/17/0` | 16.35% | **16.03%** [12.18%, 20.12%] | 17.93% | 17.93% | 98.05% | 27.58% → 4.54% | `5/5` / `5/5` |
| `F07` | Pseudo-Relative Reasoning | `#6 (4-9 / 6-8)` | `dense_v2` | `82/121/536/41/0` | 11.73% | **11.37%** [8.20%, 14.75%] | 15.41% | 15.41% | 96.97% | 8.32% → 2.07% | `5/5` / `5/5` |
| `F06` | Caption Primacy Bias | `#7 (4-10 / 6-9)` | `dense_v2` | `81/248/410/41/0` | 10.71% | **9.96%** [7.10%, 12.94%] | 14.95% | 14.95% | 92.98% | 6.93% → 4.98% | `5/5` / `5/5` |
| `F13` | Pragmatic Intent Blindness | `#8 (6-11 / 6-9)` | `dense_v2` | `75/75/601/29/0` | 9.14% | **9.14%** [6.78%, 11.98%] | 12.23% | 12.23% | 100.00% | 24.53% → 10.33% | `5/5` / `5/5` |
| `F08` | Geometric Blindness | `#9 (6-11 / 7-9)` | `dense_v2` | `80/75/601/24/0` | 9.56% | **9.14%** [6.46%, 12.04%] | 11.28% | 11.28% | 95.55% | 5.26% → 2.44% | `5/5` / `5/5` |
| `F01` | Negation Inversion | `#10 (7-13 / 10)` | `dense_v2` | `48/35/677/20/0` | 5.64% | **5.43%** [3.36%, 7.78%] | 7.71% | 7.71% | 96.35% | 6.78% → 4.43% | `5/5` / `5/5` |
| `F12` | Cross-Category Lock | `#11 (10-13 / 11-12)` | `dense_v2` | `39/51/688/2/0` | 4.38% | **4.38%** [2.64%, 6.24%] | 4.58% | 4.58% | 100.00% | 10.02% → 3.29% | `5/5` / `5/5` |
| `F20` | Open-Ended Difference | `#12 (8-14 / 11-12)` | `dense_v2` | `33/52/689/6/0` | 4.37% | **4.37%** [2.00%, 6.94%] | 5.04% | 5.04% | 100.00% | 6.44% → 2.50% | `5/5` / `5/5` |
| `F09` | Cardinality Blindness | `#13 (10-18 / 13-14)` | `dense_v2` | `22/5/753/0/0` | 3.07% | **2.75%** [1.03%, 4.67%] | 2.75% | 2.75% | 89.60% | 1.38% → 1.38% | `5/5` / `5/5` |
| `F05` | Attribute Misbinding | `#14 (13-19 / 13-16)` | `dense_v2` | `10/536/216/18/0` | 1.29% | **0.98%** [0.22%, 1.93%] | 3.20% | 3.20% | 75.96% | 0.69% → 1.75% | `4/5` / `4/5` |
| `F22` | Co-Occurring Object Leakage | `#15 (13-19 / 14-16)` | `dense_v2` | `8/543/223/6/0` | 0.90% | **0.90%** [0.00%, 1.93%] | 1.55% | 1.55% | 100.00% | 0.84% → 1.13% | `5/5` / `5/5` |
| `F26` | Gender-Identity Drop | `#16 (13-19 / 14-16)` | `dense_v2` | `7/355/402/16/0` | 0.95% | **0.84%** [0.13%, 1.71%] | 1.47% | 1.47% | 88.21% | 1.43% → 1.43% | `4/5` / `4/5` |
| `F24` | Limb Pose Blindness | `#17 (13-19 / 17)` | `dense_v2` | `5/0/775/0/0` | 0.51% | **0.51%** [0.00%, 1.52%] | 0.51% | 0.51% | 100.00% | 0.00% → 0.00% | `5/5` / `5/5` |
| `F25` | Homophone Hijack | `#18 (14-19 / 18)` | `dense_v2` | `4/26/750/0/0` | 0.46% | **0.46%** [0.00%, 0.93%] | 0.46% | 0.46% | 100.00% | 1.38% → 1.72% | `4/5` / `4/5` |
| `F23` | Gaze Direction Blindness | `zero_strict (samp 12-19 / ident 19)` | `dense_v2` | `0/0/780/0/0` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | 0.00% | NA | 0.00% → 0.00% | `0/5` / `0/5` |

## 3e. Phân tích chồng lấp có hướng & Phân rã Burden (19 Track 2 Model Failures)
*Tính trực tiếp từ 569 wrong slots trên cohort `rep180` (`Hit@1_raw`, trọng số HT macro `1/3` mỗi dataset; file đầy đủ: [`tables/track2_19_overlap_analysis.csv`](tables/track2_19_overlap_analysis.csv)).*
- **Phân biệt 4 đại lượng (chỉ là đồng xuất hiện quan sát, KHÔNG phải causal effect hay mức Recall thu hồi được):** (1) `Marginal observed burden` $= \widehat{P}(E, F_i)$; (2) `Shared observed burden` $= \widehat{P}(E, F_i, F_{j^*})$ với $F_{j^*}$ là failure đồng xuất hiện có trọng số lớn nhất; (3) `Residual observed burden` $= \widehat{P}(E, F_i, \neg F_{j^*})$ tính trực tiếp trên từng slot; (4) `Unique observed burden` (trong 19 mã Track 2) $= \widehat{P}(E, F_i, \forall k\neq i: \neg F_k)$.
- **Nguồn gốc overlap cao:** (i) *Bao hàm logic theo định nghĩa/rubric* (`F02 ⊂ F03` 161/161, `F06 ⊂ F04` 75/75, `F12 ⊂ F03` 39/39); (ii) *Hiệu ứng dây chuyền exact ref-copy dưới giao thức `raw`* (`top1_id == ref_id` đồng kích hoạt mọi mã có điều kiện edit không được thực thi, đặc biệt `F21` 95/127, `F13` 63/75, `F10` 64/123, `F07` 46/79); (iii) *Ghép tiền điều kiện theo loại query* (`F12–F13` trên PinPoint Complement/Explore); và (iv) *Đồng xuất hiện thực nghiệm* (`F04` với `F10`/`F07`/`F08`/`F01`).

| F_id | Marginal Burden | #Wrong+P | Top Co-F (#) | P(j\|i,E) Unw / Wt | Shared Burden | Residual (excl Top) | Unique w/in 19 (Burden / #Obs / #Conf) | Exact RefCopy% | Unres (Top / Any18) |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| `F03` | **28.86%** | 236 | `F02` (161) | 68.22% / 71.38% | 20.60% | 8.26% | 0.96% (8 / 7) | 61.44% | 0 / 17 |
| `F04` | **24.28%** | 182 | `F06` (75) *(2nd: `F03` 83, 40.98%)* | 41.21% / 41.04% | 9.96% | 14.31% | 2.53% (17 / 14) | 30.22% | 11 / 25 |
| `F02` | **20.60%** | 161 | `F03` (161) | 100.00% / 100.00% | 20.60% | 0.00% | 0.00% (0 / 0) | 90.06% | 0 / 10 |
| `F10` | **16.08%** | 123 | `F03` (77) | 62.60% / 63.79% | 10.26% | 5.82% | 0.31% (3 / 1) | 52.03% | 0 / 14 |
| `F21` | **16.03%** | 127 | `F03` (114) | 89.76% / 90.41% | 14.49% | 1.54% | 0.00% (0 / 0) | 74.80% | 0 / 7 |
| `F07` | **11.37%** | 79 | `F03` (59) | 74.68% / 76.88% | 8.74% | 2.63% | 0.00% (0 / 0) | 58.23% | 1 / 4 |
| `F06` | **9.96%** | 75 | `F04` (75) | 100.00% / 100.00% | 9.96% | 0.00% | 0.00% (0 / 0) | 18.67% | 0 / 8 |
| `F13` | **9.14%** | 75 | `F03` (68) | 90.67% / 91.21% | 8.34% | 0.80% | 0.30% (3 / 2) | 84.00% | 2 / 11 |
| `F08` | **9.14%** | 77 | `F03` (50) | 64.94% / 61.55% | 5.62% | 3.51% | 0.13% (1 / 1) | 24.68% | 1 / 4 |
| `F01` | **5.43%** | 46 | `F03` (29) | 63.04% / 64.07% | 3.48% | 1.95% | 0.22% (2 / 1) | 32.61% | 1 / 2 |
| `F12` | **4.38%** | 39 | `F03` (39) | 100.00% / 100.00% | 4.38% | 0.00% | 0.00% (0 / 0) | 64.10% | 0 / 6 |
| `F20` | **4.37%** | 33 | `F03` (29) | 87.88% / 89.73% | 3.92% | 0.45% | 0.00% (0 / 0) | 75.76% | 0 / 0 |
| `F09` | **2.75%** | 19 | `F04` (13) | 68.42% / 75.05% | 2.06% | 0.69% | 0.00% (0 / 0) | 10.53% | 0 / 5 |
| `F05` | **0.98%** | 7 | `F04` (4) | 57.14% / 60.45% | 0.59% | 0.39% | 0.22% (2 / 2) | 14.29% | 0 / 1 |
| `F22` | **0.90%** | 8 | `F03` (8) | 100.00% / 100.00% | 0.90% | 0.00% | 0.00% (0 / 0) | 25.00% | 0 / 0 |
| `F26` | **0.84%** | 6 | `F13` (2) | 33.33% / 28.05% | 0.23% | 0.60% | 0.60% (4 / 2) | 0.00% | 2 / 2 |
| `F24` | **0.51%** | 5 | `F03` (5) | 100.00% / 100.00% | 0.51% | 0.00% | 0.00% (0 / 0) | 0.00% | 0 / 0 |
| `F25` | **0.46%** | 4 | `F04` (4) | 100.00% / 100.00% | 0.46% | 0.00% | 0.00% (0 / 0) | 0.00% | 0 / 1 |
| `F23` | **0.00%** | 0 | NA | NA / NA | 0.00% | 0.00% | 0.00% (0 / 0) | NA | 0 / 0 |

## 4. Đối chiếu song song: Official Qrels vs AI-Diagnostic Layer (trong pool đã chấm)
- **`representative_prob` (`n=180`):** Official targets bị AI chấm `irrelevant` = `63/256` (`24.61%`); ứng viên không thuộc target trong pool được AI chấm `relevant` (tiềm năng false negative trong pool) = `132/639` (`20.66%`). *Strictly bounded to the judged candidate pool; NOT full-gallery annotation.*
- **`diagnostic_purposive` (`n=120`):** Official targets bị AI chấm `irrelevant` = `37/158` (`23.42%`); ứng viên không thuộc target trong pool được AI chấm `relevant` (tiềm năng false negative trong pool) = `112/439` (`25.51%`). *Strictly bounded to the judged candidate pool; NOT full-gallery annotation.*

## 5. Tóm tắt đủ 29 Failure theo 6 tiêu chí (`F01–F29`)
*Ghi chú: Toàn bộ 29 mục được trình bày trung lập theo dữ liệu đo được; không có khuyến nghị chọn đề tài nào.*

### F01 — Negation Inversion ([Evidence Card](evidence_cards/F01.md))
- **Định nghĩa quan sát & đơn vị:** When an edit instruction contains explicit negation, removal, or exclusion ('not', 'without', 'remove', 'no X'), the model retrieves candidates containing the forbidden/excluded object or attribute. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 103/29748` (`N_kno/N_sp/N_unc = 763/0/17`), `prevalence = 5.64%`, `observed_burden = 5.43% [3.36%, 7.78%]` (`exp-incl = 7.71%`, `miss-upper = 7.71%`), `error_share = 7.40%` (Track 3: `NA`; Diag-120: `12.50%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 4.44%..7.39%); EDIR+PP Strong=0.070 vs DCNet(1 non-strong)=0.066 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 1`.
- **Khoảng trống & Khả thi (`high`):** Specialists score 0–11.3% R@1 on PinPoint Negation and near-floor on EDIR V01; MLLM GME-2B reaches only 13.21% R@1 on PinPoint Negation. Standardized negation-specific evaluation & suppression verification remain open. *Khả thi:* Existing PinPoint Negation (53 test), EDIR V01 (97 pairs), FIQ V01 (272 pairs), plus Codex visual checks on sampled negation queries. RTX 5070 Ti 16 GiB & 17 models ready.

### F02 — Reference-Copy ([Evidence Card](evidence_cards/F02.md))
- **Định nghĩa quan sát & đơn vị:** Model ranks the unmodified reference image I_ref itself (or a near-duplicate copy) at rank 1 or above edited target images instead of the modified target. *(Loại: `retrieval_ranking`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1337/1337` (`N_kno/N_sp/N_unc = 1337/0/0`), `prevalence = 41.29%`, `observed_burden (Track 1 det) = 41.01% [38.02%, 44.12%]` | Track 2 AI (strict/exp-incl/miss-upper): `20.60%` / `22.08%` / `22.08%`, `error_share = 48.80%` (Track 3: `NA`; Diag-120: `30.00%`).
- **Độ dai dẳng & Độ rộng:** Strong=0.343 vs NonStrong=0.426 | `17/17` models trên `fashioniq,pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Raw PinPoint RefCopy@1 remains 49.2% on GME-2B and up to 89-98% on fine-tuned CLIP4Cir in V06; standard NoRef protocols mask reference-copy dominance. *Khả thi:* 100% deterministic measurement on full EDIR (1,003), PinPoint (1,337), and FIQ raw-split models (6,016) already computed.

### F03 — Modality Imbalance ([Evidence Card](evidence_cards/F03.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval behavior collapses toward single-modality matching (matching I_ref visually while ignoring edit text T, or matching text keywords T while ignoring visual identity of I_ref). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 20.03%`, `observed_burden (Track 1 det) = 19.57% [18.47%, 20.78%]` | Track 2 AI (strict/exp-incl/miss-upper): `28.86%` / `32.85%` / `32.85%`, `error_share = 25.05%` (Track 3: `NA`; Diag-120: `20.00%`).
- **Độ dai dẳng & Độ rộng:** Strong=0.170 vs NonStrong=0.215 | `17/17` models trên `edir,fashioniq_v2_450,pinpoint` | `unique_within_assessed = 5`.
- **Khoảng trống & Khả thi (`high`):** Even strong BLIP-2 and CLIP models frequently fail pairwise when one single-modality tower succeeds (I+T- or I-T+ -> F-), and vis_zero collapses Scene@1 while raising FWS_R@1. *Khả thi:* Full per-query unimodal decomposition (m_img, m_txt, m_fus, m_adddev) exists for 16 specialists + GME on EDIR/PP/FIQ-450.

### F04 — Multi-Constraint Interference ([Evidence Card](evidence_cards/F04.md))
- **Định nghĩa quan sát & đơn vị:** When an instruction specifies >=2 independent edit constraints, retrieved top candidates satisfy a subset of constraints while dropping or violating at least one constraint. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 471/29748` (`N_kno/N_sp/N_unc = 711/0/69`), `prevalence = 26.15%`, `observed_burden = 24.28% [19.86%, 28.62%]` (`exp-incl = 33.10%`, `miss-upper = 33.10%`), `error_share = 33.05%` (Track 3: `NA`; Diag-120: `40.00%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 18.49%..30.50%); EDIR+PP Strong=0.226 vs DCNet(1 non-strong)=0.316 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 12`.
- **Khoảng trống & Khả thi (`medium`):** Missing human-verified per-clause ground truth (822 blind items / 4,688 slots unrated by humans); V04 proxy min>mean is scale-sensitive (11/16 raw vs 9/16 z-cal). *Khả thi:* 51 locked candidate banks + V05 frozen features (3,685 images, 4,656 pairs) on disk; Codex 6.1-sol-high provides AI-diagnostic coverage on sampled queries.

### F05 — Attribute Misbinding ([Evidence Card](evidence_cards/F05.md))
- **Định nghĩa quan sát & đơn vị:** Requested attributes are bound to the wrong object/region in the image, or swapped attribute pairs under the same reference image cannot be separated. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 564/29748` (`N_kno/N_sp/N_unc = 762/0/18`), `prevalence = 1.29%`, `observed_burden = 0.98% [0.22%, 1.93%]` (`exp-incl = 3.20%`, `miss-upper = 3.20%`), `error_share = 1.33%` (Track 3: `FIQ J08 dual_swap vs dual_orig (n=32, 4 models): drop -50.00pp..-15.62pp (clip4cir: AB -31.2pp / BA -15.6pp; conesep: AB -50.0pp / BA -31.2pp; gme_2b: AB -37.5pp / BA -25.0pp; sprc: AB -28.1pp / BA -28.1pp; status=explicit_4state_verified; non_explicit_relative_open_ended_pending_human_verification)`; Diag-120: `4.17%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 2/5 >1% (4/5 >0, range 0.00%..1.66%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.008 | `4/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** Controlled dual_swap pairs (n=32) show -15.6pp to -50.0pp collapse even in ENCODER and strong BLIP-2/MLLM models. *Khả thi:* FIQ E09 n=32 same-neutral-ref pairs & J08 outputs on disk across 16 specialists + GME-2B.

### F06 — Caption Primacy Bias ([Evidence Card](evidence_cards/F06.md))
- **Định nghĩa quan sát & đơn vị:** In multi-clause asymmetric descriptions (clause C1 then clause C2), model prioritizes satisfying the first clause C1 over the later clause C2. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 370/29748` (`N_kno/N_sp/N_unc = 746/0/34`), `prevalence = 10.71%`, `observed_burden = 9.96% [7.10%, 12.94%]` (`exp-incl = 14.95%`, `miss-upper = 14.95%`), `error_share = 13.56%` (Track 3: `FIQ J08 balanced AB-BA (pattern_print, sleeve_length, n=44/fam, 4 models): AB-BA diff -2.27pp..+6.82pp, 95% CI spanning [-6.82pp, +15.91pp], p=0.3709..1.0000 (inconclusive / no p<0.05 order effect detected; wide CIs do not prove zero effect)`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 8.91%..11.23%); EDIR+PP Strong=0.091 vs DCNet(1 non-strong)=0.118 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** In our balanced FIQ J08 audit (n=40 per order), AB vs BA clause-order contrast showed wide confidence intervals and did not reach significance (p=0.37..1.00; inconclusive rather than proven zero effect), showing earlier uncalibrated asymmetric drops were confounded by attribute family. *Khả thi:* J08 balanced AB/BA dataset (n=88) and 4-model banks already evaluated.

### F07 — Pseudo-Relative Reasoning ([Evidence Card](evidence_cards/F07.md))
- **Định nghĩa quan sát & đơn vị:** For relative edit requests ('darker', 'shorter', 'more X'), model matches absolute attribute keywords rather than relative change direction from I_ref's current state. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 244/29748` (`N_kno/N_sp/N_unc = 752/0/28`), `prevalence = 11.73%`, `observed_burden = 11.37% [8.20%, 14.75%]` (`exp-incl = 15.41%`, `miss-upper = 15.41%`), `error_share = 15.48%` (Track 3: `FIQ J08 relative_more_B vs explicit_has_B (n=44/fam, 4 models; semantic=pending_human_verification): pattern_print -40.91pp..-15.91pp; sleeve_length -4.55pp..+0.00pp; v2 E06 1-step ladder (n=120, 16 spec) valid_forced_flip=4.2%..10.8%`; Diag-120: `10.00%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 6.31%..15.20%); EDIR+PP Strong=0.080 vs DCNet(1 non-strong)=0.112 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On FIQ E06 brightness ladders (n=120) and J08 relative_more_B, specialists and GME-2B struggle heavily (near-random 7.5%-9.2% on 1-step ladder). *Khả thi:* FIQ E06 (120 episodes) and J08 relative_more_B (44 episodes) ready on disk across 17 models.

### F08 — Geometric Blindness ([Evidence Card](evidence_cards/F08.md))
- **Định nghĩa quan sát & đơn vị:** Model misses requested 3D geometric transformations, object shape, viewpoint, perspective, or spatial orientation edits. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 179/29748` (`N_kno/N_sp/N_unc = 761/0/19`), `prevalence = 9.56%`, `observed_burden = 9.14% [6.46%, 12.04%]` (`exp-incl = 11.28%`, `miss-upper = 11.28%`), `error_share = 12.44%` (Track 3: `NA`; Diag-120: `5.83%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 6.64%..11.89%); EDIR+PP Strong=0.110 vs DCNet(1 non-strong)=0.181 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 1`.
- **Khoảng trống & Khả thi (`high`):** 16 specialists achieve median 22.5% on EDIR F08_geom; GME-2B low64 gets 32.5% and rises to 45.0% at high256 (J04), still missing >50% of geometric edits. *Khả thi:* EDIR E11 geom subset (n=40 in E11; broader shape/spatial/viewpoint categories n=182 in EDIR test) + J04 2x2 GME embeddings on disk.

### F09 — Cardinality Blindness ([Evidence Card](evidence_cards/F09.md))
- **Định nghĩa quan sát & đơn vị:** Model fails to retrieve candidates matching requested object counts or quantity changes (e.g., adding/removing instances to reach N objects). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 27/29748` (`N_kno/N_sp/N_unc = 780/0/0`), `prevalence = 3.07%`, `observed_burden = 2.75% [1.03%, 4.67%]` (`exp-incl = 2.75%`, `miss-upper = 2.75%`), `error_share = 3.74%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 4/5 >1% (5/5 >0, range 0.76%..2.76%); EDIR+PP Strong=0.016 vs DCNet(1 non-strong)=0.016 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** GME-2B scores only 25.7% (low64) -> 31.4% (high256) on E11 F09_count (n=35); test sample count for balanced 1..4 objects is small and lacks human count verification. *Khả thi:* E11 count subset (n=35) + EDIR count category exist; Codex visual judge can count visible objects cleanly.

### F10 — Fine-Grained Blindness ([Evidence Card](evidence_cards/F10.md))
- **Định nghĩa quan sát & đơn vị:** Model fails edits targeting small/fine visual details, scene text (OCR), logos, watermarks, or subtle texture/font changes. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 386/29748` (`N_kno/N_sp/N_unc = 731/0/49`), `prevalence = 17.07%`, `observed_burden = 16.08% [12.44%, 19.91%]` (`exp-incl = 21.82%`, `miss-upper = 21.82%`), `error_share = 21.89%` (Track 3: `NA`; Diag-120: `8.33%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 10.69%..22.74%); EDIR+PP Strong=0.159 vs DCNet(1 non-strong)=0.304 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Specialists miss >70% of E11 OCR/fine-detail queries (med 28.2%), and naive 336px/ROI crops without fine-tuning fail (+0.0pp/-9.1pp); GME high256 gallery tokens lift F10_ocr from 30.9% to 40.0%, still leaving 60% failure. *Khả thi:* EDIR E11 OCR subset (n=55) + J04 2x2 high256 cache on disk + Codex high-res (768px) visual check.

### F11 — Paraphrase Brittleness ([Evidence Card](evidence_cards/F11.md))
- **Định nghĩa quan sát & đơn vị:** Top-k retrieval rankings and AP@10 fluctuate sharply across semantically equivalent paraphrases of the same edit intent. *(Loại: `paraphrase_instability`, Đơn vị: `paraphrase_group`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 266/266` (`N_kno/N_sp/N_unc = 266/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `PP E12 (266 groups, 2,620 pairs): GME-2B group-mean pair flip=38.49%, pooled pair flip=39.43% (1033/2620 pairs), raw_AP@10 mean=18.27% / worst=11.65%; 16 spec group-any-flip=32.3%..92.1%`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Observed in GME-2B (38.49% group-mean pair flip) and 16/16 specialists | `17/17` models trên `pinpoint` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`high`):** GME-2B still exhibits 38.49% Top-1 pair flip rate (worst_AP10=0.1165) across PinPoint's 266 paraphrase groups, confirming MLLM 2B remains sensitive to surface phrasing. *Khả thi:* PinPoint 266 official paraphrase groups (2,620 pairs) already evaluated across all 16 specialists + GME-2B.

### F12 — Cross-Category Lock ([Evidence Card](evidence_cards/F12.md))
- **Định nghĩa quan sát & đơn vị:** When an instruction requires shifting to a different product/scene category (e.g., Complement/Explore), retrieved results remain trapped in the reference image's category. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 92/29748` (`N_kno/N_sp/N_unc = 778/0/2`), `prevalence = 4.38%`, `observed_burden = 4.38% [2.64%, 6.24%]` (`exp-incl = 4.58%`, `miss-upper = 4.58%`), `error_share = 5.96%` (Track 3: `NA`; Diag-120: `10.00%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 2.41%..7.00%); EDIR+PP Strong=0.066 vs DCNet(1 non-strong)=0.050 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On PinPoint Complement (n=70), most models stay <12% R@1 (top 22.9-25.7%); hard CLIP category routing destroys 31.7% of queries (424/1,337 zero-pos pools in E13). *Khả thi:* PinPoint test (1,337) + E13 category retention across all 17 models on disk.

### F13 — Pragmatic Intent Blindness ([Evidence Card](evidence_cards/F13.md))
- **Định nghĩa quan sát & đơn vị:** Model misses non-isomorphic pragmatic intent ('Complement', 'Explore', 'Context Fit') requiring contextual/functional compatibility rather than pixel modification. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 179/29748` (`N_kno/N_sp/N_unc = 757/0/23`), `prevalence = 9.14%`, `observed_burden = 9.14% [6.78%, 11.98%]` (`exp-incl = 12.23%`, `miss-upper = 12.23%`), `error_share = 12.45%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 5.77%..15.06%); EDIR+PP Strong=0.123 vs DCNet(1 non-strong)=0.222 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 1`.
- **Khoảng trống & Khả thi (`medium`):** No causal benchmark separates pragmatic-intent failure from general retrieval difficulty or annotation ambiguity; human pragmatic compatibility labels remain absent. *Khả thi:* PinPoint Context Fit (508), Complement (70), Explore (33) queries + Codex 6.1-sol-high visual audit on sampled cases.

### F14 — Same-Scene Lock ([Evidence Card](evidence_cards/F14.md))
- **Định nghĩa quan sát & đơn vị:** Models achieve very high Scene@1 (identifying the source scene) yet low Forced-Within-Scene R@1 (ranking the right target vs same-scene siblings). *(Loại: `training_contrast`, Đơn vị: `query_model_and_training_arm`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 999/1003` (`N_kno/N_sp/N_unc = 999/0/0`), `prevalence = 68.95%`, `observed_burden (Track 1 det) = 68.95% [67.24%, 70.49%]`, `error_share = 92.86%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.640 vs NonStrong=0.742 | `17/17` models trên `edir` | `unique_within_assessed = 28`.
- **Khoảng trống & Khả thi (`high`):** Models reach 94-98% Scene@1 on EDIR yet only 25-38% FWS_R@1; in J12 (27 runs), hard same-scene negative training clears strict query+seed CI gates on only 1/3 models (conesep +3.99pp) while sprc fails seed stability and clip4cir fails both. *Khả thi:* EDIR 1,003 test (958 scenes), 741 all-sibling caliper support, J12 27-run training harness all ready on disk.

### F15 — Large-Scale Retrieval Degradation ([Evidence Card](evidence_cards/F15.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval accuracy degrades substantially as gallery size scales (e.g., PinPoint 4.5k -> 109.6k corpus_full) and is lowest on rare-positive queries (1-2 official positives). *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1337/1337` (`N_kno/N_sp/N_unc = 1337/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `[Scaling A] 16 spec PP prefix-nested 1k->109.6k (n=450, noref): med R@1 87.52%->27.56% (ΔR@1 -62.00pp..-31.41pp, 16/16 drop; med ZeroPos@10 1.11%->29.78%; Null A exact hypergeometric gap ~0.00pp = combinatorial tail dilution); GME-2B 2-point scaling 8.6k->109.6k (n=1337, separate protocol, no Null A/B): noref mAP@10 35.14%->22.49% (-12.65pp), noref R@1 52.36%->36.87% (-15.48pp), raw R@1 30.89%->24.46% (-6.43pp); [Rarity B, fixed 109.6k observational] 16 spec E03 R@1_raw: known_pos_1_2=0.00%..13.79% (clip4cir..tme) vs known_pos_gt5=1.95%..32.27% (clvcnet=1.95%, dcnet=2.29%..conesep=32.27%); GME-2B 109.6k rarity (n=203 vs 874): raw R@1 5.91% vs 30.09%, noref R@1 13.79% vs 44.05%, noref mAP@10 15.40% vs 25.03% (under noref mAP@10, 16/17 models lower on 1-2 pos; confounded by 8.5x positive multiplicity, raw RefCopy@1, category mix & incomplete qrels)`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Gallery scaling: 16/16 spec drop 1k->109.6k noref (tracks Null A tail dilution) + GME-2B drops 8.6k->109.6k noref (2-point protocol); Rarity separated (16/16 spec R@1_raw; multi-positive & incomplete-qrel confounds) | `17/17` models trên `pinpoint` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`high`):** Gallery-size scaling (within-query): 16 specialists on PinPoint prefix-nested 1k->109.6k noref drop median R@1 87.52%->27.56% (matching exact hypergeometric Null A tail dilution, gap ~0.00pp), and GME-2B drops 8.6k->109.6k noref mAP@10 35.14%->22.49% (-12.65pp, noref R@1 52.36%->36.87%). Separately, fixed-109.6k known-positive rarity (1-2 pos vs >5 pos) shows 16 spec R@1_raw 0.00%-13.79% vs 1.95%-32.27% (GME-2B 5.91% vs 30.09%), though this observational gap is confounded by 8.5x positive multiplicity, raw RefCopy@1, category mix, and incomplete qrels. *Khả thi:* Full 109,598 PinPoint corpus & predictions for all 17 models already computed on disk.

### F16 — Embedding Hubness ([Evidence Card](evidence_cards/F16.md))
- **Định nghĩa quan sát & đơn vị:** A small subset of gallery images repeatedly appear as false-positive nearest neighbors across many unrelated queries in dense embedding spaces. *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `GME-2B strict non-transductive CSLS k=10 ΔR@1 (no FIQ): EDIR -0.90pp (p=0.3408), PP raw -1.65pp (p=0.1860), PP noref -0.97pp (p=0.4652) (ΔmAP@10 -0.70pp, p=0.1336); spec EDIR (strictly_disjoint_train_corpus, n=16, no CIs): ΔR@1 med +0.05pp / mean -0.11pp (8/16 >0), fixed_dev_hub↓ 16/16; spec PP raw (strictly_disjoint_train_corpus, n=16, raw only, no CIs): ΔR@1 med +0.49pp / mean +0.80pp (12/16 >0), ΔmAP@10 med +0.26pp (13/16 >0), fixed_dev_hub↓ 16/16; spec FIQ (transductive_val_gallery, strict_nontransductive=False, n=16, 2 per-cat ckpt, no GME, no CIs): ΔR@10 med +0.34pp (14/16 >0), ΔR@1 med +0.48pp (12/16 >0), ΔmAP@10 med +0.40pp (15/16 >0), Gini↓ 16/16 & fixed_dev_hub↓ 16/16`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Protocol-split (no single pooled X/17 affected count: CSLS gain != hubness incidence & specialist deltas lack p-values): GME-2B shows non-sig ΔR@1 drops on EDIR/PP (FIQ untested); specialists: EDIR (8/16 ΔR@1>0); PP raw (12/16 ΔR@1>0, 13/16 ΔmAP@10>0; noref untested); FIQ transductive_val_gallery (14/16 ΔR@10>0, 16/16 Gini↓) | `NA/17` models trên `edir,pinpoint,fashioniq` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`high`):** Non-transductive CSLS k=10 effects vary sharply by dataset and protocol (and CSLS gain is an intervention response, not direct hubness incidence): strict non-transductive EDIR is mixed/null (16 spec med ΔR@1 +0.05pp, 8/16 >0, no CIs; GME-2B -0.90pp, p=0.3408); strict non-transductive PinPoint shows modest specialist raw gains (12/16 ΔR@1 >0, med +0.49pp; 13/16 ΔmAP@10 >0; noref untested) vs non-significant GME-2B drops (-1.65pp raw R@1 p=0.1860; -0.97pp noref R@1 p=0.4652; -0.70pp noref mAP@10 p=0.1336); FashionIQ under transductive_val_gallery (strict_nontransductive=false, GME-2B untested) yields 14/16 spec ΔR@10 >0 (med +0.34pp) and 16/16 Gini reduction. *Khả thi:* Full gallery embeddings/predictions + non-transductive CSLS evaluator ready on CPU/GPU.

### F17 — Uncertainty Blindness ([Evidence Card](evidence_cards/F17.md))
- **Định nghĩa quan sát & đơn vị:** Raw similarity scores or top-1/top-2 score margins poorly separate correct retrievals from wrong guesses or absent-target queries. *(Loại: `calibration_uncertainty`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `GME-2B dev-calibrated logreg (protocol-matched): EDIR AUROC=0.6944 / FAR@TPR80=61.85%; PP raw AUROC=0.6598 / FAR@TPR80=58.91%; PP noref AUROC=0.6367 / FAR@TPR80=62.09%; 16 spec margin-AUROC: EDIR 0.4955..0.6995, PP 0.4019..0.5243`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** 17/17 models have calibration AUROC < 0.75 with FAR@TPR80 ~58.9%-62.1% | `17/17` models trên `edir,pinpoint` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`medium`):** Dev-calibrated logistic detector on similarity/margin achieves only AUROC 0.637-0.694 with 58.9%-62.1% FAR@TPR80 across EDIR/PP; absent-target Part B on EDIR/FIQ lacks human verification. *Khả thi:* Full score/margin banks (EDIR/PP/FIQ) + F17 detector pipeline + Codex AI-diagnostic pool relevance checks ready.

### F18 — Negative Transfer & Domain Disparity ([Evidence Card](evidence_cards/F18.md))
- **Định nghĩa quan sát & đơn vị:** Multi-domain training trade-off or performance disparity across domains/subgroups (e.g. PinPoint domains or skin-tone/category buckets). *(Loại: `domain_transfer`, Đơn vị: `training_contrast`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 351/351` (`N_kno/N_sp/N_unc = 351/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `PP 109.6k J13 (36 runs, clip4cir, conesep, sprc): Domain A (Women's Fashion, n=299, g=54) mixed-singleA=+0.09..+0.18pp; Domain B (Men's Fashion, n=52, g=10) mixed-singleB=+1.04..+9.21pp (Per-domain exposure matched (3,840 A and 3,840 B), NOT total compute matched (mixed takes 240 steps vs single 120).)`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Tested on clip4cir, conesep, sprc (0 neg>1pp on A, 0 neg>1pp on B); wide CI on small Domain B (g=10) & far domains untested | `0/3` models trên `pinpoint` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`medium`):** J13 (36 runs on PP 109.6k Women g=54 vs Men g=10) found positive transfer (+1.04..+9.21pp) rather than negative transfer, but Men's Fashion has only 10 ref groups (wide CIs) and far/demographic domains remain untested. *Khả thi:* PinPoint 109.6k multi-domain split + J13 E16 PCGrad/mixed training harness on disk.

### F19 — Annotation Noise & False Negative ([Evidence Card](evidence_cards/F19.md))
- **Định nghĩa quan sát & đơn vị:** Benchmark ground-truth targets appear invalid/ambiguous OR non-target gallery candidates clearly satisfy the instruction (false negatives in qrels). *(Loại: `dataset_annotation`, Đơn vị: `query`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 180/8356` (`N_kno/N_sp/N_unc = 151/0/29`), `prevalence = 61.75%`, `observed_burden = 51.75% [46.72%, 56.51%]` (`exp-incl = 63.31%`, `miss-upper = 63.31%`), `error_share = 70.44%` (Track 3: `NA`; Diag-120: `63.33%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 49.59%..52.98%); EDIR+PP Strong=0.500 vs DCNet(1 non-strong)=0.583 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`medium`):** NTC papers test simulated label flips (20-80%) rather than auditing natural benchmark FN/ambiguity rates in EDIR/FIQ/PP; 822 blind items still have 0 human labels (though Codex AI audit now quantifies pool-level ambiguity/FN rate). *Khả thi:* 51 locked candidate banks + 300-query Codex 6.1-sol-high pool audit ready on disk; human blind pack v3 (822 items) staged.

### F20 — Open-Ended Difference ([Evidence Card](evidence_cards/F20.md))
- **Định nghĩa quan sát & đơn vị:** When an edit asks for an open-ended difference ('another color', 'different X') without naming a specific target value, candidates keep the reference state. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 91/29748` (`N_kno/N_sp/N_unc = 774/0/6`), `prevalence = 4.37%`, `observed_burden = 4.37% [2.00%, 6.94%]` (`exp-incl = 5.04%`, `miss-upper = 5.04%`), `error_share = 5.95%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 2.32%..7.05%); EDIR+PP Strong=0.046 vs DCNet(1 non-strong)=0.053 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On EDIR E06 open-ended color changes (n=105), GME-2B drops -17.14pp from explicit (68.57%) to open ('another color', 51.43%); 16 specialists perform worse than random guessing (-10.71pp in v3). *Khả thi:* EDIR E06 (105 queries) + J08 open_different_B (44 episodes) + Codex visual assessment ready.

### F21 — Photo-Presentation Gravity ([Evidence Card](evidence_cards/F21.md))
- **Định nghĩa quan sát & đơn vị:** Candidates match the photo presentation format of I_ref (e.g., folded, mannequin, flat-lay) instead of valid targets in a different format (e.g., worn on model). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 360/29748` (`N_kno/N_sp/N_unc = 763/0/17`), `prevalence = 16.35%`, `observed_burden = 16.03% [12.18%, 20.12%]` (`exp-incl = 17.93%`, `miss-upper = 17.93%`), `error_share = 21.82%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 5/5 >1% (5/5 >0, range 8.99%..22.94%); EDIR+PP Strong=0.186 vs DCNet(1 non-strong)=0.255 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`low`):** In v4, F21 remained weakened/blocked because FashionIQ lacks SKU ground-truth IDs and e10_f21_v2 (n=75) relied on CLIP similarity >=0.76 proxy; Codex visual check now directly flags presentation gravity where observable. *Khả thi:* FashionIQ val images exist, and Codex can inspect presentation differences visually on sampled pools.

### F22 — Co-Occurring Object Leakage ([Evidence Card](evidence_cards/F22.md))
- **Định nghĩa quan sát & đơn vị:** Secondary or co-occurring objects/garments present in I_ref (e.g., paired skirt/background prop) hijack retrieval instead of the target subject. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 557/29748` (`N_kno/N_sp/N_unc = 774/0/6`), `prevalence = 0.90%`, `observed_burden = 0.90% [0.00%, 1.93%]` (`exp-incl = 1.55%`, `miss-upper = 1.55%`), `error_share = 1.22%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 3/5 >1% (5/5 >0, range 0.51%..1.80%); EDIR+PP Strong=0.013 vs DCNet(1 non-strong)=0.034 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** In v4, ROI masking on FIQ (n=120) failed to consistently beat sham controls (weakened); true frequency of co-occurring object hijack in natural failures remained unmeasured until AI visual inspection. *Khả thi:* FIQ E10 (120 episodes) + Codex visual identification of secondary-object hijack on sampled pools.

### F23 — Gaze Direction Blindness ([Evidence Card](evidence_cards/F23.md))
- **Định nghĩa quan sát & đơn vị:** Candidates fail requested changes to eye-gaze direction or head orientation ('look left', 'look toward camera'). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 0/29748` (`N_kno/N_sp/N_unc = 780/0/0`), `prevalence = 0.00%`, `observed_burden = 0.00% [0.00%, 2.12%]` (`exp-incl = 0.00%`, `miss-upper = 0.00%`), `error_share = 0.00%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 0/5 >1% (0/5 >0, range 0.00%..0.00%); EDIR+PP Strong=0.000 vs DCNet(1 non-strong)=0.000 | `0/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`low`):** EDIR contains only n=5 strict gaze test queries (0/5 R@1 on GME), leaving statistical power severely limited. *Khả thi:* Only 5 strict test queries in EDIR + sampled gaze candidates judged by Codex.

### F24 — Limb Pose Blindness ([Evidence Card](evidence_cards/F24.md))
- **Định nghĩa quan sát & đơn vị:** Candidates fail requested limb pose, hand gesture, or body posture changes of humans/animals. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 5/29748` (`N_kno/N_sp/N_unc = 780/0/0`), `prevalence = 0.51%`, `observed_burden = 0.51% [0.00%, 1.52%]` (`exp-incl = 0.51%`, `miss-upper = 0.51%`), `error_share = 0.69%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 0/5 >1% (5/5 >0, range 0.51%..0.76%); EDIR+PP Strong=0.008 vs DCNet(1 non-strong)=0.008 | `5/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** True limb-pose failure rate across CIR models remains undetermined without visual verification of pose edits. *Khả thi:* EDIR pose/action categories + Codex 6.1-sol-high visual validation filtering regex FPs.

### F25 — Homophone Hijack ([Evidence Card](evidence_cards/F25.md))
- **Định nghĩa quan sát & đơn vị:** Homophone or spelling errors ('sea through' vs 'see-through') pull candidates toward the literal homophone meaning, causing larger drops than length-matched typos. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 30/29748` (`N_kno/N_sp/N_unc = 780/0/0`), `prevalence = 0.46%`, `observed_burden = 0.46% [0.00%, 0.93%]` (`exp-incl = 0.46%`, `miss-upper = 0.46%`), `error_share = 0.62%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 0/5 >1% (4/5 >0, range 0.00%..0.86%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.009 | `4/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Both 14 specialists and GME-2B (n=118 true homophones at matched 13.70 tokens) suffer 2.25-2.55x larger score drop on homophones (-0.0256) than length-matched typos (-0.0100). *Khả thi:* E12 F25 verified token-matched cohort (n=165: 118 true + 47 near) already built & scored on 15 models.

### F26 — Gender-Identity Drop ([Evidence Card](evidence_cards/F26.md))
- **Định nghĩa quan sát & đơn vị:** Candidates drop or flip apparent gender/demographic category under style/attribute edits inconsistently with the instruction or reference. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 378/29748` (`N_kno/N_sp/N_unc = 775/0/5`), `prevalence = 0.95%`, `observed_burden = 0.84% [0.13%, 1.71%]` (`exp-incl = 1.47%`, `miss-upper = 1.47%`), `error_share = 1.14%` (Track 3: `NA`; Diag-120: `0.00%`).
- **Độ dai dẳng & Độ rộng:** Strong T2 cohort: 1/5 >1% (4/5 >0, range 0.00%..1.77%); EDIR+PP Strong=0.007 vs DCNet(1 non-strong)=0.023 | `4/5` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 3`.
- **Khoảng trống & Khả thi (`medium`):** PinPoint F26 (n=88 episodes / 32 refs) relies on l1_interest Men's vs Women's Fashion proxy and awaits human semantic verification (4-state). *Khả thi:* PinPoint 88-episode bank (352 slots) + Codex visual gender-consistency audit on sampled queries.

### F27 — Visual Edit-Distance Cliff ([Evidence Card](evidence_cards/F27.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval accuracy drops monotonically as visual distance between I_ref and target increases (controlled for scene density and category; correlational observation). *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1003/1003` (`N_kno/N_sp/N_unc = 1003/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `EDIR E01 density+category-controlled partial Spearman r=+0.1601..+0.3968 (raw r=+0.1726..+0.4423) across 16 specialists (CORRELATIONAL_ONLY)`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** 16/16 specialists show positive partial Spearman rank-distance correlation (CORRELATIONAL_ONLY; not causal) | `16/16` models trên `edir` | `unique_within_assessed = NA`.
- **Khoảng trống & Khả thi (`high`):** EDIR E01 partial Spearman (controlling scene density & category) shows monotonic drop (+0.1601..+0.3968 across all 16 specialists), flagged CORRELATIONAL_ONLY. *Khả thi:* Full EDIR/PP/FIQ embeddings and E01 density-controlled pipeline ready on disk.

### F28 — BLIP-2 Blind Spot ([Evidence Card](evidence_cards/F28.md))
- **Định nghĩa quan sát & đơn vị:** BLIP-2-based CIR models systematically miss queries (e.g., fine detail or reversed direction) that simpler CLIP-based models solve correctly, alongside late-layer Q-Former edit-tag separability decline (observational). *(Loại: `architecture_comparative`, Đơn vị: `query_model_cross_family`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 9.39%`, `observed_burden (Track 1 det) = 9.39% [8.17%, 10.50%]`, `error_share = 12.87%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.089 vs NonStrong=0.100 | `10/10` models trên `edir,pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** J06/J07 show Q-Former edit-tag linear separability drops L5->L11 (10/12 BH-FDR pairs, observational), yet Top-4 norm masking vs sham yielded 0/25 BH-FDR hits, and vis_zero also affects CLIP4Cir; causal Q-Former bottleneck remains open. *Khả thi:* Full J06 Q-Former hooks, J07 feature banks (npz), and cross-family CLIP vs BLIP-2 predictions on disk.

### F29 — Pure Fusion Failure ([Evidence Card](evidence_cards/F29.md))
- **Định nghĩa quan sát & đơn vị:** Native multimodal fusion ranks lower than simple late score addition (score_add_dev) overall, or fails (F-) even when both single-modality image (I+) and single-modality text (T+) succeed (F- | I+&T+). *(Loại: `fusion_comparison`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 35.46%`, `observed_burden (Track 1 det) = 35.43% [34.41%, 36.56%]`, `error_share = 44.20%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.332 vs NonStrong=0.384 | `17/17` models trên `edir,fashioniq_v2_450,pinpoint` | `unique_within_assessed = 28`.
- **Khoảng trống & Khả thi (`high`):** On EDIR, 13/16 specialists (11/16 Holm-sig) lose to simple late score_add_dev by up to -18.94pp despite R@50>=98.9%, and conditional F-|I+&T+ occurs at 10-12% (specialists) and still >0 in GME-2B (1.62% EDIR / 1.02% PP). *Khả thi:* Complete E05 unimodal decomposition + J05 shortlist-k50 banks across all 17 models on all 3 datasets.

Chi tiết đầy đủ URL đã mở/đọc và rubric khả thi xem tại [related_work_matrix.md](related_work_matrix.md).

## 6. Giới hạn còn lại & Bước tiếp theo
- Vòng này chỉ đo hiện tượng và đồng xuất hiện quan sát được; không có can thiệp nhân quả mới và không kết luận mục nào nên chọn — quyết định chọn failure nghiên cứu thuộc về người dùng.
- `validated_labels_v3.json` của người chấm vẫn vắng mặt (`0/4,688` slots); nhãn `ai_codex_6_1_sol_high` chỉ là bằng chứng chẩn đoán AI.
- Sampling CI ở Track 2 chưa bao gồm sai số hệ thống của AI judge; độ nhạy strict vs inclusive được báo cáo đầy đủ tại [tables/sensitivity_and_bounds.csv](tables/sensitivity_and_bounds.csv).
- Trên FashionIQ, GME-2B thiếu file top-50 đầy đủ cho 6,016 queries (chỉ có summary và E08 bank 88 dòng), và 16 specialist dùng 3 protocol gallery khác nhau nên không gộp mù.

## 7. Lệnh tái tính xác định (Zero-AI, Zero-GPU)
```bash
workbench/envs/ctl312h/bin/python -m workbench.failure_impact_ranking.recompute
```
