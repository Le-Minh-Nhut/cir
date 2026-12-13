# BÁO CÁO ĐO ĐẠC VÀ XẾP HẠNG ẢNH HƯỞNG ĐẦY ĐỦ 29 FAILURE CIR (`F01–F29`)

- **Run ID:** `20261209_failure_impact_ranking`
- **Phạm vi dữ liệu & mô hình:** EDIR (`1,003` test / `28,645` gallery), PinPoint (`1,337` test / `109,598` corpus_full), FashionIQ (`6,016` val / `15,415` gallery); `16` specialist CIR + `GME-Qwen2-VL-2B` (`17` models thuộc `5` họ kiến trúc).
- **Strong Cohort (khóa trước khi xếp hạng):** `clip4cir, conesep, mtst_ptha, qure, sprc, tme, v07_gme_2b` *(chỉ gọi là mạnh trong cohort hiện tại, không gọi là SOTA toàn ngành)*.
- **Nguồn nhãn AI chẩn đoán:** `label_source=ai_codex_6_1_sol_high`, `human_verified=false`. Toàn bộ verdict khoa học `v1–v4` và ranh giới thiếu `validated_labels_v3.json` được giữ nguyên tuyệt đối.

## 1. Cấu hình & Chứng cứ kiểm định Codex 6.1-sol-high
- **Model / Reasoning yêu cầu:** `codex 6.1-sol-high` (`model_slug=gpt-6.1-sol`, `reasoning_effort=high`)
- **CLI runner:** `codex-cli 0.175.0`
- **Command template (đã khử secrets):** `codex exec -m gpt-6.1-sol -c model_reasoning_effort="high" -s read-only --ephemeral --skip-git-repo-check -C <empty_sandbox> --output-schema <schema.json> --json -o <out.json> -i <ref.jpg> [-i <c_k.jpg> ...] -`
- **Actual model ID quan sát được:** `None` — *requested_config_verified_only_served_model_not_reported_by_cli*
- **Thống kê lượt chấm:** Tổng `300/300` query, đồng thuận Pass A↔B relevance = `0.9068` (Cohen's κ = `0.8466`), số lượt trọng tài Pass C = `224`.

## 2. Thiết kế lấy mẫu & Tách bạch 3 Track so sánh
- **Mẫu xác suất đại diện (`n=180`):** Phân tầng cân bằng EDIR (`60`), PinPoint (`60`), FashionIQ (`60`), bao gồm cả ca đúng và ca sai; ước lượng toàn tập dùng Horvitz-Thompson ($w_i = N_h/n_h$) với stratified cluster bootstrap 95% CI (`B=2,000`).
- **Mẫu chẩn đoán tập trung (`n=120`):** Tách biệt hoàn toàn (`overlap=0`), chọn các ca bất đồng giữa họ kiến trúc, đích hiếm và ứng viên failure ít phủ. **Tuyệt đối không gộp mẫu này vào tỷ lệ toàn tập.**
- **3 Track xếp hạng:** (1) `Track 1` đo trên toàn tập từ output tất định (`F02, F03, F14, F28, F29`), (2) `Track 2` đo qua AI chẩn đoán trọng số HT macro `1/3` mỗi dataset với cohort đồng nhất `Hit@1_raw` trên EDIR/PinPoint (`sprc, conesep, qure, clip4cir, v07_gme_2b`) và FashionIQ (`sprc, qure, clip4cir`) cho `19` model-retrieval failures ở đơn vị nguyên tử `(query, model, failure)` slot (`top1_id_noref` riêng cho `pinpoint_corpus_full_noref`, không bao giờ mượn nhãn raw), đồng thời tách riêng `F19` thành `T2-Annotation-Audit` mức query (kèm nhánh `insufficient_visual_evidence`); (3) `Track 3` đo các đơn vị chuyên biệt (`F05, F06, F07, F11, F15, F16, F17, F18, F27`). **Lưu ý missingness:** Track 2 đếm theo từng `(query, model, F_id)` slot gồm `N_known`, `N_not_flagged_sparse` (bỏ sót không gắn cờ dưới prompt thưa, tính là chưa biết thay vì 0), và `N_uncertain`; báo cáo cả `strict`, `explicit_inclusive` (`present + uncertain`), và Manski `miss_upper` (`present + uncertain + sparse`) vào identification band; khi `observed_burden=0` dùng cận trên Clopper-Pearson (Kish `n_eff`).

## 3. Bảng tổng hợp ĐẦY ĐỦ 29 Failure (`F01–F29`)

| F_id | Tên | Track & Rank/Status | v4 Status | Phổ biến | Observed Burden [95% CI] | % Ca sai | Cohort mạnh | Độ rộng (M / DS) | Khả thi | Nguồn nhãn |
|---|---|---|---|---:|---|---:|---|---|---|---|
| [`F01`](evidence_cards/F01.md) | Negation Inversion | `T2-Model#5 (samp 3-11; ident 1-19; exp-incl #6)` | `confirmed_in_scope` | 4.45% | **4.24%** [2.57%, 6.07%] | 5.78% | Cohort miss-with-failure slots = 38/40 (miss=569, sparse_unverified=522/780 slots) | 17/17 (edir_rep60,fashioniq_rep60,pinpoint,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F02`](evidence_cards/F02.md) | Reference-Copy | `T1-PP-raw-only (PP#1, EDIR=NA_noref)` | `confirmed_in_scope` | 41.29% | **41.01%** [38.02%, 44.12%] | 48.80% | Strong=0.343 vs NonStrong=0.426 | 17/17 (edir_rep60,fashioniq,fashioniq_rep60,pinpoint,pinpoint_rep60) | `high` | `deterministic_benchmark_output` |
| [`F03`](evidence_cards/F03.md) | Modality Imbalance | `T1-Common#2 (band 2; EDIR#3, PP#3)` | `confirmed_in_scope` | 20.03% | **19.57%** [18.47%, 20.78%] | 25.05% | Strong=0.170 vs NonStrong=0.215 | 17/17 (edir,edir_rep60,fashioniq_rep60,fashioniq_v2_450,pinpoint,pinpoint_rep60) | `high` | `deterministic_benchmark_output` |
| [`F04`](evidence_cards/F04.md) | Multi-Constraint Interference | `T2-Model#2 (samp 1-2; ident 1-19; exp-incl #1)` | `qualified` | 21.18% | **18.28%** [14.71%, 21.98%] | 24.89% | Cohort miss-with-failure slots = 134/158 (miss=569, sparse_unverified=373/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F05`](evidence_cards/F05.md) | Attribute Misbinding | `T2-Model#15 (samp 11-19; ident 1-19; exp-incl #13)` | `confirmed_in_scope` | 0.49% | **0.18%** [0.00%, 0.54%] | 0.25% | Cohort miss-with-failure slots = 1/4 (miss=569, sparse_unverified=557/780 slots) | 1/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F06`](evidence_cards/F06.md) | Caption Primacy Bias | `T2-Model#12 (samp 8-19; ident 1-19; exp-incl #12)` | `qualified` | 1.05% | **0.74%** [0.11%, 1.58%] | 1.01% | Cohort miss-with-failure slots = 6/8 (miss=569, sparse_unverified=553/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F07`](evidence_cards/F07.md) | Pseudo-Relative Reasoning | `T2-Model#4 (samp 3-8; ident 1-19; exp-incl #4)` | `confirmed_in_scope` | 7.23% | **6.88%** [4.41%, 9.36%] | 9.36% | Cohort miss-with-failure slots = 45/48 (miss=569, sparse_unverified=503/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F08`](evidence_cards/F08.md) | Geometric Blindness | `T2-Model#7 (samp 3-15; ident 1-19; exp-incl #7)` | `confirmed_in_scope` | 3.34% | **3.34%** [1.73%, 5.19%] | 4.55% | Cohort miss-with-failure slots = 32/32 (miss=569, sparse_unverified=519/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F09`](evidence_cards/F09.md) | Cardinality Blindness | `T2-Model#10 (samp 5-18; ident 1-19; exp-incl #11)` | `qualified` | 2.14% | **2.14%** [0.60%, 3.86%] | 2.91% | Cohort miss-with-failure slots = 13/13 (miss=569, sparse_unverified=554/780 slots) | 5/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F10`](evidence_cards/F10.md) | Fine-Grained Blindness | `T2-Model#9 (samp 5-16; ident 1-19; exp-incl #5)` | `confirmed_in_scope` | 3.30% | **2.51%** [0.99%, 4.25%] | 3.42% | Cohort miss-with-failure slots = 22/29 (miss=569, sparse_unverified=519/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F11`](evidence_cards/F11.md) | Paraphrase Brittleness | `not_comparable_unit (266 paraphrase groups / 2,620 pairs)` | `confirmed_in_scope` | NA | **NA** NA | NA | Persists strongly in GME-2B and 16 specialists | 17/17 (pinpoint) | `high` | `v4_j03_and_v2_e12` |
| [`F12`](evidence_cards/F12.md) | Cross-Category Lock | `T2-Model#6 (samp 3-11; ident 1-19; exp-incl #8)` | `confirmed_in_scope` | 4.16% | **4.16%** [2.47%, 6.02%] | 5.67% | Cohort miss-with-failure slots = 36/36 (miss=569, sparse_unverified=532/780 slots) | 17/17 (edir_rep60,fashioniq_rep60,pinpoint,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F13`](evidence_cards/F13.md) | Pragmatic Intent Blindness | `T2-Model#8 (samp 4-16; ident 1-19; exp-incl #9)` | `undetermined` | 2.96% | **2.96%** [1.45%, 4.53%] | 4.02% | Cohort miss-with-failure slots = 26/26 (miss=569, sparse_unverified=534/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F14`](evidence_cards/F14.md) | Same-Scene Lock | `T1-EDIR-only (EDIR#1, PP=NA)` | `qualified` | 68.95% | **68.95%** [67.24%, 70.49%] | 92.86% | Strong=0.640 vs NonStrong=0.742 | 17/17 (edir) | `high` | `deterministic_benchmark_output` |
| [`F15`](evidence_cards/F15.md) | Large-Scale Retrieval Degradation | `not_comparable_unit (corpus scaling & rarity 109.6k)` | `confirmed_in_scope` | NA | **NA** NA | NA | All 17 models degrade at 109.6k & 1-2 pos rarity | 17/17 (pinpoint) | `high` | `v4_j02_e03_and_j15` |
| [`F16`](evidence_cards/F16.md) | Embedding Hubness | `not_comparable_unit (corpus hubness & CSLS k=10)` | `confirmed_in_scope` | NA | **NA** NA | NA | Specialists FIQ dense hubs; GME hurt slightly by CSLS | 14/17 (edir,pinpoint,fashioniq) | `high` | `v4_j02_and_f16_csls` |
| [`F17`](evidence_cards/F17.md) | Uncertainty Blindness | `not_comparable_unit (AUROC & FAR@TPR80 calibration)` | `qualified` | NA | **NA** NA | NA | Margin/score calibration remains weak across strong models | 17/17 (edir,pinpoint,fashioniq) | `medium` | `v4_f17_detector_and_e15` |
| [`F18`](evidence_cards/F18.md) | Negative Transfer & Domain Disparity | `not_comparable_unit (36-run 2-domain training contrast)` | `qualified_domain_pair_tested` | NA | **NA** NA | NA | Tested on clip4cir, conesep, sprc; far domains untested | 0/3 (pinpoint) | `medium` | `v4_j13_e16_aggregate` |
| [`F19`](evidence_cards/F19.md) | Annotation Noise & False Negative | `T2-Annotation-Audit (query-level; not ranked with model failures)` | `undetermined` | 62.71% | **52.14%** [46.85%, 56.98%] | 70.97% | Cohort miss-with-failure slots = 397/482 (miss=569, sparse_unverified=0/180 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F20`](evidence_cards/F20.md) | Open-Ended Difference | `T2-Model#11 (samp 5-19; ident 1-19; exp-incl #10)` | `confirmed_in_scope` | 1.84% | **1.84%** [0.23%, 3.70%] | 2.50% | Cohort miss-with-failure slots = 12/12 (miss=569, sparse_unverified=551/780 slots) | 6/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F21`](evidence_cards/F21.md) | Photo-Presentation Gravity | `insufficient_evidence_zero_strict (sparse=569/780 slots; ident 1-19)` | `weakened` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | 1/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `low` | `ai_codex_6_1_sol_high` |
| [`F22`](evidence_cards/F22.md) | Co-Occurring Object Leakage | `insufficient_evidence_zero_strict (sparse=569/780 slots; ident 1-19)` | `weakened` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | 0/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F23`](evidence_cards/F23.md) | Gaze Direction Blindness | `insufficient_evidence_zero_strict (sparse=569/780 slots; ident 1-19)` | `weakened` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | 0/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `low` | `ai_codex_6_1_sol_high` |
| [`F24`](evidence_cards/F24.md) | Limb Pose Blindness | `insufficient_evidence_zero_strict (sparse=569/780 slots; ident 1-19)` | `undetermined` | 0.00% | **0.00%** [0.00%, 2.12%] | 0.00% | Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | 0/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F25`](evidence_cards/F25.md) | Homophone Hijack | `T2-Model#13 (samp 10-19; ident 1-19; exp-incl #15)` | `confirmed_in_scope` | 0.46% | **0.46%** [0.00%, 0.93%] | 0.62% | Cohort miss-with-failure slots = 4/4 (miss=569, sparse_unverified=565/780 slots) | 4/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `high` | `ai_codex_6_1_sol_high` |
| [`F26`](evidence_cards/F26.md) | Gender-Identity Drop | `T2-Model#14 (samp 10-19; ident 1-19; exp-incl #14)` | `qualified` | 0.25% | **0.25%** [0.00%, 0.61%] | 0.34% | Cohort miss-with-failure slots = 2/2 (miss=569, sparse_unverified=565/780 slots) | 3/6 (edir_rep60,fashioniq_rep60,pinpoint_rep60) | `medium` | `ai_codex_6_1_sol_high` |
| [`F27`](evidence_cards/F27.md) | Visual Edit-Distance Cliff | `not_comparable_unit (partial Spearman edit-distance)` | `confirmed_in_scope` | NA | **NA** NA | NA | Monotonic distance cliff across all 16 specialists (CORRELATIONAL_ONLY) | 16/16 (edir) | `high` | `v4_j02_e01_density_controlled` |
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

| F_id | T1 Macro DS×Fam | T1 Equal-Model | T1 Strong-Only | T2 AI Stable-Only | T2 AI Strict | T2 AI Exp-Incl | T2 AI Miss-Upper | T2 AI Pop-Wt | T2 AI PP-NoRef | T2 AI FIQ-H10 | Rank (Strict / Ident / Miss-UB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `F01` | 3.80% | 3.82% | 3.70% | 3.79% | 4.24% | 5.16% | 73.35% | 2.11% | 3.57% | 4.05% | `#5 / 1-19 / #16` |
| `F02` | 41.01% | 39.17% | 34.31% | 19.13% | 19.93% | 21.63% | 73.47% | 19.43% | 6.44% | 18.84% | `#1 / 1-19 / #1` |
| `F03` | 19.57% | 19.66% | 16.99% | 4.42% | 7.15% | 10.14% | 73.47% | 3.12% | 6.78% | 7.15% | `#3 / 1-19 / #2` |
| `F04` | NA | NA | NA | 15.69% | 18.28% | 26.19% | 73.23% | 21.85% | 16.79% | 15.34% | `#2 / 1-19 / #18` |
| `F05` | NA | NA | NA | 0.00% | 0.18% | 1.70% | 73.47% | 0.39% | 0.18% | 0.00% | `#15 / 1-19 / #3` |
| `F06` | NA | NA | NA | 0.55% | 0.74% | 2.12% | 73.47% | 0.65% | 0.29% | 0.55% | `#12 / 1-19 / #4` |
| `F07` | NA | NA | NA | 5.39% | 6.88% | 9.85% | 73.47% | 10.46% | 6.19% | 5.80% | `#4 / 1-19 / #5` |
| `F08` | NA | NA | NA | 1.92% | 3.34% | 5.11% | 73.24% | 1.25% | 3.22% | 3.34% | `#7 / 1-19 / #17` |
| `F09` | NA | NA | NA | 1.96% | 2.14% | 2.42% | 73.47% | 3.84% | 2.14% | 1.96% | `#10 / 1-19 / #6` |
| `F10` | NA | NA | NA | 1.54% | 2.51% | 5.34% | 73.13% | 1.39% | 2.17% | 2.51% | `#9 / 1-19 / #19` |
| `F12` | 7.06% | 6.91% | 6.92% | 4.16% | 4.16% | 4.29% | 73.47% | 1.90% | 1.92% | 4.16% | `#6 / 1-19 / #7` |
| `F13` | NA | NA | NA | 1.41% | 2.96% | 4.03% | 73.47% | 1.42% | 2.02% | 2.96% | `#8 / 1-19 / #8` |
| `F14` | 68.95% | 69.96% | 63.97% | NA | NA | NA | NA | NA | NA | NA | `#NA / NA / #NA` |
| `F19` | NA | NA | NA | 46.26% | 52.14% | 63.93% | 63.93% | 56.22% | 50.24% | 47.89% | `#Audit / Audit / #Audit` |
| `F20` | NA | NA | NA | 1.72% | 1.84% | 2.50% | 73.47% | 2.75% | 1.84% | 1.47% | `#11 / 1-19 / #9` |
| `F21` | NA | NA | NA | 0.00% | 0.00% | 0.00% | 73.47% | 0.00% | 0.00% | 0.00% | `#16 / 1-19 / #10` |
| `F22` | NA | NA | NA | 0.00% | 0.00% | 0.00% | 73.47% | 0.00% | 0.00% | 0.00% | `#17 / 1-19 / #11` |
| `F23` | NA | NA | NA | 0.00% | 0.00% | 0.00% | 73.47% | 0.00% | 0.00% | 0.00% | `#18 / 1-19 / #12` |
| `F24` | NA | NA | NA | 0.00% | 0.00% | 0.00% | 73.47% | 0.00% | 0.00% | 0.00% | `#19 / 1-19 / #13` |
| `F25` | NA | NA | NA | 0.00% | 0.46% | 0.46% | 73.47% | 0.22% | 0.46% | 0.46% | `#13 / 1-19 / #14` |
| `F26` | NA | NA | NA | 0.25% | 0.25% | 0.61% | 73.47% | 0.12% | 0.25% | 0.25% | `#14 / 1-19 / #15` |
| `F28` | 9.39% | 9.46% | 8.93% | NA | NA | NA | NA | NA | NA | NA | `#NA / NA / #NA` |
| `F29` | 35.43% | 36.25% | 33.17% | NA | NA | NA | NA | NA | NA | NA | `#NA / NA / #NA` |

## 4. Đối chiếu song song: Official Qrels vs AI-Diagnostic Layer (trong pool đã chấm)
- **`representative_prob` (`n=180`):** Official targets bị AI chấm `irrelevant` = `59/256` (`23.05%`); ứng viên không thuộc target trong pool được AI chấm `relevant` (tiềm năng false negative trong pool) = `149/639` (`23.32%`). *Strictly bounded to the judged candidate pool; NOT full-gallery annotation.*
- **`diagnostic_purposive` (`n=120`):** Official targets bị AI chấm `irrelevant` = `37/158` (`23.42%`); ứng viên không thuộc target trong pool được AI chấm `relevant` (tiềm năng false negative trong pool) = `112/439` (`25.51%`). *Strictly bounded to the judged candidate pool; NOT full-gallery annotation.*

## 5. Tóm tắt đủ 29 Failure theo 6 tiêu chí (`F01–F29`)
*Ghi chú: Toàn bộ 29 mục được trình bày trung lập theo dữ liệu đo được; không có khuyến nghị chọn đề tài nào.*

### F01 — Negation Inversion ([Evidence Card](evidence_cards/F01.md))
- **Định nghĩa quan sát & đơn vị:** When an edit instruction contains explicit negation, removal, or exclusion ('not', 'without', 'remove', 'no X'), the model retrieves candidates containing the forbidden/excluded object or attribute. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 250/522/8`), `prevalence = 4.45%`, `observed_burden = 4.24% [2.57%, 6.07%]` (`exp-incl = 5.16%`, `miss-upper = 73.35%`), `error_share = 5.78%` (Track 3: `NA`; Diag-120: `12.50%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 38/40 (miss=569, sparse_unverified=522/780 slots) | `17/17` models trên `edir_rep60,fashioniq_rep60,pinpoint,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Specialists score 0–11.3% R@1 on PinPoint Negation and near-floor on EDIR V01; MLLM GME-2B reaches only 13.21% R@1 on PinPoint Negation. Standardized negation-specific evaluation & suppression verification remain open. *Khả thi:* Existing PinPoint Negation (53 test), EDIR V01 (97 pairs), FIQ V01 (272 pairs), plus Codex visual checks on sampled negation queries. RTX 5070 Ti 16 GiB & 17 models ready.

### F02 — Reference-Copy ([Evidence Card](evidence_cards/F02.md))
- **Định nghĩa quan sát & đơn vị:** Model ranks the unmodified reference image I_ref itself (or a near-duplicate copy) at rank 1 or above edited target images instead of the modified target. *(Loại: `retrieval_ranking`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1337/1337` (`N_kno/N_sp/N_unc = 1337/0/0`), `prevalence = 41.29%`, `observed_burden = 41.01% [38.02%, 44.12%]` (`exp-incl = 21.63%`, `miss-upper = 73.47%`), `error_share = 48.80%` (Track 3: `NA`; Diag-120: `30.00%`).
- **Độ dai dẳng & Độ rộng:** Strong=0.343 vs NonStrong=0.426 | `17/17` models trên `edir_rep60,fashioniq,fashioniq_rep60,pinpoint,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Raw PinPoint RefCopy@1 remains 49.2% on GME-2B and up to 89-98% on fine-tuned CLIP4Cir in V06; standard NoRef protocols mask reference-copy dominance. *Khả thi:* 100% deterministic measurement on full EDIR (1,003), PinPoint (1,337), and FIQ raw-split models (6,016) already computed.

### F03 — Modality Imbalance ([Evidence Card](evidence_cards/F03.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval behavior collapses toward single-modality matching (matching I_ref visually while ignoring edit text T, or matching text keywords T while ignoring visual identity of I_ref). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 20.03%`, `observed_burden = 19.57% [18.47%, 20.78%]` (`exp-incl = 10.14%`, `miss-upper = 73.47%`), `error_share = 25.05%` (Track 3: `NA`; Diag-120: `20.00%`).
- **Độ dai dẳng & Độ rộng:** Strong=0.170 vs NonStrong=0.215 | `17/17` models trên `edir,edir_rep60,fashioniq_rep60,fashioniq_v2_450,pinpoint,pinpoint_rep60` | `unique_within_assessed = 1`.
- **Khoảng trống & Khả thi (`high`):** Even strong BLIP-2 and CLIP models frequently fail pairwise when one single-modality tower succeeds (I+T- or I-T+ -> F-), and vis_zero collapses Scene@1 while raising FWS_R@1. *Khả thi:* Full per-query unimodal decomposition (m_img, m_txt, m_fus, m_adddev) exists for 16 specialists + GME on EDIR/PP/FIQ-450.

### F04 — Multi-Constraint Interference ([Evidence Card](evidence_cards/F04.md))
- **Định nghĩa quan sát & đơn vị:** When an instruction specifies >=2 independent edit constraints, retrieved top candidates satisfy a subset of constraints while dropping or violating at least one constraint. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 347/373/60`), `prevalence = 21.18%`, `observed_burden = 18.28% [14.71%, 21.98%]` (`exp-incl = 26.19%`, `miss-upper = 73.23%`), `error_share = 24.89%` (Track 3: `NA`; Diag-120: `40.00%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 134/158 (miss=569, sparse_unverified=373/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 8`.
- **Khoảng trống & Khả thi (`medium`):** Missing human-verified per-clause ground truth (822 blind items / 4,688 slots unrated by humans); V04 proxy min>mean is scale-sensitive (11/16 raw vs 9/16 z-cal). *Khả thi:* 51 locked candidate banks + V05 frozen features (3,685 images, 4,656 pairs) on disk; Codex 6.1-sol-high provides AI-diagnostic coverage on sampled queries.

### F05 — Attribute Misbinding ([Evidence Card](evidence_cards/F05.md))
- **Định nghĩa quan sát & đơn vị:** Requested attributes are bound to the wrong object/region in the image, or swapped attribute pairs under the same reference image cannot be separated. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 212/557/11`), `prevalence = 0.49%`, `observed_burden = 0.18% [0.00%, 0.54%]` (`exp-incl = 1.70%`, `miss-upper = 73.47%`), `error_share = 0.25%` (Track 3: `FIQ E09 dual_swap (n=32): 4 models drop -15.6pp to -50.0pp from dual_orig`; Diag-120: `4.17%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 1/4 (miss=569, sparse_unverified=557/780 slots) | `1/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** Controlled dual_swap pairs (n=32) show -15.6pp to -50.0pp collapse even in ENCODER and strong BLIP-2/MLLM models. *Khả thi:* FIQ E09 n=32 same-neutral-ref pairs & J08 outputs on disk across 16 specialists + GME-2B.

### F06 — Caption Primacy Bias ([Evidence Card](evidence_cards/F06.md))
- **Định nghĩa quan sát & đơn vị:** In multi-clause asymmetric descriptions (clause C1 then clause C2), model prioritizes satisfying the first clause C1 over the later clause C2. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 217/553/10`), `prevalence = 1.05%`, `observed_burden = 0.74% [0.11%, 1.58%]` (`exp-incl = 2.12%`, `miss-upper = 73.47%`), `error_share = 1.01%` (Track 3: `FIQ E08 balanced AB-BA (n=44x2): p=0.37..1.00 (null order bias)`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 6/8 (miss=569, sparse_unverified=553/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** In our balanced FIQ J08 audit (n=44x2), AB-BA gap was statistically null (p=0.37..1.00), showing earlier uncalibrated asymmetric drops were confounded by attribute family. *Khả thi:* J08 balanced AB/BA dataset (n=88) and 4-model banks already evaluated.

### F07 — Pseudo-Relative Reasoning ([Evidence Card](evidence_cards/F07.md))
- **Định nghĩa quan sát & đơn vị:** For relative edit requests ('darker', 'shorter', 'more X'), model matches absolute attribute keywords rather than relative change direction from I_ref's current state. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 256/503/21`), `prevalence = 7.23%`, `observed_burden = 6.88% [4.41%, 9.36%]` (`exp-incl = 9.85%`, `miss-upper = 73.47%`), `error_share = 9.36%` (Track 3: `FIQ J08 relative_more_B + E06 ladder (n=120): large drops vs explicit`; Diag-120: `10.00%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 45/48 (miss=569, sparse_unverified=503/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On FIQ E06 brightness ladders (n=120) and J08 relative_more_B, specialists and GME-2B struggle heavily (near-random 7.5%-9.2% on 1-step ladder). *Khả thi:* FIQ E06 (120 episodes) and J08 relative_more_B (44 episodes) ready on disk across 17 models.

### F08 — Geometric Blindness ([Evidence Card](evidence_cards/F08.md))
- **Định nghĩa quan sát & đơn vị:** Model misses requested 3D geometric transformations, object shape, viewpoint, perspective, or spatial orientation edits. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 245/519/16`), `prevalence = 3.34%`, `observed_burden = 3.34% [1.73%, 5.19%]` (`exp-incl = 5.11%`, `miss-upper = 73.24%`), `error_share = 4.55%` (Track 3: `NA`; Diag-120: `5.83%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 32/32 (miss=569, sparse_unverified=519/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** 16 specialists achieve median 22.5% on EDIR F08_geom; GME-2B low64 gets 32.5% and rises to 45.0% at high256 (J04), still missing >50% of geometric edits. *Khả thi:* EDIR E11 geom subset (n=40 in E11; broader shape/spatial/viewpoint categories n=182 in EDIR test) + J04 2x2 GME embeddings on disk.

### F09 — Cardinality Blindness ([Evidence Card](evidence_cards/F09.md))
- **Định nghĩa quan sát & đơn vị:** Model fails to retrieve candidates matching requested object counts or quantity changes (e.g., adding/removing instances to reach N objects). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 224/554/2`), `prevalence = 2.14%`, `observed_burden = 2.14% [0.60%, 3.86%]` (`exp-incl = 2.42%`, `miss-upper = 73.47%`), `error_share = 2.91%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 13/13 (miss=569, sparse_unverified=554/780 slots) | `5/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** GME-2B scores only 25.7% (low64) -> 31.4% (high256) on E11 F09_count (n=35); test sample count for balanced 1..4 objects is small and lacks human count verification. *Khả thi:* E11 count subset (n=35) + EDIR count category exist; Codex visual judge can count visible objects cleanly.

### F10 — Fine-Grained Blindness ([Evidence Card](evidence_cards/F10.md))
- **Định nghĩa quan sát & đơn vị:** Model fails edits targeting small/fine visual details, scene text (OCR), logos, watermarks, or subtle texture/font changes. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 236/519/25`), `prevalence = 3.30%`, `observed_burden = 2.51% [0.99%, 4.25%]` (`exp-incl = 5.34%`, `miss-upper = 73.13%`), `error_share = 3.42%` (Track 3: `NA`; Diag-120: `8.33%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 22/29 (miss=569, sparse_unverified=519/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Specialists miss >70% of E11 OCR/fine-detail queries (med 28.2%), and naive 336px/ROI crops without fine-tuning fail (+0.0pp/-9.1pp); GME high256 gallery tokens lift F10_ocr from 30.9% to 40.0%, still leaving 60% failure. *Khả thi:* EDIR E11 OCR subset (n=55) + J04 2x2 high256 cache on disk + Codex high-res (768px) visual check.

### F11 — Paraphrase Brittleness ([Evidence Card](evidence_cards/F11.md))
- **Định nghĩa quan sát & đơn vị:** Top-k retrieval rankings and AP@10 fluctuate sharply across semantically equivalent paraphrases of the same edit intent. *(Loại: `paraphrase_instability`, Đơn vị: `paraphrase_group`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 266/266` (`N_kno/N_sp/N_unc = 266/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `PinPoint E12 (266 groups): GME pair_flip_rate=38.49%, worst_AP10=0.1165`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Persists strongly in GME-2B and 16 specialists | `17/17` models trên `pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** GME-2B still exhibits 38.49% Top-1 pair flip rate (worst_AP10=0.1165) across PinPoint's 266 paraphrase groups, confirming MLLM 2B remains sensitive to surface phrasing. *Khả thi:* PinPoint 266 official paraphrase groups (2,620 pairs) already evaluated across all 16 specialists + GME-2B.

### F12 — Cross-Category Lock ([Evidence Card](evidence_cards/F12.md))
- **Định nghĩa quan sát & đơn vị:** When an instruction requires shifting to a different product/scene category (e.g., Complement/Explore), retrieved results remain trapped in the reference image's category. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 247/532/1`), `prevalence = 4.16%`, `observed_burden = 4.16% [2.47%, 6.02%]` (`exp-incl = 4.29%`, `miss-upper = 73.47%`), `error_share = 5.67%` (Track 3: `NA`; Diag-120: `10.00%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 36/36 (miss=569, sparse_unverified=532/780 slots) | `17/17` models trên `edir_rep60,fashioniq_rep60,pinpoint,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On PinPoint Complement (n=70), most models stay <12% R@1 (top 22.9-25.7%); hard CLIP category routing destroys 31.7% of queries (424/1,337 zero-pos pools in E13). *Khả thi:* PinPoint test (1,337) + E13 category retention across all 17 models on disk.

### F13 — Pragmatic Intent Blindness ([Evidence Card](evidence_cards/F13.md))
- **Định nghĩa quan sát & đơn vị:** Model misses non-isomorphic pragmatic intent ('Complement', 'Explore', 'Context Fit') requiring contextual/functional compatibility rather than pixel modification. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 237/534/9`), `prevalence = 2.96%`, `observed_burden = 2.96% [1.45%, 4.53%]` (`exp-incl = 4.03%`, `miss-upper = 73.47%`), `error_share = 4.02%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 26/26 (miss=569, sparse_unverified=534/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** No causal benchmark separates pragmatic-intent failure from general retrieval difficulty or annotation ambiguity; human pragmatic compatibility labels remain absent. *Khả thi:* PinPoint Context Fit (508), Complement (70), Explore (33) queries + Codex 6.1-sol-high visual audit on sampled cases.

### F14 — Same-Scene Lock ([Evidence Card](evidence_cards/F14.md))
- **Định nghĩa quan sát & đơn vị:** Models achieve very high Scene@1 (identifying the source scene) yet low Forced-Within-Scene R@1 (ranking the right target vs same-scene siblings). *(Loại: `training_contrast`, Đơn vị: `query_model_and_training_arm`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 999/1003` (`N_kno/N_sp/N_unc = 999/0/0`), `prevalence = 68.95%`, `observed_burden = 68.95% [67.24%, 70.49%]` (`exp-incl = NA`, `miss-upper = NA`), `error_share = 92.86%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.640 vs NonStrong=0.742 | `17/17` models trên `edir` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Models reach 94-98% Scene@1 on EDIR yet only 25-38% FWS_R@1; in J12 (27 runs), hard same-scene negative training clears strict query+seed CI gates on only 1/3 models (conesep +3.99pp) while sprc fails seed stability and clip4cir fails both. *Khả thi:* EDIR 1,003 test (958 scenes), 741 all-sibling caliper support, J12 27-run training harness all ready on disk.

### F15 — Large-Scale Retrieval Degradation ([Evidence Card](evidence_cards/F15.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval accuracy degrades substantially as gallery size scales (e.g., PinPoint 4.5k -> 109.6k corpus_full) and is lowest on rare-positive queries (1-2 official positives). *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1337/1337` (`N_kno/N_sp/N_unc = 1337/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `PP 109.6k: E03 1-2 pos R@1 0-13.8% vs >5 pos 11.8-32.3%; GME noref mAP@10=22.49%`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** All 17 models degrade at 109.6k & 1-2 pos rarity | `17/17` models trên `pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Scaling PinPoint 8.6k -> 109.6k drops GME-2B noref mAP@10 from 35.14% to 22.49%; E03 rarity nesting shows 1-2 positive queries suffer 0-13.8% R@1 vs 11.8-32.3% for >5 positives. *Khả thi:* Full 109,598 PinPoint corpus & predictions for all 17 models already computed on disk.

### F16 — Embedding Hubness ([Evidence Card](evidence_cards/F16.md))
- **Định nghĩa quan sát & đơn vị:** A small subset of gallery images repeatedly appear as false-positive nearest neighbors across many unrelated queries in dense embedding spaces. *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `Non-transductive CSLS k=10: FIQ +0.34pp (14/16 spec), GME EDIR -0.90pp / PP -1.65pp`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Specialists FIQ dense hubs; GME hurt slightly by CSLS | `14/17` models trên `edir,pinpoint,fashioniq` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Non-transductive CSLS (k=10) yields small gains (+0.34pp) on 14/16 specialists on dense FashionIQ, but slightly hurts GME-2B on EDIR (-0.90pp) and PinPoint (-1.65pp raw). *Khả thi:* Full gallery embeddings/predictions + non-transductive CSLS evaluator ready on CPU/GPU.

### F17 — Uncertainty Blindness ([Evidence Card](evidence_cards/F17.md))
- **Định nghĩa quan sát & đơn vị:** Raw similarity scores or top-1/top-2 score margins poorly separate correct retrievals from wrong guesses or absent-target queries. *(Loại: `calibration_uncertainty`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `Dev-calibrated logreg AUROC=0.6944 (EDIR) / 0.6367 (PP noref), FAR@TPR80=58.9%-62.1%`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Margin/score calibration remains weak across strong models | `17/17` models trên `edir,pinpoint,fashioniq` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** Dev-calibrated logistic detector on similarity/margin achieves only AUROC 0.637-0.694 with 58.9%-62.1% FAR@TPR80 across EDIR/PP; absent-target Part B on EDIR/FIQ lacks human verification. *Khả thi:* Full score/margin banks (EDIR/PP/FIQ) + F17 detector pipeline + Codex AI-diagnostic pool relevance checks ready.

### F18 — Negative Transfer & Domain Disparity ([Evidence Card](evidence_cards/F18.md))
- **Định nghĩa quan sát & đơn vị:** Multi-domain training trade-off or performance disparity across domains/subgroups (e.g. PinPoint domains or skin-tone/category buckets). *(Loại: `domain_transfer`, Đơn vị: `training_contrast`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 351/351` (`N_kno/N_sp/N_unc = 351/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `PP 109.6k Women (g=54) vs Men (g=10): positive transfer +1.04..+9.21pp, wide CI`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Tested on clip4cir, conesep, sprc; far domains untested | `0/3` models trên `pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** J13 (36 runs on PP 109.6k Women g=54 vs Men g=10) found positive transfer (+1.04..+9.21pp) rather than negative transfer, but Men's Fashion has only 10 ref groups (wide CIs) and far/demographic domains remain untested. *Khả thi:* PinPoint 109.6k multi-domain split + J13 E16 PCGrad/mixed training harness on disk.

### F19 — Annotation Noise & False Negative ([Evidence Card](evidence_cards/F19.md))
- **Định nghĩa quan sát & đơn vị:** Benchmark ground-truth targets appear invalid/ambiguous OR non-target gallery candidates clearly satisfy the instruction (false negatives in qrels). *(Loại: `dataset_annotation`, Đơn vị: `query`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 180/8356` (`N_kno/N_sp/N_unc = 151/0/29`), `prevalence = 62.71%`, `observed_burden = 52.14% [46.85%, 56.98%]` (`exp-incl = 63.93%`, `miss-upper = 63.93%`), `error_share = 70.97%` (Track 3: `NA`; Diag-120: `63.33%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 397/482 (miss=569, sparse_unverified=0/180 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 10`.
- **Khoảng trống & Khả thi (`medium`):** NTC papers test simulated label flips (20-80%) rather than auditing natural benchmark FN/ambiguity rates in EDIR/FIQ/PP; 822 blind items still have 0 human labels (though Codex AI audit now quantifies pool-level ambiguity/FN rate). *Khả thi:* 51 locked candidate banks + 300-query Codex 6.1-sol-high pool audit ready on disk; human blind pack v3 (822 items) staged.

### F20 — Open-Ended Difference ([Evidence Card](evidence_cards/F20.md))
- **Định nghĩa quan sát & đơn vị:** When an edit asks for an open-ended difference ('another color', 'different X') without naming a specific target value, candidates keep the reference state. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 223/551/6`), `prevalence = 1.84%`, `observed_burden = 1.84% [0.23%, 3.70%]` (`exp-incl = 2.50%`, `miss-upper = 73.47%`), `error_share = 2.50%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 12/12 (miss=569, sparse_unverified=551/780 slots) | `6/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** On EDIR E06 open-ended color changes (n=105), GME-2B drops -17.14pp from explicit (68.57%) to open ('another color', 51.43%); 16 specialists perform worse than random guessing (-10.71pp in v3). *Khả thi:* EDIR E06 (105 queries) + J08 open_different_B (44 episodes) + Codex visual assessment ready.

### F21 — Photo-Presentation Gravity ([Evidence Card](evidence_cards/F21.md))
- **Định nghĩa quan sát & đơn vị:** Candidates match the photo presentation format of I_ref (e.g., folded, mannequin, flat-lay) instead of valid targets in a different format (e.g., worn on model). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 211/569/0`), `prevalence = 0.00%`, `observed_burden = 0.00% [0.00%, 2.12%]` (`exp-incl = 0.00%`, `miss-upper = 73.47%`), `error_share = 0.00%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | `1/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`low`):** In v4, F21 remained weakened/blocked because FashionIQ lacks SKU ground-truth IDs and e10_f21_v2 (n=75) relied on CLIP similarity >=0.76 proxy; Codex visual check now directly flags presentation gravity where observable. *Khả thi:* FashionIQ val images exist, and Codex can inspect presentation differences visually on sampled pools.

### F22 — Co-Occurring Object Leakage ([Evidence Card](evidence_cards/F22.md))
- **Định nghĩa quan sát & đơn vị:** Secondary or co-occurring objects/garments present in I_ref (e.g., paired skirt/background prop) hijack retrieval instead of the target subject. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 211/569/0`), `prevalence = 0.00%`, `observed_burden = 0.00% [0.00%, 2.12%]` (`exp-incl = 0.00%`, `miss-upper = 73.47%`), `error_share = 0.00%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | `0/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** In v4, ROI masking on FIQ (n=120) failed to consistently beat sham controls (weakened); true frequency of co-occurring object hijack in natural failures remained unmeasured until AI visual inspection. *Khả thi:* FIQ E10 (120 episodes) + Codex visual identification of secondary-object hijack on sampled pools.

### F23 — Gaze Direction Blindness ([Evidence Card](evidence_cards/F23.md))
- **Định nghĩa quan sát & đơn vị:** Candidates fail requested changes to eye-gaze direction or head orientation ('look left', 'look toward camera'). *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 211/569/0`), `prevalence = 0.00%`, `observed_burden = 0.00% [0.00%, 2.12%]` (`exp-incl = 0.00%`, `miss-upper = 73.47%`), `error_share = 0.00%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | `0/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`low`):** EDIR contains only n=5 strict gaze test queries (0/5 R@1 on GME), leaving statistical power severely limited. *Khả thi:* Only 5 strict test queries in EDIR + sampled gaze candidates judged by Codex.

### F24 — Limb Pose Blindness ([Evidence Card](evidence_cards/F24.md))
- **Định nghĩa quan sát & đơn vị:** Candidates fail requested limb pose, hand gesture, or body posture changes of humans/animals. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 211/569/0`), `prevalence = 0.00%`, `observed_burden = 0.00% [0.00%, 2.12%]` (`exp-incl = 0.00%`, `miss-upper = 73.47%`), `error_share = 0.00%` (Track 3: `NA`; Diag-120: `1.67%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 0/1 (miss=569, sparse_unverified=569/780 slots) | `0/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** True limb-pose failure rate across CIR models remains undetermined without visual verification of pose edits. *Khả thi:* EDIR pose/action categories + Codex 6.1-sol-high visual validation filtering regex FPs.

### F25 — Homophone Hijack ([Evidence Card](evidence_cards/F25.md))
- **Định nghĩa quan sát & đơn vị:** Homophone or spelling errors ('sea through' vs 'see-through') pull candidates toward the literal homophone meaning, causing larger drops than length-matched typos. *(Loại: `paired_contrast`, Đơn vị: `paired_contrast_episode`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 215/565/0`), `prevalence = 0.46%`, `observed_burden = 0.46% [0.00%, 0.93%]` (`exp-incl = 0.46%`, `miss-upper = 73.47%`), `error_share = 0.62%` (Track 3: `NA`; Diag-120: `0.83%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 4/4 (miss=569, sparse_unverified=565/780 slots) | `4/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** Both 14 specialists and GME-2B (n=118 true homophones at matched 13.70 tokens) suffer 2.25-2.55x larger score drop on homophones (-0.0256) than length-matched typos (-0.0100). *Khả thi:* E12 F25 verified token-matched cohort (n=165: 118 true + 47 near) already built & scored on 15 models.

### F26 — Gender-Identity Drop ([Evidence Card](evidence_cards/F26.md))
- **Định nghĩa quan sát & đơn vị:** Candidates drop or flip apparent gender/demographic category under style/attribute edits inconsistently with the instruction or reference. *(Loại: `query_visual_semantic`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 780/29748` (`N_kno/N_sp/N_unc = 213/565/2`), `prevalence = 0.25%`, `observed_burden = 0.25% [0.00%, 0.61%]` (`exp-incl = 0.61%`, `miss-upper = 73.47%`), `error_share = 0.34%` (Track 3: `NA`; Diag-120: `0.00%`).
- **Độ dai dẳng & Độ rộng:** Cohort miss-with-failure slots = 2/2 (miss=569, sparse_unverified=565/780 slots) | `3/6` models trên `edir_rep60,fashioniq_rep60,pinpoint_rep60` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`medium`):** PinPoint F26 (n=88 episodes / 32 refs) relies on l1_interest Men's vs Women's Fashion proxy and awaits human semantic verification (4-state). *Khả thi:* PinPoint 88-episode bank (352 slots) + Codex visual gender-consistency audit on sampled queries.

### F27 — Visual Edit-Distance Cliff ([Evidence Card](evidence_cards/F27.md))
- **Định nghĩa quan sát & đơn vị:** Retrieval accuracy drops monotonically as visual distance between I_ref and target increases (controlled for scene density and category; correlational observation). *(Loại: `corpus_scale_geometry`, Đơn vị: `model_corpus_ranking`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 1003/1003` (`N_kno/N_sp/N_unc = 1003/0/0`), `prevalence = NA`, `observed_burden = NA NA` (`exp-incl = NA`, `miss-upper = NA`), `error_share = NA` (Track 3: `EDIR E01 density-controlled partial Spearman r=+0.1601..+0.3968 across 16 models`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Monotonic distance cliff across all 16 specialists (CORRELATIONAL_ONLY) | `16/16` models trên `edir` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** EDIR E01 partial Spearman (controlling scene density & category) shows monotonic drop (+0.1601..+0.3968 across all 16 specialists), flagged CORRELATIONAL_ONLY. *Khả thi:* Full EDIR/PP/FIQ embeddings and E01 density-controlled pipeline ready on disk.

### F28 — BLIP-2 Blind Spot ([Evidence Card](evidence_cards/F28.md))
- **Định nghĩa quan sát & đơn vị:** BLIP-2-based CIR models systematically miss queries (e.g., fine detail or reversed direction) that simpler CLIP-based models solve correctly, alongside late-layer Q-Former edit-tag separability decline (observational). *(Loại: `architecture_comparative`, Đơn vị: `query_model_cross_family`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 9.39%`, `observed_burden = 9.39% [8.17%, 10.50%]` (`exp-incl = NA`, `miss-upper = NA`), `error_share = 12.87%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.089 vs NonStrong=0.100 | `10/10` models trên `edir,pinpoint` | `unique_within_assessed = 0`.
- **Khoảng trống & Khả thi (`high`):** J06/J07 show Q-Former edit-tag linear separability drops L5->L11 (10/12 BH-FDR pairs, observational), yet Top-4 norm masking vs sham yielded 0/25 BH-FDR hits, and vis_zero also affects CLIP4Cir; causal Q-Former bottleneck remains open. *Khả thi:* Full J06 Q-Former hooks, J07 feature banks (npz), and cross-family CLIP vs BLIP-2 predictions on disk.

### F29 — Pure Fusion Failure ([Evidence Card](evidence_cards/F29.md))
- **Định nghĩa quan sát & đơn vị:** Native multimodal fusion ranks lower than simple late score addition (score_add_dev) overall, or fails (F-) even when both single-modality image (I+) and single-modality text (T+) succeed (F- | I+&T+). *(Loại: `fusion_comparison`, Đơn vị: `query_model`)*.
- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = 2340/2340` (`N_kno/N_sp/N_unc = 2340/0/0`), `prevalence = 35.46%`, `observed_burden = 35.43% [34.41%, 36.56%]` (`exp-incl = NA`, `miss-upper = NA`), `error_share = 44.20%` (Track 3: `NA`; Diag-120: `NA`).
- **Độ dai dẳng & Độ rộng:** Strong=0.332 vs NonStrong=0.384 | `17/17` models trên `edir,fashioniq_v2_450,pinpoint` | `unique_within_assessed = 0`.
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
