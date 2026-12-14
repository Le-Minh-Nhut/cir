# Báo cáo Kiểm chứng Sửa lỗi (A1–A7) và Kiểm toán Chấm Dense AI 19 Mã (`20cb662` → `dense_v2`)

- **Mốc gốc (State 1):** `20cb6620f686203398c023d0e21c8a66b4fb744d` (`state1_published_20cb662`)
- **Mốc sửa logic giữ nhãn thưa (State 2):** `state2_logic_fixed_sparse` (giữ nguyên nhãn `sparse_v1`, chỉ sửa code A1–A7)
- **Mốc phát hành hiện hành (State 3):** `state3_dense_final` (`180` query đại diện chấm `dense_v2` 19 mã × 4 trạng thái bằng Codex `6.1-sol-high`, tách riêng `120` query chẩn đoán `sparse_v1`)
- **Ranh giới khoa học:** Giữ nguyên đủ `F01–F29`, `6` tiêu chí, verdict `v1–v4`, official qrels, `human_verified=false`, không tồn tại `validated_labels_v3.json`, không khuyến nghị chọn đề tài.

---

## 1. Kết quả kiểm chứng độc lập & sửa lỗi Giai đoạn A (`A1–A7`)

Toàn bộ `7/7` nhận xét `A1–A7` đã được tái hiện độc lập trên mã nguồn và dữ liệu gốc tại commit `20cb662` trước khi sửa:

| Mục | Kết luận | Bằng chứng trước sửa (`20cb662`, State 1) | Sửa đổi gốc rễ & kết quả sau sửa (State 2 / State 3) | Regression Tests | File đã sửa |
|---|---|---|---|---|---|
| **A1** | `confirmed` | `437/437` dòng AI của 19 mã trong `per_model_metrics.csv` có `prevalence_on_applicable == observed_burden`; `204/204` dòng dương có `metric_inside_manifested == 0.0` vì `_slot_obs_tuple` ép `raw_man=False` khi `not wrg` (mất `24` slot hit+manifested của `F04`, `3` slot của `F05`). Ngoài ra `out_vals` gộp `not_flagged`/`uncertain` vào đối chứng âm. | Tách dứt khoát biểu hiện $M$ khỏi sai $E$: ca hit vẫn giữ $M=1$, $E\cdot M=0$; tách `metric_inside_manifested` vs `metric_outside_manifested` (chỉ lấy `absent`/`not_applicable` đã giải quyết làm đối chứng âm), thêm `p_error_given_manifested` và `prevalence_on_applicable_known`. State 2 khôi phục đúng `23` hit+manifested `F04` (`3DS raw`) và `3` hit `F05`; State 3 ghi nhận `16` hit `F04`, `9` hit `F10`, `6` hit `F06`, `4` hit `F03`, `3` hit `F05/F07/F08/F09/F21`. | `test_a1_manifestation_separated_from_error_hit_present_and_resolved_negatives` | `metrics_and_ranking.py`, `render_outputs.py` |
| **A2** | `confirmed` | `cooccurrence_matrix.csv` ghi đường chéo `F24`: `n_both_assessed=300, n_cooccur=2, jaccard=1.0` dù `297/300` query là `not_flagged` (suy diễn `298` âm tính). Gộp chung `rep180` + `diag120` và gộp mức query với top-1 model. `F29` chỉ kiểm tra nhánh `f29_fus_worse_than_adddev` (bỏ sót `f29_cond_i_pos_t_pos_f_neg` và coi `rank_adddev=None` ở FIQ là `False`). `_extract_examples_by_fid` bỏ sót `insufficient_visual_evidence` cho `F19`. | Tách hẳn `cooccurrence_matrix.csv` (mức `rep180_cohort_wrong_slot`, chỉ gồm failure model tương thích, KHÔNG suy diễn `not_flagged`/`uncertain` thành `False`) khỏi `cooccurrence_query_pool.csv` (tách riêng `representative_prob` vs `diagnostic_purposive`). Sửa `F29` kiểm đủ 2 nhánh và trả `None` khi thiếu `rank_adddev`. Tách `unique_confirmed_all_others_resolved` vs `unique_observed_within_assessed`. Cập nhật đầy đủ metadata & `insufficient_visual_evidence` trong evidence cards. | `test_a2_cooccurrence_slot_level_unresolved_na_and_f29_both_branches` | `metrics_and_ranking.py`, `render_outputs.py` |
| **A3** | `confirmed` | `verify.py` đo coverage từ `blind_to_real` (bỏ qua việc mất/xóa `output["candidates"]`); `verify_call_record_against_pool` bỏ kiểm `prompt_sha256` trên bản ghi v2; dùng một `all(files_exist)` nên thiếu 1 ảnh làm bỏ qua luôn hash ảnh `ref`; chưa kiểm tra phân hoạch/thứ tự batch tất định A/B/C, chưa bắt thiếu Pass C bắt buộc và chưa replay raw vs reconciled. | Bổ sung `build_expected_pass_specs`, `verify_call_record_against_pool_detailed`, `find_ab_disagreed_batches`, `replay_and_compare_reconciled` (sparse) và bộ tương đương chặt hơn cho `dense_v2` (`verify_dense_call_record_against_pool`, `replay_and_compare_dense`). Kiểm độc lập từng file ảnh, luôn kiểm `prompt_sha256` + `instruction_sha256` + `schema_sha256` + bijection `output["candidates"]`, bắt mọi ca thiếu Pass C và mọi sửa tay trên file reconciled/CSV/JSON. Audit trên log sparse thật (`1,129` ok): `0` lệch replay (`816` `legacy_v1_verified` + `313` `v2_source_verified`). | `test_a3_strict_pass_abc_cache_order_batch_missing_file_and_replay_mutations`, `test_dense_judge_schema_reconcile_cache_and_replay` | `codex_judge.py`, `dense_judge.py`, `verify.py` |
| **A4** | `confirmed` | `_summarize_track3_v4_evidence(v4_full) == _summarize_track3_v4_evidence({})` trả về `True` (cả 9 mục Track 3 hardcode). Sai sót cụ thể: `F15` bỏ qua `clvcnet=1.95%`, `dcnet=2.29%` ở nhóm `>5` pos; `F17` ghép nhầm `58.91%` (PP raw) và `62.09%` (PP noref); `F06` kết luận null order bias dù CI rộng; `F07` chưa tách `pattern_print`/`sleeve_length`; `F11` chưa phân biệt `38.49%` (266 nhóm) vs `39.43%` (2,620 cặp); `F16` gộp CSLS transductive trên FIQ với non-transductive ở GME; `F18` chưa tách Domain A (`n=299, g=54`) vs Domain B (`n=52, g=10`) & chênh lệch compute (`240` vs `120` step). | Tính động 100% cả 9 mục Track 3 trực tiếp từ các JSON nguồn `v4/v3/v2`, gắn `source_files`, `json_paths`, `source_sha256s`, `metric`, `split`, `protocol`, `aggregation` (xuất ra `tables/track3_evidence_provenance.csv` và kiểm SHA256 trong `verify.py`). Truyền `{}` trả về `missing_evidence`/`NA` cho cả 9 mục. | `test_a4_track3_evidence_driven_empty_and_value_mutation` | `metrics_and_ranking.py`, `render_outputs.py`, `verify.py` |
| **A5** | `confirmed` | Biểu đồ `observed_burden_ci_ai_weighted.svg` ghi `F19 (queries=397)` (là số slot sai `397/569`, trong khi số query mang cờ ở mốc sparse là `27+46+39 = 112/180`). Ngoài ra `ai_diag_summary["in_cohort_burden_strict"]` chia số slot sai mang cờ cho số query (`n_wrg_man_slots / n_assessed_q`), có thể vượt `1.0`. | Sửa nhãn SVG sang đúng số query (`F19 (queries=112/180)` ở State 2; `F19 (queries=110/180)` ở State 3) kèm guard cấm chuỗi `F19 (queries=397)` trong `verify.py`. Tách `in_cohort_query_rate_strict` (query/query) và `in_cohort_slot_burden_strict` (slot/slot) đều nằm trong `[0,1]`. | `test_a5_f19_query_count_and_diag120_slot_vs_query_bounds` | `metrics_and_ranking.py`, `render_outputs.py`, `verify.py` |
| **A6** | `confirmed` | Thiếu bảng so sánh riêng đúng 19 model failure ở Track 2 (gồm `F02, F03`, tách `F19`); `compute_rank_uncertainty_bands` phá đồng hạng theo thứ tự mã `F_id`; báo cáo/CSV còn in cột `t2_rank_inclusive` (hạng cận trên thiếu nhãn). | Bổ sung bảng `tables/track2_19_model_failures.csv`, mục `3d` trong `REPORT_FULL29.vi.md` và Tab `1b. Track 2 (19 mã Model)` trong `index.html`. Sửa `compute_rank_uncertainty_bands` dùng standard competition ranking (`1, 1, 3`) trên điểm chưa làm tròn. Bỏ cột `t2_rank_inclusive`. Kiểm thử DOM thật bằng Playwright Chromium trên `index.html`. | `test_a6_a7_tie_ranking_track2_19_and_separated_breadth`, `test_dashboard_dom_real_chromium` | `metrics_and_ranking.py`, `render_outputs.py` |
| **A7** | `confirmed` | `F01/F12` gộp proxy tất định 17 model với nhãn AI 6 model (`17/17`); `F21` ghi `1/6` từ `dcnet` ngoài cohort điểm chính; `F24` ghi `0/1` do ép mẫu số `max(raw_man, 1)`; cột `strong_cohort_persistence` ở Track 2 hiển thị `P(E|M)` (`134/158`) thay vì độ dai dẳng giữa cohort mạnh và non-strong. | Tách rõ độ rộng theo từng nguồn và ngưỡng (`breadth_ai_cohort_gt1pct`, `breadth_ai_cohort_gt0`, `breadth_ai_all6_with_dcnet_gt1pct`); mẫu số `0` trả về `None/NA`; hiển thị đúng đối chứng `Strong T2 cohort` (số model gặp & khoảng burden) vs `DCNet (1 non-strong, ghi rõ giới hạn chỉ có 1 non-strong)`. | `test_a1_...`, `test_a6_a7_...` | `metrics_and_ranking.py`, `render_outputs.py` |

---

## 2. Giai đoạn B · Chấm Dense AI 19 Mã × 4 Trạng thái (`dense_v2`)

### 2.1 Thiết kế khóa mẫu, cấu hình & xác minh thực thi
- **Mẫu khóa cố định:** Đúng `180` query đại diện (`representative_prob`: `60` EDIR, `60` PinPoint, `60` FashionIQ; `895` cặp `(query, candidate)` duy nhất; `780` `(query, model)` slots thuộc cohort cố định `Hit@1_raw`, gồm `569` miss slots; `0` ứng viên raw/noref bị thiếu). Nhóm `120` diagnostic giữ nguyên namespace `sparse_v1` riêng biệt và **không gộp** vào kết quả dense đại diện.
- **Chính sách chia batch (`balanced_max5_v2`):** Chia cân bằng tối đa `5` ảnh/batch thành `239` batch/pass (`{3 ảnh: 93, 4 ảnh: 114, 5 ảnh: 32}`), **`0` batch đơn lẻ** → `100%` (`239/239`) batch có Pass B đảo ngược thứ tự chặt so với Pass A, và Pass C dùng hoán vị độc lập khác cả A và B.
- **Cấu hình Codex thực chạy:** `codex 6.1-sol-high` (`model_slug=gpt-6.1-sol`, `reasoning_effort=high`), CLI `codex-cli 0.177.3`, `human_verified=false`, `actual_model_id_observed=null` (CLI không in served model ID; chỉ xác minh cấu hình yêu cầu).
- **Preflight 3 query (`1 EDIR, 1 PinPoint, 1 FashionIQ`, ưu tiên batch 5 ảnh):** `6/6` Pass A+B thành công (`0` lỗi, `0` retry, `229.6s`), chạy lại lần 2 đạt `6/6` cache hit (`0` cuộc gọi mới).
- **Full Run thực tế (`codex_judge_dense_v2/dense_calls.jsonl`):**
  - Tổng cuộc gọi hợp lệ: **`683/683`** (`239` Pass A + `239` Pass B + `205` Pass C trên `157/180` query có ít nhất 1 ô bất đồng trong `60–100` ô/batch; tỷ lệ kích hoạt Pass C mức batch = `85.77%`).
  - Lỗi còn sót / bản ghi bị loại / ô thiếu sau hòa giải: **`0` lỗi, `0` rejected, `0` missing Pass C, `0` missing cells (`17,005/17,005` ô 19 mã × 895 ứng viên đầy đủ 100%)**.
  - Xác minh nội dung: `dense_v3_source_verified = 683/683` (`100%`), replay độc lập `dense_judge --replay` và `codex_judge --replay` đều `exit 0` (`0` sai lệch).

### 2.2 Độ ổn định Pass A↔B từng mã (`895` cặp ứng viên duy nhất)
Chi tiết đầy đủ tại [`tables/per_failure_ab_agreement.csv`](tables/per_failure_ab_agreement.csv). Lưu ý: không dùng đồng thuận `RELEVANCE` (`86.37%`, $\kappa = 0.7773$) để suy diễn độ tin cậy cho từng mã failure.

| Mã | Exact Agree | Pos Agree (`both/union`) | Uncertain (either) | Pass C Trigger | Cohen's κ | Nhận xét độ tin cậy |
|---|---:|---|---:|---:|---:|---|
| `RELEVANCE (F19)` | 86.37% | NA | NA | 13.63% | 0.7773 | Ổn định tốt; nền tảng tính F19 sau mở mù |
| `F01` | 98.88% | 88.37% (`38/43`) | 2.23% | 1.12% | 0.9526 | Rất cao |
| `F02` | 97.88% | 93.10% (`81/87`) | 1.12% | 2.12% | 0.9024 | Rất cao |
| `F03` | 89.39% | 77.64% (`184/237`) | 10.06% | 10.61% | 0.7660 | Khá cao |
| `F04` | 87.71% | 81.16% (`224/276`) | 18.10% | 12.29% | 0.8288 | Cao; tỷ lệ `uncertain` cao nhất (`18.1%`) |
| `F05` | 85.36% | **4.35% (`1/23`)** | 2.35% | 14.64% | 0.6598 | **Thận trọng:** đồng thuận dương rất thấp (`1/23`), tín hiệu bề mặt dễ nhiễu |
| `F06` | 91.51% | 75.70% (`81/107`) | 8.94% | 8.49% | 0.8644 | Cao (proxy bề mặt) |
| `F07` | 95.08% | 81.82% (`63/77`) | 9.16% | 4.92% | 0.9060 | Rất cao (proxy bề mặt) |
| `F08` | 92.74% | 73.12% (`68/93`) | 5.14% | 7.26% | 0.8073 | Cao |
| `F09` | 99.44% | 78.95% (`15/19`) | 0.11% | 0.56% | 0.9172 | Rất cao |
| `F10` | 90.61% | 83.42% (`161/193`) | 11.06% | 9.39% | 0.8555 | Cao |
| `F12` | 98.66% | 94.59% (`35/37`) | 1.01% | 1.34% | 0.9426 | Rất cao |
| `F13` | 93.41% | 77.42% (`72/93`) | 8.94% | 6.59% | 0.8504 | Cao (proxy bề mặt) |
| `F20` | 97.21% | 63.64% (`14/22`) | 1.90% | 2.79% | 0.8705 | Cao |
| `F21` | 86.03% | 65.18% (`73/112`) | 2.46% | 13.97% | 0.7667 | Khá cao (proxy bề mặt; nổi bật nhất khi chuyển sang dense) |
| `F22` | 97.32% | **36.36% (`4/11`)** | 1.12% | 2.68% | 0.9369 | **Thận trọng:** số dương nhỏ (`4/11`), κ cao chủ yếu do `absent`/`not_applicable` chiếm đa số |
| `F23` | 100.00% | NA (`0/0`) | 0.00% | 0.00% | `NA` | `895/895` ứng viên là `not_applicable` (κ không xác định) |
| `F24` | 99.66% | 100.00% (`3/3`) | 0.34% | 0.34% | 0.7262 | Rất hiếm (`3` ứng viên dương, `891` `not_applicable`) |
| `F25` | 98.66% | 80.00% (`4/5`) | 0.11% | 1.34% | 0.8036 | Rất hiếm (`5` ứng viên dương, `862` `not_applicable`) |
| `F26` | 96.87% | 93.33% (`14/15`) | 2.91% | 3.13% | 0.9419 | Rất cao (tần suất nhỏ) |

---

## 3. Phân tách biến đổi qua 3 Trạng thái (`State 1 → State 2 → State 3`)

Bảng đầy đủ 29 mục tại [`tables/three_state_comparison.csv`](tables/three_state_comparison.csv) và bảng phủ chi tiết tại [`tables/dense_coverage_and_counts.csv`](tables/dense_coverage_and_counts.csv):

1. **Thay đổi do sửa code (`State 2 − State 1`, giữ nguyên nhãn `sparse_v1`):**
   - Điểm `Track 2` strict burden tổng không đổi (`delta_code_fix = 0.0000` cho cả 29 mục), khẳng định các sửa lỗi A1–A7 không bóp méo ước lượng gốc mà sửa triệt để: (a) khôi phục toàn bộ ca hit có biểu hiện ở bảng subgroup (`23` slot `F04`, `3` slot `F05`), (b) loại bỏ suy diễn âm tính sai trong co-occurrence và đối chứng âm, (c) thay 9 tóm tắt Track 3 hardcode bằng trích xuất trực tiếp kèm SHA256, (d) sửa nhãn `F19 (queries=397)` → `112/180` và chuẩn hóa `diag120` về `[0,1]`, (e) bổ sung bảng Track 2 riêng 19 mã + chuẩn hóa đồng hạng + tách breadth/strong persistence.
2. **Thay đổi do chuyển sang chấm Dense 19 mã (`State 3 − State 2`):**
   - Triệt tiêu hoàn toàn missingness dạng không gắn cờ: `N_not_flagged_sparse` giảm từ `373–569` xuống **`0`** ở cả `19/19` mã, làm sập cận trên missingness từ `~73.5%` xuống đúng bằng cận `explicit_inclusive` (`strict ≤ exp_incl == miss_upper`).
   - Phơi bày các failure từng bị thiên lệch báo cáo chọn lọc (selective reporting) dưới prompt thưa:
     - `F03` (`Modality Imbalance`): `7.15% → 28.86%` (`+21.71pp`, lên `#1` ở Track 2 19 mã).
     - `F21` (`Photo-Presentation Gravity`): `0.00% → 16.03%` (`+16.03pp`, từ không xếp hạng lên `#5`!).
     - `F10` (`Fine-Grained Blindness`): `2.51% → 16.08%` (`+13.57pp`, từ `#9` lên `#4`).
     - `F06` (`Caption Primacy Bias`): `0.74% → 9.96%` (`+9.22pp`, từ `#12` lên `#7`).
     - `F13` (`Pragmatic Intent Blindness`): `2.96% → 9.14%` (`+6.18pp`, giữ `#8`).
     - `F04` (`Multi-Constraint Interference`): `18.28% → 24.28%` (`+6.00pp`, giữ `#2` strict và `#1` explicit-inclusive `33.10%`).
     - `F08` (`Geometric Blindness`): `3.34% → 9.14%` (`+5.80pp`, `#7 → #9`).
     - `F07` (`Pseudo-Relative Reasoning`): `6.88% → 11.37%` (`+4.49pp`, `#4 → #6`).
     - `F23` (`Gaze Direction Blindness`): từ `569` slot chưa biết thành `780/780` xác nhận `not_applicable` (`0%`, CI `[0%, 2.12%]`).
     - `F19` (`Annotation Noise`, query-level): gần như bất biến (`52.14% → 51.75%`, `-0.39pp`), chứng tỏ hiệu chuẩn relevance giữ ổn định giữa hai lượt chấm độc lập.
3. **Thay đổi do giao thức (`PinPoint raw → PinPoint noref`, đo trực tiếp trên `top1_id_noref`):**
   - `F02` (Reference-Copy): **`39.76% → 1.38%`** (`-38.38pp`, khớp mốc kiểm chứng `~41.85% → 1.38%` ở sparse!).
   - `F03` (Modality Imbalance): **`46.85% → 17.43%`** (`-29.42pp`).
   - `F21` (Photo-Presentation Gravity): **`27.58% → 4.54%`** (`-23.04pp`, cho thấy phần lớn tín hiệu F21 trên PP raw đi kèm hiệu ứng ref-copy/gần-ref).
   - `F13`: `24.53% → 10.33%` (`-14.20pp`); `F04`: `25.19% → 14.67%` (`-10.52pp`); `F10`: `18.87% → 8.66%` (`-10.21pp`).
4. **Giới hạn & phần chưa phân biệt được:**
   - Khoảng tin cậy bootstrap 95% trên `n=180` còn chồng lấp đáng kể giữa các nhóm lân cận: nhóm đầu (`F03` `#1 [1-2]`, `F04` `#2 [1-5]`, `F02` `#3 [2-5]`, `F10` `#4 [2-7]`, `F21` `#5 [2-7]`), nhóm giữa (`F07/F06/F13/F08` `#6–#9` đều chồng lấp trong dải `4–11`), và nhóm đuôi thấp (`F05/F22/F26/F24/F25/F23` `#14–#19`).
   - Toàn bộ nhãn Track 2 là chẩn đoán bề mặt của AI (`human_verified=false`); CI lấy mẫu không bao hàm sai lệch hệ thống của giám khảo AI. Đặc biệt cần thận trọng với `F05` (`pos_agree=4.35%`) và `F22` (`pos_agree=36.36%`), và với việc chỉ có `1` mô hình non-strong (`dcnet`) trong tập được chấm AI.
