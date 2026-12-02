# Kiểm Chứng Độc Lập Các Nhận Định Audit Trước Khi Sửa Code (`AUDIT_VALIDATION_V3`)

> [!IMPORTANT]
> **Xác nhận trạng thái tiền chỉnh sửa (`Pre-Edit Governance Lock`):**
> - **`run_id`:** `20261201_repair_v3` | **`protocol_version`:** `v3.0`
> - **Nhánh git (`branch`):** `research/cir-failure-workbench`
> - **`base_commit`:** `41394d8f96431fac84a7f9814826fbec254196d8`
> - **`v2_pipeline_commit`:** `e38caf1ecc0bcf7bfedfc381e596fd2757d328c4`
> - **`v1_commit`:** `e1638a9b55654b1ff890939162858c0f105d6290`
> - **`HEAD` thực tế lúc kiểm chứng:** `41394d8f96431fac84a7f9814826fbec254196d8`
> - **Cam kết toàn vẹn:** Toàn bộ `47` mệnh đề nguyên tử dưới đây được kiểm chứng độc lập bằng đọc code nguồn, tái tính trên record/artifact thực và kiểm tra dataset gốc **TRƯỚC KHI có bất kỳ sửa đổi code v3 nào** (`0` file v1/v2/`workbench/probes/`/`workbench/probes_v2/`/`workbench/registry/` bị chỉnh sửa, `0` cuộc gọi GPU trong pha kiểm chứng). Dữ liệu máy đọc được kèm theo tại [audit_validation_v3.json](audit_validation_v3.json).

---

## 1. Tổng Quan Phân Bố Verdict (`47` Mệnh Đề Nguyên Tử, `A01–A12`)

| Nhóm | Số mệnh đề | `CONFIRMED` | `PARTIALLY_CONFIRMED` | `REFUTED` | `ALREADY_FIXED` | `INCONCLUSIVE` | Trọng tâm kiểm chứng |
|---|---:|---:|---:|---:|---:|---:|---|
| **A01** | 4 | 4 | 0 | 0 | 0 | 0 | E13 oracle/sz_rand/predicted routing, positive retention `68.29%`, `F13` |
| **A02** | 7 | 5 | 0 | 2 | 0 | 0 | `arbiter_enrich_v2` (`dev` vs `infer`), EDIR `argmax==0`, V04 `tau` (`edir` vs `fiq`), `f29_f04_overlap=0`, 0 float scores |
| **A03** | 1 | 1 | 0 | 0 | 0 | 0 | Lỗi số học `(0.99, 0.20) > (0.70, 0.70)` trong Report L250 & Synthesis L98 |
| **A04** | 3 | 2 | 0 | 1 | 0 | 0 | V05 gộp trục `sleeve`+`pattern`, thiếu caption thành `absent`, `leakage_audit` code vs `38` synonym leaks |
| **A05** | 1 | 1 | 0 | 0 | 0 | 0 | V05 `fn_mask` chỉ che `pos_id` trùng, đẩy `20.6–30.6` valid candidates/batch |
| **A06** | 3 | 2 | 0 | 1 | 0 | 0 | `combination_id` gắn `ei` (`n_groups=80` trên 4 combo), strip `per_episode`, `torch.manual_seed(seed)` trước head |
| **A07** | 2 | 2 | 0 | 0 | 0 | 0 | PinPoint `e09_f26_v2` (`8/88` đổi Home Decor, `68/88` `neg[0]` sai/thiếu nhãn), overclaim `2–3×` F26 |
| **A08** | 1 | 1 | 0 | 0 | 0 | 0 | `test_v03` lấy `60/120` từ v1 `e04_f28` + `q1665` trái nhãn `independent_confirmation`; còn `767` scene sạch |
| **A09** | 3 | 2 | 0 | 1 | 0 | 0 | `qformer_top4_tok_drop` là 5th-order gallery score; `_map_box_targetpad` chính xác (`99.17%`); CLIP IoU `0.0532`, thiếu CI/TOST |
| **A10** | 4 | 3 | 1 | 0 | 0 | 0 | Caliper `322` vs all-sibling `1,066/3,500`; V06 `reset_to_init`; E17 `R@10>=0.90` proxy; `2 pp` threshold vs SPRC |
| **A11** | 8 | 5 | 1 | 2 | 0 | 0 | E04 BH (`201` vs `198`); E16 wraparound vs arm match; E15 PP GT sạch vs EDIR/FIQ; `0` `.pt`, fast SHA, `verify_v2` |
| **A12** | 10 | 9 | 1 | 0 | 0 | 0 | `48.4%`, linear delta, `tích vô hướng không dấu`, Ep1 Scene@1, `sạch 100%`, NaViT, V06 reuse, GME `corpus_full`, early-fusion confound, provenance 6 báo cáo |
| **Tổng** | **47** | **37** | **3** | **7** | **0** | **0** | **100% kiểm chứng độc lập bằng code + data + artifact trước khi sửa v3** |

> [!NOTE]
> **`ALREADY_FIXED = 0`:** Vì `HEAD` hiện tại (`41394d8`) là chính mốc bị audit và chưa có commit sửa code v3 nào, không có lỗi nào rơi vào trạng thái *"lỗi ở mốc audit cũ nhưng đã được vá ở commit sau"*. Riêng nghi vấn `A06b_seed_init` (cho rằng V05 không seed khởi tạo head theo `42/43/44`) bị **`REFUTED`** ngay tại `e38caf1` / `41394d8` vì `v05_compositional.py:568,598` đã gọi `torch.manual_seed(seed)` trước khi khởi tạo `ResidualCombinerHead` từ đầu.

---

## 2. Các Nhận Định Audit Bị Phản Bác (`REFUTED`), Chỉ Đúng Một Phần (`PARTIALLY_CONFIRMED`) Hoặc Đã Được Xử Lý Sẵn (`ALREADY_FIXED`)

Mục này thực thi nguyên tắc cốt lõi tại Mục 0 & Mục 15 (#4): **không mặc định nhận định phê bình nào là đúng; phản bác mọi nhận định sai hoặc quá lời bằng code path và số đo thực tế.**

### 2.1. Bảy nhận định bị phản bác hoàn toàn (`REFUTED`)

1. **`A02a_infer` — Phản bác cáo buộc suy luận EDIR E08 ép mọi sibling về bit `0`:**
   - **Phát biểu bị kiểm tra:** Cho rằng `arbiter_enrich_v2.py` gán cứng mọi bit mệnh đề của sibling distractor bằng `[0]*m` ở bước inference trên `e08_edir_test`.
   - **Bằng chứng phản bác:** Tại [arbiter_enrich_v2.py](../../../probes_v2/arbiter_enrich_v2.py#L203-L216) (`L209-211`), nhánh `ki > 0` (distractors) **không** ép bit bằng 0 mà áp dụng ngưỡng frozen dev cho từng clause: `bits = [int(delta_km[ki, j] >= thresh_dev) for j in range(m_cl)]`. Trên `e08_edir_test` (`cohorts_v2.json`), có tới **`59.58%` (`227/381`)** số clause của sibling có ít nhất một sibling đạt bit `1`, **`29.77%` (`206/692`)** sibling bị phân loại `1-viol`, và **`14.45%` (`100/692`)** sibling bị gắn nhãn giả `all-1`.
   - **Lỗi thật sự (khác với cáo buộc):** Lỗi nằm ở bước **hiệu chuẩn dev (`L149-173`)** ép `sib_arr -> 0` (cho `thresh_dev = 0.03292`, `dev_clause_bal_acc = 0.5581`) và **ép cứng positive `ki == 0 -> [1]*m` (`L205`)** dù positive thật chỉ vượt `thresh_dev` ở cả `m` clause trong `28.06%` (`39/139`) query test.

2. **`A02c_edir` — Phản bác nghi vấn V04 trên EDIR tune `tau` trên tập test:**
   - **Phát biểu bị kiểm tra:** Cho rằng V04 trên cả EDIR và FIQ đều chọn nhiệt độ `tau` / `tau_z` trên tập test.
   - **Bằng chứng phản bác:** Tại [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1211-L1242) (`L1235-1239`), EDIR chạy `_tune_tau` hoàn toàn trên `dev_rows = coh["e08_edir_dev"]` (`n=75`) cho cả `best_tau` và `best_tau_z`, rồi mới chấm độc lập trên `te_rows = coh["e08_edir_test"]` (`n=139`) ở `L1242`.
   - **Phân định:** Giữ nguyên quy trình tune `tau` của EDIR trên `e08_edir_dev`; lỗi tune/split của V04 chỉ xảy ra ở **FIQ (`A02c_fiq`)** khi cắt `e4s[:44]` / `[44:]` không phân tầng.

3. **`A04b_code_check` — Phản bác cáo buộc code V05 chỉ kiểm tra rò rỉ trên `pos_id` mà bỏ qua `ref_id`/`neg_*`/`train_single`:**
   - **Phát biểu bị kiểm tra:** Cho rằng `cohorts_v2.py` chỉ lọc held-out combinations trên `pos_id` của `train_combo`, bỏ sót `ref_id`, `neg_10/01/00` và `train_single`.
   - **Bằng chứng phản bác:** Tại [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L347-L586), `L349` tính `img_has_heldout[iid]` từ tổ hợp thô `raw_cols × raw_stys`; `L490-512` và `L547-565` lọc cả `pos`, `neg_10`, `neg_01`, `neg_00`, **và `train_single`** qua `not img_has_heldout[x]`; `L525, 551, 568` nạp toàn bộ `ref_id`, `pos_id`, `neg_*` vào `train_img_ids`; cuối cùng `L586` assert `not any(img_has_heldout[x] for x in train_img_ids)`. Kết quả là **`0` rò rỉ** theo 10 regex hẹp của code.
   - **Lỗi thật sự:** Vì 10 regex quá hẹp và caption FashionIQ mang tính tương đối (`A04b_synonym_leak`), `train_single` vẫn lọt **`38` slot đồng nghĩa** (`"longer sleeves"`, `"dark"`, `"pattern"`) và `40–59.8%` ảnh thiếu nhãn thuộc tính.

4. **`A06b_seed_init` — Phản bác nghi vấn V05 dùng chung khởi tạo head cho cả 3 seed `42/43/44` (đã xử lý sẵn trong v2):**
   - **Phát biểu bị kiểm tra:** Cho rằng `v05_compositional.py` giữ nguyên cùng trọng số khởi tạo cho `ResidualCombinerHead` và `LightweightScoreCombiner` qua 3 seed giống như `train_v2.py` (V06).
   - **Bằng chứng phản bác:** Tại [v05_compositional.py](../../../probes_v2/v05_compositional.py#L567-L600) (`L568, L598`), `torch.manual_seed(seed)` được gọi **trước** khi khởi tạo `ResidualCombinerHead(dim=dim, hidden=512, dropout=0.2)` bên trong vòng lặp `for seed in seeds:`, và `_fit_score_combiner` (`L698-699`) cũng khởi tạo `LightweightScoreCombiner()` mới trong mỗi seed.
   - **Phân định:** Khởi tạo head của V05 **có** thay đổi độc lập theo `42/43/44` (khác hẳn `A10b` ở V06); V05 chỉ thiếu persistence (`state_dict` và `init_hash`, tức `A06b_persist`).

5. **`A09b_targetpad` — Phản bác nghi vấn `_map_box_targetpad` tính sai tọa độ patch ROI:**
   - **Phát biểu bị kiểm tra:** Nghi ngờ hàm `_map_box_targetpad` ánh xạ sai hộp ROI qua `TargetPad(1.25) -> Resize(224) -> CenterCrop(224)` nên làm `oracle_roi_drop` mất tín hiệu.
   - **Bằng chứng phản bác:** Đối chiếu trực tiếp [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L833-L886) với `SPRC/src/data_utils.py:41-68` xác nhận công thức hoàn toàn khớp. Kiểm tra trên toàn bộ `120` ảnh `test_v03` (tỷ lệ khung hình `1.00..2.51`, trung vị `1.30`): `oracle_in_box` phủ **`21..49` patch `16×16`** (trung vị `36`, `0` hộp rỗng; `conesep` `mean_symmetric_vit_tokens_dropped = 33.38`), bắt được trung bình **`29.13%`** (trung vị `26.09%`) độ lệch pixel `|pos - ref|` trên `[224,224]` so với **`13.83%`** (`12.72%`) của random sham, và **thắng random sham trên `119/120` (`99.17%`) ảnh**.

6. **`A11b_arm_match` — Phản bác nghi vấn hai arm E16 `mixed_balanced_top7` và `mixed_pcgrad_top7` không khớp khởi tạo/lộ trình:**
   - **Phát biểu bị kiểm tra:** Nghi ngờ chênh lệch giữa `mixed_balanced_top7` và `mixed_pcgrad_top7` bị nhiễu do khác init, RNG, số bước, độ phơi nhiễm domain hoặc tập tham số trainable.
   - **Bằng chứng phản bác:** Tại [train_v2.py](../../../probes_v2/train_v2.py#L1755-L1820) và [train_arms.py](../../../probes/train_arms.py#L291-L294), qua cả `3` model × `3` seed, hai arm đều gọi `_seed_all(sd)`, `rng_a = random.Random(sd)`, `wrapper.reset_to_init()`, chạy đúng `240` bước, `7,680` exposures (batch hiệu dụng `16×2=32`), cùng `exposure_per_domain` và cùng `wrapper.trainable_params()`. Đồng thời `e16_multibatch_grad_ci.json` đã gắn sẵn `wraparound: True, strictly_disjoint: False` cho `Vehicles` và `Animals` (`CIR_RERUN_V2_REPORT.md:137` cũng nêu rõ). Khuyết tật thật sự của E16 nằm ở `A11b_wraparound` (bootstrap IID trên batch trùng lặp, thiếu batch IDs, chỉ đánh giá `corpus_test`).

7. **`A11c_pp` — Phản bác cáo buộc `pool_absent` của PinPoint E15 bỏ sót positive chính thức (GT):**
   - **Phát biểu bị kiểm tra:** Cho rằng `pool_absent` (`pool=16`, `n_pos=1..4`) của PinPoint E15 vẫn còn sót ảnh positive thuộc qrels chính thức của PinPoint.
   - **Bằng chứng phản bác:** Kiểm tra toàn bộ `400` episode test và `250` episode dev trong `cohorts_v2.json["e15_finite"]` đối chiếu với `positive_ids` chính thức của PinPoint xác nhận **`0/400` test** và **`0/250` dev** `pool_absent` chứa bất kỳ GT positive nào (`judgement_scope = "100pct_official_explicit_qrels"`, mặc dù `318/400` query test có `>4` GT positives trong tập gốc).

---

### 2.2. Ba nhận định chỉ đúng một phần (`PARTIALLY_CONFIRMED`)

1. **`A10d` — Ngưỡng `2 pp` bị bỏ qua (`CONFIRMED`), nhưng v2 KHÔNG che giấu sự đảo chiều của SPRC (`REFUTED` phần che giấu):**
   - **Phần đúng:** `run_manifest_v2.json:29` khóa ngưỡng thực tiễn `F14_same_scene_vs_matched_other_min: 0.02` (`2.00 pp`), nhưng [report_v2.py](../../../probes_v2/report_v2.py#L2887) khớp `"practical_effect_thresholds"` **`0` lần**, và [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L257) gọi `ConeSep` (`39.116%` vs `37.620%`, **`Δ = +1.496 pp < 2.00 pp`**) là `"hưởng lợi thực sự"` mà không ghi chú dưới ngưỡng 2 pp.
   - **Phần phản chứng:** [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L15) (cùng `L29, L94, L223, L258`) nhấn mạnh rất rõ việc `SPRC` đảo chiều âm (`34.629%` vs `36.358%`, `Δ = -1.728 pp`) và xếp `F14` là `MIXED_OR_MODEL_DEPENDENT`.

2. **`A11c_edir_fiq` — Pool EDIR/FIQ E15 thiếu nhãn người và chỉ đo 2 detector heuristic (`CONFIRMED`), nhưng v2 Report không giấu thành công của FIQ/PP (`REFUTED` phần báo sai số):**
   - **Phần đúng:** EDIR (`pool=6`) dùng `1` negative CLIP `hard_other` chưa chấm người; FashionIQ (`pool=12`) dùng regex mâu thuẫn caption; Part B chỉ thử `2` detector (`top1_score`, `margin`).
   - **Phần phản chứng:** [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L17) (và `L198`) trình bày minh bạch FIQ `AUROC = 0.9251` (`FAR = 25.62%`) và PP `AUROC = 0.7170` (`FAR = 64.50%`), gắn rõ `judgement_scope`; chỉ có [CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md](../20261129-cir-rerun-v2/CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md#L109) suy rộng từ EDIR `0.5143` sang bài toán abstention tổng quát mà không nhắc giới hạn 2 detector.

3. **`A12_navit` — Synthesis L159 giả định NaViT giải quyết `F08/F09/F10` không bằng chứng (`CONFIRMED`), nhưng báo cáo v2 KHÔNG tuyên bố GME-2B đã giải quyết OCR/count (`REFUTED` phần đánh giá thực đo):**
   - **Phần đúng:** `Synthesis L159` khẳng định `Qwen2-VL-2B` `"hỗ trợ độ phân giải động NaViT, giải quyết luôn nút thắt 224px cố định cho F08/F09/F10"` dù chưa từng chạy E11 hay NaViT trên GME.
   - **Phần phản chứng:** Toàn bộ tài liệu thực đo v2 không hề tuyên bố kết quả V07 đã đo giải quyết được OCR/count; `v07_gme_generalist/DONE.json` ghi trung thực cấu hình cố định `224x224`, `max_image_tokens=64`.

> **Ghi chú thêm về các sắc thái phản chứng ở các mệnh đề `CONFIRMED`:**
> - `A01a`: Dù `FIQ E13` đọc `pos_list[0]` (`suites_extra_v2.py:1164`), toàn bộ `6,016` query val FIQ chỉ có `1` target nên không làm mất positive.
> - `A08`: Dù `test_v03` lấy `60/120` + `q1665` từ v1 `e04_f28`, tập `EDIR test` vẫn còn **`811` query** ngoài cả `test_v03` lẫn `v1 e04_f28` (`800` query trên **`767` scene** rời rạc hoàn toàn với scene của `test_v03` và `v1_f28`).
> - `A10a`: Dù tìm trên toàn bộ sibling nâng vùng hỗ trợ caliper-`0.06` từ `322/3,500 (9.20%)` lên **`1,066/3,500 (30.46%)`**, vẫn còn **`2,434/3,500 (69.54%)`** query không có cặp khớp caliper-`0.06`.

---

## 3. Kiểm Toán Nguồn Gốc 6 Báo Cáo Điều Tra Ban Đầu ↔ 12 Nhóm Lớn ↔ `F01–F29`

Trước commit `e1638a9b`, **chưa tồn tại bảng mã `F01–F29` cho CIR** (mã `F01–F16` trong `MODEL_STATUS_SPEC.md` ở commit `4079669` là lỗi CLI adapter hoàn toàn khác). Phả hệ chính xác như sau:

| Tài liệu / Commit gốc | Đường dẫn git-tracked | Nội dung cốt lõi & phần ánh xạ vào v1/v2 |
|---|---|---|
| **Báo cáo 1** (`865c16e`) | [CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md](../20261125-cir-failure-research/CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md#L11-L234) | `§1 (L11–68)`: 3 nguyên nhân gốc rễ → 6 điểm gãy phổ quát; `§2 (L69–234)`: phân tích định lượng `Điểm Gãy #1`..`#6`. |
| **Báo cáo 2** (`865c16e`) | [CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md](../20261125-cir-failure-research/CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md#L13-L184) | `§1 (L13–28)` p-values/bootstrap; `§2 (L29–98)` Epoch-1 Scene-Lock & `24×` scaling; `§3 (L99–144)` 3-tier PP & RRF; `§4 (L145–184)` `258` nhóm paraphrase PP & `518` FIQ `ALL13 Fail@50`. |
| **Báo cáo 3** (`865c16e`, upd. `e82fb17`) | [CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md](../20261125-cir-failure-research/CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md#L12-L165) | `§1 (L12–54)` audit 66 query (nhiễu GT); `§2 (L55–165)` **8 hiện tượng tổ hợp** (gồm `#5 Caption Primacy Bias` ở `L131`). |
| **Báo cáo 4** (`e82fb17`, `4079669`) | [CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md](../20261125-cir-failure-research/CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md#L30-L166) | `§2 (L30–61)` Scaling-Resistance Law; `§3 (L62–156)` **7 trục hệ thống** (`Trục A` Bất định .. `Trục G` Multi-Image/Open-Set); `§4 (L157–166)` 3 giả thuyết bị bác bỏ. |
| **Báo cáo 5** (`4079669`) | [CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md](../20261125-cir-failure-research/CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md#L98-L165) | `§4 (L98–145)` 5 cơ chế mới (`§4.1` Open-Ended Diff, `§4.2` Photo-Presentation/Co-Occurring, `§4.3` Gaze `L116`, Limb Pose `L117`, Homophone `L118`, **Gender-Identity Drop `L119`** `PP query_00470`, `§4.4` PinPoint extreme tail); `§5 (L146–165)` **12 Lỗi Chung Phổ Quát (`#1–#12`, nhóm `I–IV`)**. |
| **Báo cáo 6** (`4079669`) | [CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md](../20261125-cir-failure-research/CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md#L125-L177) | `§4 (L125–177)` Hệ thống **12 Lỗi Chung Phổ Quát**; `L153`: `Only C1 has color` vs `Only C2 has color` = **`56.27% vs 53.06%`, `p=0.0233`**; `L165`: `Explore/Complement/Context Fit`. |
| **Dossier đồng hành** (`e1638a9`) | [CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md](../20261125-cir-failure-research/CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md#L114-L506) | `§3 (L114–506)` gán nhãn 12 nhóm gốc thành **`F1`–`F12`**. |
| **Chuẩn hóa `F01–F29`** (`e1638a9`) | [cohort.py](../../../probes/cohort.py#L370-L400) | Ánh xạ từ spec ngoài `` `/home/heheboiz/Downloads/CIR_one_run_probe_spec.md` `` (`L52–82`) thành `FAILURES_29`, chép vào [coverage_matrix.json](../20261128-cir-one-run-probes/coverage_matrix.json) và [coverage_matrix_v2.json](../20261129-cir-rerun-v2/coverage_matrix_v2.json). |

### Các sai lệch lớn giữa 6 báo cáo gốc / 12 nhóm ↔ `v1` ↔ `v2`:
1. **`F26` bị đổi tên & thu hẹp ngữ nghĩa âm thầm giữa v1 và v2:** Báo cáo 5 (`§4.3 L119`: *Mất bản sắc giới tính dưới biến đổi phong cách (`Gender-Identity Drop`)*, `PP query_00470` woman→man tuxedo, cảnh báo *tránh tự suy giới tính từ diện mạo*), spec v1, `FAILURES_29`, và v1 [coverage_matrix.json](../20261128-cir-one-run-probes/coverage_matrix.json) đều ghi `F26` là **`"Gender-Identity Drop"`**. Sang v2, [coverage_matrix_v2.json](../20261129-cir-rerun-v2/coverage_matrix_v2.json#L471) tự đổi thành **`"Gender/Category Preservation Drop"`** và thu hẹp chỉ kiểm tra metadata `l1_interest` (`Women's`/`Men's Fashion`).
2. **`F06` bị thu hẹp từ bất đối xứng câu lệch sang hoán vị đối xứng:** Nhóm gốc `#6 / F6` gộp `Caption Primacy Bias` (`Only C1 has color` vs `Only C2 has color` = `56.27% vs 53.06%, p=0.0233`, Báo cáo 6 `L153`), `Attribute Misbinding`, `Pure Fusion Collapse`, và `BLIP-2 Blind Spot`. Khi tách `F01–F29`, E08 v2 định nghĩa lại `F06` thành hoán vị đối xứng `C1+C2` vs `C2+C1` (`+0.28 pp`) rồi gán `FALSIFIED_OR_NOT_SUPPORTED` mà chưa kiểm tra lại bất đối xứng lệch nguyên gốc.
3. **`F13` bị bác bỏ sai dựa trên E13 thu nhỏ pool:** Nhóm gốc `#9 / F9` được tách thành `F12` (`Cross-Category Lock`) và `F13` (`Pragmatic Intent Blindness`). V2 đánh `F13` là `FALSIFIED_OR_NOT_SUPPORTED` thuần túy từ E13 shrink, bỏ qua thất bại trên `Explore/Complement/Context Fit` (`Báo cáo 6 L165`).
4. **Cơ chế gốc không có F-ID riêng hoặc bị gộp gượng:** `Multi-Image CIR` (`16/16` khóa single-ref, `-40..70%`, Báo cáo 4 `Trục G L150` / Báo cáo 5 `#12`) **không có `F-ID`**; `Deixis` (`"this/here/original"`, `-5.38%` EDIR, `Trục F / #3`) & `World Knowledge` (`snake chain`) bị gộp mờ vào `F11`; `Target Rarity` (`1–2 pos P@1=8.57%, ZeroPos@10=60.3%`, `Trục C / #10`) bị gộp chung vào `F15`; `Long-Tail Abstract Domains` (`Trục E`) gộp vào `F18`.
5. **11 thay đổi danh sách suite giữa v1 và v2 (`coverage_matrix.json` → `coverage_matrix_v2.json`):** `F01` (`bỏ E05, +V01`), `F02` (`+V06`), `F03` (`+V07`), `F04` (`bỏ E05, +V04, +V05`), `F05` (`+V02`), `F14` (`+V06`), `F18` (`+V06`), `F19` (`+V08`), `F26` (`+E02, +V02` kèm đổi tên), `F28` (`+V03`), `F29` (`+V03, +V07`).

---

## 4. Chi Tiết Kiểm Chứng Độc Lập Theo Từng Mệnh Đề (`A01a` – `A12_orig_provenance`)

> Mỗi mục ghi đầy đủ các trường bắt buộc của Mục 0.5; chi tiết JSON chuẩn hóa nằm trong [audit_validation_v3.json](audit_validation_v3.json).

### Nhóm `A01` — E13: Oracle-Category, Random Pool & Predicted Routing

#### `A01a` — `CONFIRMED`
- **Phát biểu đang kiểm tra:** E13 tách 3 pool (`oracle-category`, `size-matched random` giữ mọi positive, `predicted-routing`); FIQ thiếu `predicted-routing` và loại `limn`/`clvcnet`.
- **Commit / Phạm vi:** `e38caf1` / HEAD `41394d8` — PinPoint (`16` model) & FashionIQ (`14` model unified).
- **Cách kiểm tra:** Đọc [suites_extra_v2.py](../../../probes_v2/suites_extra_v2.py#L1010-L1216), UT14 trong [test_logic_v2.py](../../../probes_v2/test_logic_v2.py#L574-L600) và kiểm tra khóa của 30 file `` `workbench/artifacts/probe_runs/20261129_rerun_v2/models/{pinpoint,fashioniq}/*/e13_v2.json` ``.
- **Input / Expected / Actual:** PP (`n=1337`) giữ toàn bộ `pset` trong `or_pool` (`mean=1270.56`) & `sz_pool` đúng kích thước, đồng thời chạy `pred_l1` và `clip_gal_p1/p3`; FIQ (`n=6016`) dùng `pos_list[0]` trong `cat_idx[cat]` & `sz_pool` trên 14 model (`fiq_category is None`), bỏ qua `limn/clvcnet` và không chạy `predicted_routing`.
- **Code / Artifact:** [suites_extra_v2.py](../../../probes_v2/suites_extra_v2.py#L1010-L1216); `` `workbench/artifacts/probe_runs/20261129_rerun_v2/models/{pinpoint,fashioniq}/*/e13_v2.json` ``.
- **Ủng hộ / Phản chứng:** Code và 30 file khớp hoàn toàn. *Phản chứng cho lo ngại `pos_list[0]` trên FIQ:* mọi `6,016` query val FIQ đều chỉ có đúng `1` target nên `pos_list[0]` không làm mất positive nào.
- **Giải thích & Hành động tiếp theo (Keep scope):** Đặt tên chính xác 3 pool (`oracle_positive_preserving`, `size_matched_random_positive_preserving`, `predicted_routing`), tách 3 contrast và giữ `limn/clvcnet` FIQ là `unsupported`.

#### `A01b` — `CONFIRMED`
- **Phát biểu đang kiểm tra:** `oracle - full >= 0` luôn đúng (subset monotonicity), còn `oracle - size_matched_random < 0` là do độ khó distractor cùng category.
- **Commit / Phạm vi:** `e38caf1` / `41394d8` — toàn bộ `14` FIQ + `16` PP `e13_v2.json`.
- **Cách kiểm tra:** Đối chiếu toàn bộ 30 file `e13_v2.json`.
- **Input / Expected / Actual:** `14/14` FIQ có `oracle - full ∈ [+0.0153, +0.0502]` và `16/16` PP có `oracle - full ∈ [+0.0739, +0.2861]`; nhưng `oracle - sz_rand` âm ở mọi model (`[-0.1353, -0.0967]` FIQ, `[-0.3698, -0.1626]` PP) do `oracle` nhét toàn distractor khó cùng category còn `sz_rand` lấy ~97% ảnh khác category dễ.
- **Code / Artifact:** [suites_extra_v2.py](../../../probes_v2/suites_extra_v2.py#L1063-L1108); 30 file `e13_v2.json`.
- **Ủng hộ / Phản chứng:** 30/30 model khớp; không có phản chứng.
- **Giải thích & Hành động tiếp theo:** Cấm suy diễn `oracle - random < 0` thành oracle gây hại so với full; diễn giải đúng đây là contrast độ khó distractor cùng category.

#### `A01c` — `CONFIRMED`
- **Phát biểu đang kiểm tra:** `predicted_routing` mất positive (`zero-pos pools`), còn v2 kết luận sai "routing ngữ nghĩa bị bác bỏ / >100% shrink chứng minh routing hại" và đánh `F13` thành `FALSIFIED_OR_NOT_SUPPORTED`.
- **Commit / Phạm vi:** `e38caf1` / `41394d8` — PP E13 (`n=1337`), [report_v2.py](../../../probes_v2/report_v2.py#L1851), [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L197), [CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md](../20261129-cir-rerun-v2/CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md#L113), [coverage_matrix_v2.json](../20261129-cir-rerun-v2/coverage_matrix_v2.json#L301-L312).
- **Cách kiểm tra:** Kiểm tra tỷ lệ giữ positive và phân tách conditional/unconditional trên `e13_v2.json` + đối chiếu văn bản v2.
- **Input / Expected / Actual:** PP CLIP text top-1 acc = `435/1337 (32.54%)`; gallery l1 acc = `5395/10517 (51.30%, 99,081 unlabeled)`. `clip_gal_top1` giữ `>=1` pos ở `913/1337 (68.29%)`, **`424` (`31.71%`) zero-pos pools** (`mean_pos_frac = 48.13%`), cho unconditional mAP@10 = `0.1445` trên `conesep` (vs `0.2116` conditional trên query còn pos vs `0.2148` full). `top3`: `88.41%` giữ `>=1` pos (`155` zero-pos). Tuy nhiên [v1_to_v2_delta.json](../20261129-cir-rerun-v2/v1_to_v2_delta.json#L563) gắn tag `falsified_semantic_routing_benefit_pool_shrink_explains_gt100pct` và `coverage_matrix_v2.json` đánh `F13` `FALSIFIED_OR_NOT_SUPPORTED`.
- **Ủng hộ / Phản chứng:** Số liệu và văn bản khớp 100%. (Ghi nhận thêm: CLIP routing thực sự giảm điểm *unconditional* do mất 31.71% pools không còn positive.)
- **Giải thích & Hành động tiếp theo:** Rút tuyên bố "semantic routing bị bác bỏ" và ">100% gain proves routing hurts"; báo cáo đủ retention (`68.29%`), `424` zero-pos pools, conditional vs unconditional; tách `F13` khỏi E13.

#### `A01d` — `CONFIRMED`
- **Phát biểu đang kiểm tra:** E13 không lưu per-query records/scores để recompute CIs nếu không forward lại.
- **Commit / Phạm vi:** `e38caf1` / `41394d8` — 30 file `e13_v2.json`.
- **Cách kiểm tra:** Kiểm tra schema trên disk.
- **Input / Expected / Actual:** Mỗi `e13_v2.json` chỉ chứa scalar means (`12` khóa FIQ, `22` khóa PP), `0` JSONL/scores E13 trên disk.
- **Giải thích & Hành động tiếp theo:** Reinterpret 30 JSON cũ qua CPU Job 5 (không re-forward 16 model); bổ sung E13 per-query 3-contrast cho `V07 GME PinPoint corpus_full` trên cached embeddings trong GPU Job 1.

---

### Nhóm `A02` & `A03` — E08/V04: Truth Table, Valid Sets & Phép Đo Bù Trừ

#### `A02a_dev` — `CONFIRMED`
- **Phát biểu:** [arbiter_enrich_v2.py](../../../probes_v2/arbiter_enrich_v2.py#L149-L188) hiệu chuẩn `thresh_dev` trên `e08_edir_dev` với giả định mọi clause của `pos = 1` và mọi clause của `sib = 0`.
- **Input / Expected / Actual:** Trên `e08_edir_dev (n=75, 210 pos clauses, 1050 sib clauses)` cho `thresh_dev = 0.03292` với `dev_clause_bal_acc = 0.5581` (`TPR=0.5381`, `TNR=0.5781`).
- **Artifact:** `` `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/cohorts_v2.json` `` (`sha256: c35c151c...b3bc71e0`).
- **Giải thích & Hành động tiếp theo:** Hạ cấp `arbiter_clause_truth_proxy` và `55.29%`/`51.76%` xuống mức diagnostic CLIP proxy, không gọi là tỷ lệ vi phạm logic GT.

#### `A02a_infer` — `REFUTED` *(Xem chi tiết Mục 2.1 #1)*
- **Code / Input / Actual:** [arbiter_enrich_v2.py](../../../probes_v2/arbiter_enrich_v2.py#L203-L216): test inference threshold từng clause (`59.58%` [`227/381`] clauses có >=1 sibling bit=1; `29.77%` [`206/692`] 1-viol; `14.45%` [`100/692`] false all-1). Chỉ `pos` bị ép `[1]*m` ở `L205` (vì pos chỉ pass hết ở `28.06% = 39/139`).

#### `A02b` — `CONFIRMED`
- **Phát biểu:** EDIR E08 đòi `top1 == designated_target (idx 0)` thay vì `top1 in A_ij`, làm sụp mẫu số `ALL`; FIQ `e08_fiq_4state` dùng regex caption `pos_v`.
- **Code / Input / Actual:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1272-L1276) dùng `argmax == 0`; `n_all` giảm từ `139` xuống `4..23` (`mtst_ptha 0/4`, `tme 0/4`, `sprc 0/6`, `11/16` model = `0.00%`). [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L1134-L1187) kiểm tra `pos_v` (`val_pos>=1`, `opp==0`), bỏ qua `val_neg` và ngữ cảnh tương đối.
- **Giải thích & Hành động tiếp theo:** Gắn tên rõ `designated_target_ALL_drop` cho v2 (không suy F04 không tồn tại từ `0%`); persist scores trong GPU Job 3b + chuẩn bị gói chấm người cho `top1 in A_ij` trong CPU Job 6.

#### `A02c_edir` — `REFUTED` *(Xem chi tiết Mục 2.1 #2)*
- **Code / Input / Actual:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1235-L1242) tune `tau_dev` và `tau_z_dev` hoàn toàn trên `e08_edir_dev (n=75)`.

#### `A02c_fiq` — `CONFIRMED`
- **Phát biểu:** FIQ V04 cắt `e4s` (`n=88`) ở `44` không phân tầng và đặt headline full-88 cạnh `ho`.
- **Code / Input / Actual:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1410-L1424). `0` overlap ảnh giữa hai nửa, nhưng `e4s[:44]` chứa `(black,long_sleeves):18, (black,floral):13, (white,long_sleeves):10, (blue,stripes):3` còn `e4s[44:]` chứa `(blue,stripes):19, (red,short_sleeves):16, (black,graphic):9`. [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L142) lấy full-88 `+5.68 pp` làm số chính trước `ho +2.27 pp`.
- **Giải thích & Hành động tiếp theo:** Tách riêng held-out với split phân tầng trên candidate bank khóa sẵn (GPU Job 3b).

#### `A02d` — `CONFIRMED`
- **Phát biểu:** `f29_f04_overlap = 0` (`16/16` model trên `n_shared=139`) do mẫu số `ALL-drop` bị sụp (`A02b`) lệch pha E05 pairwise.
- **Code / Input / Actual:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1317-L1332): `n_f29_on_shared = 0..6`, `n_f04_all_drop_on_shared = 0..2` (`0` ở `11/16` model), ép `n_intersection_f29_and_f04_all = 0` (`int_any = 11` tổng cộng).
- **Giải thích & Hành động tiếp theo:** Rút kết luận `overlap = 0` chứng minh F29 và F04 trực giao trong v3; tính lại trên định nghĩa khớp khi có nhãn người.

#### `A02e` — `CONFIRMED`
- **Phát biểu:** E08/V04 `records` chỉ lưu boolean và chuỗi pick (`"00".."11"`), thiếu hoàn toàn float scores.
- **Code / Artifact:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1301-L1313,L1464-L1477); 32 file `e08_v04_v2.json`.
- **Giải thích & Hành động tiếp theo:** GPU Job 3b lưu `atomic_scores`, `joint_scores`, `candidate_ids` trên bank khóa `E08 EDIR (75 dev + 139 test)` & `E08 FIQ (88)` để `import-labels -> validate -> aggregate` chạy hoàn toàn bằng CPU.

#### `A03_arith` — `CONFIRMED`
- **Phát biểu:** Report L250 và Synthesis L98 viết sai số học `(0.99, 0.20) > (0.70, 0.70)`.
- **Input / Expected / Actual:** `mean(0.99, 0.20) = 0.595 < 0.70` (chỉ có 3 mệnh đề `(0.99, 0.99, 0.20)` ở [test_logic_v2.py](../../../probes_v2/test_logic_v2.py#L742) và [Dossier](../20261129-cir-rerun-v2/CIR_RERUN_V2_EVIDENCE_DOSSIER.md#L40) mới có `mean = 0.7267 > 0.70`). Ghi nhận nguyên văn lỗi ở [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L250) và [CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md](../20261129-cir-rerun-v2/CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md#L98).
- **Giải thích & Hành động tiếp theo:** Sửa thành ví dụ 3 mệnh đề `(0.99, 0.99, 0.20)` trong toàn bộ tài liệu v3.

---

### Nhóm `A04`, `A05`, `A06` — V05: Ontology, Leakage, Atomic Loss & Đơn Vị Thống Kê

#### `A04a` — `CONFIRMED`
- **Phát biểu:** [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L259-L512) gộp tay áo và họa tiết thành 1 trục `style` loại trừ lẫn nhau và xem thiếu caption là `absent_X`.
- **Input / Expected / Actual:** `1,225/10,817 (11.32%)` target FIQ mang `>=2` V05 styles đồng thời (`('printed','sleeveless'):225`, `('printed','short_sleeve'):175`, `('long_sleeve','printed'):79`). Hệ quả: **`55/80 (68.75%)`** `test_unseen` và **`49/80 (61.25%)`** `test_seen` state-`10` lấy từ trục trực giao (không kiểm tra vắng target style); **`240/600 (40%)`** `train_single` pos thiếu style và **`359/600 (59.8%)`** thiếu color.
- **Giải thích & Hành động tiếp theo:** Viết code tách trục `sleeve_length` / `pattern` / `color` + `unknown` + unit test (CPU Job 6); giữ retrain unseen chính thức của V05 ở `awaiting_human` (Mục 3.2 L142).

#### `A04b_code_check` — `REFUTED` *(Xem chi tiết Mục 2.1 #3)*
- **Code / Actual:** [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L349-L586) thực sự kiểm tra cả `ref_id`, `pos_id`, `neg_*` và `train_single` trong `train_img_ids` dưới 10 regex của nó.

#### `A04b_synonym_leak` — `CONFIRMED`
- **Phát biểu:** Vì 10 regex hẹp và caption tương đối, `train_single` rò rỉ ca đồng nghĩa của tổ hợp held-out và ảnh không gắn nhãn.
- **Input / Expected / Actual:** Quét `train_single` phát hiện **`38` slot đồng nghĩa** của tổ hợp held-out test (`('black','long_sleeve'): 20` [`pos=5, ref=7, neg=8`, nguyên văn `"is longer with longer sleeves and is shiny black"`], `('white','sleeveless'): 6`, `('blue','printed'): 12`), cộng `240/480` refs/negs thiếu style và `239/480` thiếu color. (Tuy nhiên `leakage_audit` image overlap với dev/test vẫn bằng `0`.)
- **Giải thích & Hành động tiếp theo:** Vá synonym filter + ontology mới trong code v3 (CPU Job 6); công bố phơi nhiễm thị giác chưa gắn nhãn; chờ nhãn người trước khi retrain V05 chính thức.

#### `A05` — `CONFIRMED`
- **Phát biểu:** `fn_mask` trong [v05_compositional.py](../../../probes_v2/v05_compositional.py#L639-L646) chỉ mask `pid_b` trùng ID, đẩy các candidate khác hợp lệ cùng thuộc tính.
- **Input / Expected / Actual:** Mô phỏng 100 batch ngẫu nhiên (`bs=128`) trên `v05_split`: số `pos_id` khác cùng thuộc tính KHÔNG bị mask mỗi query đạt trung bình **`30.61`** (`atomic_A`, `7..49`, `100%` batch), **`20.59`** (`atomic_B`, `6..35`, `100%`), **`23.63`** (`single`, `5..49`, `100%`), **`6.67`** (`combo_AB`, `0..15`, `99.28%`).
- **Giải thích & Hành động tiếp theo:** Viết code ma trận relevance đa-positive + masking `unknown` + unit test (CPU Job 6), chưa retrain trước khi có nhãn.

#### `A06a` — `CONFIRMED`
- **Phát biểu:** `group_id = f"{ckey}_{ei}"` ([cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L452-L455)) làm [v05_compositional.py](../../../probes_v2/v05_compositional.py#L727-L748) báo `n=80, n_groups=80` trên chỉ `4` tổ hợp unseen.
- **Ủng hộ / Phản chứng:** CI `n_groups=80` quá hẹp so với 4 tổ hợp thực. (Counter-note: `by_combination_exact_11` và `exact_11_combo_spread` vẫn được lưu trong JSON, lộ chênh lệch rộng ví dụ `clip4cir atomic_min 38.33%..66.67%`.)
- **Giải thích & Hành động tiếp theo:** Tách `combination_id` khỏi `episode_id`; chạy phân tích leave-one-combination-out (LOO) trên 4 tổ hợp cũ trong CPU Job 5 và sửa code CI cho v3 (CPU Job 6).

#### `A06b_persist` — `CONFIRMED`
- **Phát biểu:** [v05_compositional.py](../../../probes_v2/v05_compositional.py#L753,L807) xóa `per_episode_exact_11` trước khi lưu và chỉ ghi 2 file JSON (`0` weights, `0` `init_hash`, `0` dev curves).
- **Giải thích & Hành động tiếp theo:** Bỏ `.pop("per_episode_exact_11")` và lưu head/combiner `state_dict` + `init_hash` + per-epoch dev metrics trong code V05 v3 (CPU Job 6).

#### `A06b_seed_init` — `REFUTED` *(Xem chi tiết Mục 2.1 #4)*
- **Code:** [v05_compositional.py](../../../probes_v2/v05_compositional.py#L568,L598) đã gọi `torch.manual_seed(seed)` trước khởi tạo `ResidualCombinerHead(...)` cho từng seed `42/43/44`.

---

### Nhóm `A07` — F26 & Diễn Giải Ref-Negative trên PinPoint

#### `A07a` — `CONFIRMED`
- **Phát biểu:** `e09_f26_v2` (`88` episodes từ `32` `ref_id` duy nhất) dùng proxy chưa kiểm chứng (`pos[0]/neg[0]/kw/l1_interest`), đánh lỗi sai lên cả query yêu cầu đổi sang Home Decor.
- **Code / Input / Actual:** [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L1331-L1389,L1734-L1748): (1) `86/88` ghi `unsupported_no_preserve_annotation`; (2) **`8/88` (`9.1%`)** (`query_00626..659`) là query `Context Fit` yêu cầu **đổi từ quần áo sang Home Decor / pillow / cushion / light fixture**, bị gán nhầm `Women's Fashion` do `L1739-1748` gán `l1_interest` của query sang positive; (3) **`neg[0]` (`01_cat_only_viol_edit`) sai nhãn chính mình**: chỉ `20/88 (22.7%)` khớp `l1_interest` của query, `13/88 (14.8%)` thuộc `l1_interest` **khác** (`Men's Fashion`/`Entertainment`/`Travel`), còn **`55/88 (62.5%)` chưa gắn nhãn**.
- **Giải thích & Hành động tiếp theo:** Lưu 4-cand float scores trên bank `88` (GPU Job 3b) và đưa vào gói chấm người mù thống nhất (CPU Job 6); giữ nhãn semantic ở trạng thái `awaiting_human`.

#### `A07b` — `CONFIRMED`
- **Phát biểu:** 36 file `v06_training/pinpoint_e02` thiếu scores/checkpoints, và tuyên bố `pp_ref_negative` gây "gấp 2–3 lần vi phạm bảo toàn F26" bị quá lời/lệch bối cảnh.
- **Code / Input / Actual:** [train_v2.py](../../../probes_v2/train_v2.py#L1052-L1081,L1478-L1575); 36 JSON chỉ lưu 5 scalar tổng hợp của pool 4 ứng viên (y hệt giữa `corpus_test` & `corpus_full`), `0` raw scores, `0` `.pt`. Đối chiếu số thật `pp_baseline -> pp_ref_negative`: `clip4cir` `viol_cat` `8.71% -> 13.64%` (**`1.57×`**, không phải 2–3×) trong khi `both_ok` **TĂNG `60.61% -> 70.83%`**; `conesep` `4.55% -> 12.88%` (`2.83×`) nhưng `both_ok` **TĂNG `67.80% -> 77.65%`**; `sprc` `4.55% -> 14.39%` (`3.16×`), `both_ok` `73.86% -> 72.35%`.
- **Giải thích & Hành động tiếp theo:** Rút tuyên bố nhân quả `"tăng 2–3× vi phạm preservation F26"` ở CPU Job 5 / v3 docs; giữ nguyên `RefCopy@1` và `corpus_full raw/NoRef mAP@10` hợp lệ; không retrain V06 PP.

---

### Nhóm `A08` & `A09` — V03: Cohort, Can Thiệp Token, TargetPad & CI

#### `A08` — `CONFIRMED`
- **Phát biểu:** `test_v03 (n=120)` rút `60/120` từ v1 `e04_f28` (`30 chbm + 30 bhcm`) + `q1665`, trái ngược nhãn `independent_confirmation` tại `run_manifest_v2.json:34`.
- **Code / Artifact:** [cohorts_v2.py](../../../probes_v2/cohorts_v2.py#L1966-L2010); `` `run_manifest_v2.json:34` ``; v1 `` `diagnostic_cohorts.json` ``.
- **Ủng hộ / Phản chứng:** Overlap `60 + q1665` với v1 `e04_f28` chính xác tuyệt đối. *Sắc thái:* `v03_dev (n=60)` lấy từ EDIR val, và tập EDIR test còn **`811` query** ngoài cả `v03_test` lẫn `v1 e04_f28` (`800` query trên **`767` scene** rời rạc hoàn toàn).
- **Giải thích & Hành động tiếp theo:** Đổi nhãn `test_v03` thành `diagnostic_enriched_sample` / `reanalysis_of_seen_test`; khóa trước holdout **`edir_v03_holdout (n=120)`** từ `767` scene sạch chưa từng chạm cho GPU Job 2.

#### `A09a` — `CONFIRMED`
- **Phát biểu:** `qformer_top4_tok_drop` không hook Q-Former query token nội bộ mà lấy giá trị similarity lớn thứ 5 trong 32 gallery tokens cho từng cặp `(query, candidate)`.
- **Code / Artifact:** [suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L1053-L1075): `all_tok.topk(5, dim=-1).values[..., -1]`; [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L14) gọi là `"Xóa top-4 token Q-Former"`.
- **Giải thích & Hành động tiếp theo:** Đổi tên phép đo v2 thành `gallery_token_score_order_ablation` (+ `gallery_token_score_order_sham`); triển khai hook Q-Former query-token nội bộ thật (`internal_qformer_top4_mask` + `hook_noop < 1e-6` + sham) trên `sprc`/`conesep` trong GPU Job 2.

#### `A09b_targetpad` — `REFUTED` *(Xem chi tiết Mục 2.1 #5)*
- **Code / Actual:** `_map_box_targetpad` ([suites_core_v2.py](../../../probes_v2/suites_core_v2.py#L833-L886)) khớp `SPRC/src/data_utils.py:41-68`, trúng `21..49` patch (`0` rỗng), thắng random sham trên `119/120 (99.17%)` ảnh (`29.13%` vs `13.83%`).

#### `A09b_clip_iou_ci` — `CONFIRMED`
- **Phát biểu:** `non_oracle_roi_box` (4×4 CLIP) chỉ đạt IoU median `0.0532`; `v03_causal_v2.json` thiếu per-query/CI/TOST; `Synthesis L50,125` đánh đồng `ΔR@1` không có ý nghĩa (`+0.83 pp`) với `"bác bỏ sạch"`.
- **Code / Input / Actual:** [arbiter_enrich_v2.py](../../../probes_v2/arbiter_enrich_v2.py#L55-L98) IoU med `0.0532` (mean `0.1690`); 16 file `v03_causal_v2.json` không có per-query hay CI/TOST; trên 10 BLIP-2 (`n=120`, 1 query = `0.833 pp > 0.5 pp`), `oracle_roi_drop` có `ΔR@1` med `+0.83 pp` (`saliency_sham +0.83 pp`), nhưng `mean_delta_margin` med **`+0.00115` (`9/10` BLIP-2 > 0)** vs `random_sham` `-0.00033` (`2/10` > 0).
- **Giải thích & Hành động tiếp theo:** Ghi nhận thiếu per-query/CI/TOST và rút cụm từ `"bác bỏ sạch"`; lưu full per-query V03 + source-group CI trong GPU Job 2.

---

### Nhóm `A10` — V06/Common Support, Seed Pairing & Thresholds

#### `A10a` — `CONFIRMED`
- **Phát biểu:** `322/3500` (`9.20%`) là kết quả thuật toán chọn trước 1 sibling `median sim_ref` thay vì tìm qua mọi sibling.
- **Code / Input / Actual:** [train_v2.py](../../../probes_v2/train_v2.py#L524-L525) chọn `sib_cands[len(sib_cands)//2]`. Quét lại toàn bộ sibling (`arbiter_clip/edir`, `sim_ref < 0.99`): **`1,066/3,500 (30.46%)`** có cặp trong caliper `0.06` (`856` tại `0.04`, `1,277` tại `0.08`), gồm **`744/3,178 (23.41%)`** query từng bị loại. *Sắc thái:* `2,434/3,500 (69.54%)` vẫn thiếu support `0.06`, nên v2 nói `"90.8% non-identifiable"` đã phóng đại `+21.3 pp`.
- **Giải thích & Hành động tiếp theo:** Đổi tên thành `algorithm-retained median-sibling caliper subset` và công bố bảng all-sibling support + SMD balance trong CPU Job 5 (không retrain V06).

#### `A10b` — `CONFIRMED`
- **Phát biểu:** Seed `42, 43, 44` của V06 dùng lại cùng `base_state` khởi tạo (`paired stochastic repeats`), không phải khởi tạo trọng số độc lập.
- **Code / Artifact:** [train_v2.py](../../../probes_v2/train_v2.py#L1125,L1203,L1404,L1485,L1605,L1765); [train_arms.py](../../../probes/train_arms.py#L165-L248). Ngay cả `Combiner` khởi tạo ngẫu nhiên của `clip4cir` cũng reset về chung một `base_state`.
- **Giải thích & Hành động tiếp theo:** Ghi rõ phạm vi `paired stochastic repeats (fixed base initialization)` trong CPU Job 5 và báo cáo v3.

#### `A10c` — `CONFIRMED`
- **Phát biểu:** E17 `epoch_1_scene_lock_flag` dùng proxy `R@10 >= 0.90` chứ không phải `Scene@1`, nhưng `Synthesis L51` viết `"12/16 mô hình khóa Scene@1 ngay từ Epoch 1"`.
- **Code / Artifact:** [train_arms.py](../../../probes/train_arms.py#L149) (`ep1["R@10"] >= 0.90`, `12/16` True EDIR); `benchmark_runs/edir/` không có epoch-1 checkpoint/predictions. Ngược lại V06 `baseline_0pct` có ghi trực tiếp ep1 `Scene@1`: `clip4cir 95.45%`, `conesep 79.33%`, `sprc 24.69%`.
- **Giải thích & Hành động tiếp theo:** Đổi tên cờ thành `epoch_1_val_r10_ge_090_proxy` và trình bày riêng `Scene@1` trực tiếp của V06 trong CPU Job 5.

#### `A10d` — `PARTIALLY_CONFIRMED` *(Xem chi tiết Mục 2.2 #1)*
- **Kết quả:** Thiếu kiểm tra ngưỡng `2 pp` cho ConeSep (`+1.496 pp < 2.00 pp`) là **ĐÚNG**; nhưng [CIR_RERUN_V2_REPORT.md](../20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md#L15) **đã** công bố rõ đảo chiều của SPRC (`34.63%` vs `36.36%`).

---

### Nhóm `A11` — E04 BH-FDR, E16, E15 & Persistence / Verification

#### `A11a` — `CONFIRMED`
- **Phát biểu:** [e04_probe_v2.py](../../../probes_v2/e04_probe_v2.py#L605,L734,L929-L930) đưa `paired["p_onesided"]` (bootstrap tail) vào `_bh_fdr` thay vì `p_perm_empirical` (`K=25`, floor `1/26 = 0.03846154`).
- **Input / Expected / Actual:** Tái tính trên `` `aggregated/e04_probes_v2.json` `` (`212` tests): `max|p_raw - p_onesided| = 0.0`; `BH(p_onesided) = 201/212` vs `BH(p_perm_empirical) = 198/212` (`198` ca hòa tại `1/26` nhận `q_BH = 0.04118 <= 0.05`; **11 ca đổi trạng thái**: `7` boot-only [`csmcir/F09`, `encoder/F09`, `hint/F09`, `tgcir/F09`, `mtst_ptha/F23`, `tme/F23`, `clvcnet/collar|shirt`] vs `4` perm-only [`clip4cir/F23`, `clvcnet/F09`, `conesep/F23`, `limn/F23`]). `K=25` không đủ độ phân giải cá biệt dưới `0.0385`.
- **Giải thích & Hành động tiếp theo:** Chạy **CPU Job 4** trên `156` file `.npz` có sẵn: kiểm toán diff `201/212` vs `198/212`, chạy `fixed_predictor_group_perm (B=999, p_min=0.001)` trên cả 212 ô, và `full_pipeline_refit_perm (B=99)` trên các probe trọng điểm, tách rõ hai null.

#### `A11b_wraparound` — `CONFIRMED`
- **Phát biểu:** E16 `12-batch` grad CI bị wraparound ở `Vehicles (n=24)` & `Animals (n=71)`, thiếu batch query IDs, dùng IID bootstrap (`L1730-1739`), chỉ chấm `corpus_test (8,609)`, không lưu `.pt`/per-query.
- **Ủng hộ / Phản chứng:** `Vehicles` overlap `16/16` (`66/66` cặp batch trùng), `Animals` `14/16` (`22/66`). (Counter-note: `domain_batching_meta` đã tự gắn `wraparound: true, strictly_disjoint: false` và Report L137 đã nhắc.)
- **Giải thích & Hành động tiếp theo:** Chỉ audit/re-interpret **100% READ-ONLY** trong CPU Job 5; **ZERO** job E16 mới (`deferred_out_of_scope`).

#### `A11b_arm_match` — `REFUTED` *(Xem chi tiết Mục 2.1 #6)*
- **Code / Actual:** `mixed_balanced_top7` vs `mixed_pcgrad_top7` khớp hoàn toàn init (`reset_to_init`), RNG, exposure, `240` bước, batch hiệu dụng `32` và `trainable_params()`.

#### `A11c_pp` — `REFUTED` *(Xem chi tiết Mục 2.1 #7)*
- **Actual:** `0/400` test và `0/250` dev PinPoint `pool_absent` sót GT positive (`100%` official qrels).

#### `A11c_edir_fiq` — `PARTIALLY_CONFIRMED` *(Xem chi tiết Mục 2.2 #2)*
- **Actual:** EDIR E15 có `1` CLIP `hard_other` chưa chấm, FIQ dùng regex mâu thuẫn, chỉ thử `2` detector (`top1_score`, `margin`), nhưng Report v2 L17/L198 đã báo đúng `0.9251` FIQ & `0.7170` PP.

#### `A11d_ckpt` — `CONFIRMED`
- **Phát biểu:** `0` `.pt/.pth/.ckpt` dưới `probe_runs/` (`63` đường dẫn `best_dev_ckpt` ở V06 EDIR không tồn tại); ngoài E05 (`48+1` JSONL), E08 (`16+16` records), E04 (`156` `.npz`) phần lớn suite thiếu per-query records. (Counter-note: `58/58` checkpoint nền trong `run_manifest_v2.json` **có đủ** trên disk.)
- **Giải thích & Hành động tiếp theo:** Kiểm kê đầy đủ trong [artifact_inventory_v3.md](artifact_inventory_v3.md); lưu đủ checkpoints/per-query ở mọi job v3 được giữ (Jobs 1, 2, 3, 6); không retrain V06/E16 để khôi phục `.pt`.

#### `A11d_sha` — `CONFIRMED`
- **Phát biểu:** [worker_v2.py](../../../probes_v2/worker_v2.py#L86-L105) (`_compute_ckpt_sha`) và [manifest_v2.py](../../../probes_v2/manifest_v2.py#L69-L81) (`sha256_fast_header`) chỉ băm `size + 2MiB đầu + 2MiB cuối` (`run_manifest_v2` gọi là `fast_sha256`, `DONE_V2.json` gọi là `ckpt_sha`).
- **Giải thích & Hành động tiếp theo:** Đã băm full SHA-256 một lần cho cả `58/58` checkpoint nền trong [artifact_inventory_v3.json](artifact_inventory_v3.json); phân biệt rạch ròi `fast_fingerprint` vs `full_sha256`.

#### `A11d_verify` — `CONFIRMED`
- **Phát biểu:** [verify_v2.py](../../../probes_v2/verify_v2.py#L122-L132,L227-L235) đọc JSON có sẵn (`unit_test_results.json`) thay vì chạy trực tiếp `test_logic_v2.py`, và chỉ kiểm tra V03 qua `sanity_checks` summary (dù kiểm tra độc lập E05 JSONL `52/52` ô & EDIR E08 `records` là thật).
- **Giải thích & Hành động tiếp theo:** Verifier v3 chạy trực tiếp test live (`T01–T22`) và kiểm thử negative-fixture bắt buộc (`T22`).

---

### Nhóm `A12` — Overclaims trong Báo Cáo / Synthesis & Sẵn Sàng `V07 GME`

| Claim ID | Phát biểu kiểm tra & File:Line | Thực tế đối chiếu (Expected vs Actual) | Verdict | Hành động v3 |
|---|---|---|---|---|
| **`A12_484`** | `Synthesis L63-64,141,209`: `0.977 × 49.55% ≈ 48.4%` (`+10.0 pp`) | Nhân hai tỷ lệ biên từ hai arm/model khác nhau (`conesep/sprc base` × `sprc ss100%`), `0` chạy thực nghiệm (`Report_v2`: `0` lần). | **`CONFIRMED`** | Rút dự báo `48.4%`; KHÔNG lập pipeline retrieve→rerank hay retrain V06 (`deferred_out_of_scope`). |
| **`A12_delta_lin`** | `Synthesis L145`: `q_edit^T (e_edit(c) - e_edit(I_ref))` | Với `q_edit` & `I_ref` cố định và không có chuẩn hóa/phi tuyến phụ thuộc `c`, `-q_edit^T e_edit(I_ref)` là hằng số → thứ hạng y hệt `q_edit^T e_edit(c)`. | **`CONFIRMED`** | Sửa mô tả toán học trong `CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md` (chỉ rõ điều kiện phá bất biến: chuẩn hóa/phi tuyến/cross-attn). |
| **`A12_unsigned_dot`** | `Synthesis L17,40,47,157,175,230` (`L175`: `"tích vô hướng không dấu"`) | Inner product/cosine có dấu (`[-1, 1]`), sai sự thật; biến Pareto trên 3 arm fine-tune thành định lý bất khả biểu diễn. | **`CONFIRMED`** | Xóa `"tích vô hướng không dấu"`, đặt lại thành trade-off thực nghiệm dưới InfoNCE. |
| **`A12_ep1_scene1`** | `Synthesis L51`: `"12/16 mô hình khóa Scene@1 ngay từ Epoch 1"` | `train_arms.py:149` thực chất kiểm tra `ep1["R@10"] >= 0.90`; `benchmark_runs` thiếu ep1 `Scene@1` (`V06` mới log trực tiếp: `95.45% / 79.33% / 24.69%`). | **`CONFIRMED`** | Tách `epoch_1_val_r10_ge_090_proxy` khỏi direct V06 ep1 `Scene@1`. |
| **`A12_100pct_clean`** | `Synthesis L6,182`: `"kiểm toán sạch 100%!"`, `"0 errors / 0 warnings"` | Bỏ qua `E18 awaiting_human (0/181)`, `V07 PP corpus_test`, `E16 corpus_test`, E04 `p_onesided`, `0` `.pt` V06. (`Report_v2 L8` có báo trung thực `awaiting_human`.) | **`CONFIRMED`** | Thay bằng trạng thái đa chiều minh bạch trong `coverage_matrix_v3`. |
| **`A12_navit`** | `Synthesis L159`: `Qwen2-VL-2B` NaViT giải quyết nút thắt 224px cho `F08/F09/F10` | Không có kết quả E11/NaViT trên GME (`DONE.json` khóa `224x224`, `max_image_tokens=64`). Counter-note: báo cáo v2 không nhận GME-2B đã giải quyết OCR/count ở phần thực đo. | **`PARTIALLY_CONFIRMED`** | Đánh dấu giả thuyết chưa kiểm chứng trong `CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md`. |
| **`A12_v06_reuse`** | `Synthesis L209`: `"lấy ngay hai checkpoint có sẵn từ V06"` | `0/63` `best_dev_ckpt` `.pt` tồn tại trên disk (`A11d_ckpt`). | **`CONFIRMED`** | Đánh `deferred_out_of_scope` cho đề xuất 2-stage PoC dùng V06 ckpts; dùng Job 3a E05 minimal `K=50` thay thế. |
| **`A12_gme_protocol`** | `v07_gme_pinpoint.json` chỉ chạy `corpus_test (8,609)` vs panel `corpus_full (109,598)` | `corpus_scope = "corpus_test"` (`n=8,609, noref_mAP@10=0.3497, 409.38s`). Env `gme_v2` (`py 3.12.11, torch 2.11, transformers 4.51.3`) + HF snap `9cfa6413f704` (`8.85 GB`, `16` files) + [v07_gme.py](../../../probes_v2/v07_gme.py#L945-L1088) `--pp-scope corpus_full` sẵn sàng; `119 GB` trống. | **`CONFIRMED`** | Chạy **GPU Job 1** (`v07_gme_pinpoint_full`, ~45 min) trên `109,598` ảnh, xuất embeddings fp16 + JSONL + E05/E09/E13 + parity `corpus_test`. |
| **`A12_early_fusion_confound`** | `Report_v2 L245` & `Synthesis L78` quy công thắng lợi V07 cho early-fusion / bỏ Q-Former 32 token | Chưa kiểm soát khác biệt dữ liệu pretrain đa nhiệm, dung lượng 2B vs 100M–400M và instruction prompts. | **`CONFIRMED`** | Định vị V07 là đối chứng hệ thống zero-shot (`system-level counterexample`), không quy nhân quả thuần kiến trúc. |
| **`A12_orig_provenance`** | Sai lệch 6 báo cáo gốc (`20261125`) ↔ `F01–F29` (`F26`, `F06`, `F13`, cơ chế không F-ID, 11 sửa suite) | Kiểm chứng đầy đủ ở Mục 3 trên. | **`CONFIRMED`** | Giữ truy nguyên đầy đủ 12 nhóm ↔ `F01–F29` và công bố mọi sai lệch trong `CIR_FAILURE_STATUS_F01_F29_V3.md`. |
