# Kế Hoạch Sửa Chữa, Khóa Giao Thức & Phân Bổ Job v3 (`REPAIR_PLAN_V3`)

> [!IMPORTANT]
> **Khóa định danh & thư mục đầu ra v3 (`Pre-Execution Governance Lock`):**
> - **`run_id`:** `20261201_repair_v3` | **`protocol_version`:** `v3.0`
> - **Nhánh & Commit xuất phát:** `research/cir-failure-workbench` | `HEAD = base_commit = 41394d8f96431fac84a7f9814826fbec254196d8` (sau pipeline v2 `e38caf1ecc0bcf7bfedfc381e596fd2757d328c4` và v1 `e1638a9b55654b1ff890939162858c0f105d6290`).
> - **`output_code`:** `` `workbench/probes_v3/` `` *(mới hoàn toàn; không sửa bất kỳ file nào trong `` `workbench/probes/` `` hay `` `workbench/probes_v2/` ``)*
> - **`output_artifacts`:** `` `workbench/artifacts/probe_runs/20261201_repair_v3/` `` *(giữ nguyên 100% artifact v1/v2)*
> - **`output_docs`:** `` `workbench/docs/reviews/20261201-cir-failure-validation-v3/` ``
> - **Tiền điều kiện bắt buộc:** Mọi thay đổi bám sát kết quả kiểm chứng trong [AUDIT_VALIDATION_V3.md](AUDIT_VALIDATION_V3.md) và [artifact_inventory_v3.md](artifact_inventory_v3.md). Bộ test `T01–T22`, smoke test CLI và kiểm tra save/load/recompute phải PASS **trước** khi chạy bất kỳ job GPU lớn nào (`Jobs 1–3`).

---

## 1. Khóa Thiết Kế & Phạm Vi Suy Luận (6 Hạng Mục Bắt Buộc — Mục 2.2)

### 1.1. Query/Ref/Candidate IDs, Candidate Banks, Splits, Nguồn Nhãn & Quy Tắc Loại Trừ
- **Tập chuẩn kế thừa từ [run_manifest_v2.json](../20261129-cir-rerun-v2/run_manifest_v2.json):**
  - **EDIR (`70_10_20_seed42`):** `train=3,500`, `val=497`, `test=1,003` (`test_qids_sha256: d932f0d1...88c2`), `corpus_full=28,645` (`corpus_ids_sha256: e7598ffa...05f1`), `0` scene overlap train/val/test.
  - **PinPoint (`70_10_20_seed42`):** `train=4,724`, `val=679`, `test=1,337` (`test_qids_sha256: 663a1e70...ee54`), `corpus_test=8,609` vs `corpus_full=109,598` (`corpus_full_ids_sha256: 2a0922d9...b83f`), `test_pos_equals_ref=11`, `ref_in_corpus_full=1,337`.
  - **FashionIQ (`val`):** `6,016` queries (`dress=2,017, shirt=2,038, toptee=1,961`), `15,415` ảnh gallery duy nhất (`img_overlap_train_val=0` trong từng category, `cross_cat_overlap_train_val_imgs=811`).
- **Candidate Banks khóa trước cho nhãn người & reaggregation:**
  - `E08 EDIR`: `75 dev + 139 test` (bao trùm đầy đủ `85` query thuộc `v04_one_viol_den` trong v2), lưu toàn bộ `pool_ids` (`1` pos + `5` siblings = `6` ảnh/query).
  - `E08 FIQ`: `88` episodes (chia train/dev/heldout có phân tầng theo `(attr_A, attr_B, category)` thay cho lát cắt `[:44]/[44:]` không phân tầng), lưu đủ `4` state `["00", "10", "01", "11"]`.
  - `E09/F26 PinPoint`: `88` episodes (`32` `ref_id` duy nhất). **Quy tắc loại trừ khóa trước:** gắn cờ tách riêng `8/88` (`query_00626..659`) thuộc `Context Fit` có nội dung chuyển đổi sang Home Decor/pillow/cushion/light khỏi claim bảo toàn danh mục thời trang, và tách các `neg[0]` thiếu/lệch `l1_interest` (`68/88`) khỏi chân trị xác minh.
- **Holdout V03 khóa trước (`edir_v03_holdout`, `n=120`):** Rút ngẫu nhiên có hạt giống khóa (`seed=20261201`) **chính xác `1` query / `1` scene (`stem_base`)** từ **`710` scene (`739` query)** *(1,003 test query / 958 scene trừ 248 scene đã loại của v1 `e04_f28` + v2 `v03_test`)* thuộc `EDIR test` hoàn toàn rời rạc với cả `test_v03 (n=120, 120 scenes)` lẫn `v1 e04_f28 (n=132)` trước khi chạy mô hình hoặc nhìn score mới. Không thay đổi tập chính hoặc tập dự phòng sau khi xem kết quả.
- **Nguồn nhãn & Cấm sinh GT nhân tạo:** Tách bạch `human_verified`, `official_benchmark_qrels`, `proxy_clip_or_regex`, và `synthetic_test_only`. Tuyệt đối không dùng LLM/VLM/coding agent giả làm người chấm hoặc quyết định tie ngữ nghĩa (`Mục 3.1`). Mọi loại trừ đều ghi vào `exclusion_reason` ledger.

### 1.2. Estimand Chính Xác Cho Từng Metric
- Tách rạch ròi giữa:
  - **Micro per-pair / per-episode** (ví dụ `E05` `1,003` hoặc `450` / `1,337` cặp; `V04 1-viol` cặp vs episode),
  - **Macro per-query** (`E01` tangent geometry trên multi-positive; `V04` trung bình theo episode để query nhiều candidate không lấn át),
  - **Macro combination / category** (`V05` 4 tổ hợp unseen + leave-one-combination-out; FashionIQ 3 category),
  - **Median qua `16` cấu hình panel** (không ghép thành một tổng `k/n` giả khi mẫu số hoặc protocol khác nhau),
  - **Weighted Horvitz-Thompson (`E18`)** trên mẫu xác suất `130` mục có trọng số nghịch đảo xác suất chọn, tách riêng khỏi `51` mục `case_study`.

### 1.3. Primary Contrasts, Metrics, Tie Rules, Seeds & Ngưỡng Thực Tiễn
- **Tie rule:** `eps_tie = 1e-5` làm chuẩn chính (độ nhạy `{0.0, 1e-5, 1e-4}`), xếp hạng tất định `(-score, candidate_id)`, công bố song song non-tie, optimistic và pessimistic.
- **Family kiểm định & FDR:** `E04` sử dụng cùng family `212` phép kiểm định; sửa BH-FDR (`alpha = 0.05`) để đọc đúng `p_perm_empirical` (`(1 + b) / (B + 1)`), tách rõ hai null: `fixed_predictor_group_perm (B=999, p_min=0.001)` và `full_pipeline_refit_perm (B=99)`.
- **Ngưỡng hiệu ứng thực tiễn:** Giữ nguyên bảng `practical_effect_thresholds` của [run_manifest_v2.json](../20261129-cir-rerun-v2/run_manifest_v2.json#L25-L31), đặc biệt **`F14_same_scene_vs_matched_other_min = 0.02` (`2.00 pp`) áp dụng nghiêm ngặt cho contrast F14** (nơi ConeSep `+1.496 pp < 2.00 pp`, SPRC `-1.728 pp`), **không** tự ý áp dụng ngưỡng `2 pp` cho các metric khác có thang đo riêng (`V03_full_gallery_delta_min = 0.005`, `F29_net_gallery_gain_min = 0.01`, `F04_cond_drop_min = 0.05`, `F04_v04_min_over_mean_gain_min = 0.02`).

### 1.4. Cỡ Mẫu Theo Nhóm Độc Lập & Nguyên Tắc Khóa Trước
- Bootstrap / cluster CI luôn tôn trọng đơn vị độc lập thực: `stem_base` (EDIR), `ref_id` / `group_id` (PinPoint, FIQ).
- Với `V05` chỉ có **`4` tổ hợp unseen** (`20` episodes/combo): **không** dùng bootstrap `n_groups=80` để suy rộng; báo cả 4 điểm từng tổ hợp + macro combo + leave-one-combination-out (LOO).
- `E16` `Vehicles (n=24, 5 refs)` & `Animals (n=71, 17 refs)`: giữ đúng giới hạn wraparound trong báo cáo đọc-chỉ, không báo IID 12-batch CI như 12 batch độc lập.

### 1.5. Phân Biệt Chặt Chẽ 3 Cấp Bằng Chứng
1. **`reanalysis_of_seen_test`:** Toàn bộ tái tính trên tập test đã biết của v1/v2 (`E05` 48 JSONL, `E04` 156 `.npz`, `E13` 30 JSON, `V06` 63+36 JSON, `E16` 21 JSON đọc-chỉ, `V05` 4-combo LOO).
2. **`diagnostic_enriched_sample`:** `test_v03 (n=120)` vì chứa `60/120` từ `v1 e04_f28` (`chbm/bhcm`) + `q1665`.
3. **`independent_confirmation`:**
   - `edir_v03_holdout (n=120)`: độc lập hoàn toàn với chọn mẫu/giả thuyết của `v1 e04_f28` và `test_v03` (cùng ở cấp EDIR `test` đối với checkpoint nền đã huấn luyện từ trước — được khai báo tường minh).
   - `V07 GME-2B PinPoint corpus_full (109,598)`: đánh giá zero-shot lần đầu trên toàn bộ protocol 109k của panel.

### 1.6. Tách Bạch Giao Thức (`Protocol Separation`)
- **FashionIQ:** tách riêng `raw` vs `ref_excluded`, giữ cờ `mtst_ptha = cirr_to_fiq_transfer_only`, `limn/clvcnet = 3-ckpt per-cat`, `habit/intent/conesep = noisy_20pct`, `airknow = noisy_50pct`.
- **PinPoint:** tách riêng `corpus_test (8,609)` vs `corpus_full (109,598)` và `raw` vs `NoRef` (`11` test pos trùng ref). **Cấm tuyệt đối** gộp `GME corpus_test` vào bảng `16-model corpus_full`.
- **EDIR:** tách rõ `workbench (28,645)` vs `paper (178,645)`.

---

## 2. Bảng Luận Chứng Từng Job Được Giữ Lại (Mandatory Job Justification Table — Phạm vi đã chốt)

> Tuân thủ `AGENTS.md`: tối đa **1 GPU job tuần tự tại một thời điểm** (`workbench/envs/gme_v2/bin/python` cho Job 1, `workbench/envs/ctl312h/bin/python` cho Jobs 2–6), CPU chạy **`<= 8` threads** (dưới giới hạn nửa máy `10` threads). **Không** chạy job nào không trả lời được một câu hỏi phân định giả thuyết chưa được giải đáp.

| `job_id` | Claim / Failure ID | Điều chưa phân định | Contrast cần đo | Vì sao artifact cũ chưa đủ | Đầu ra sẽ thay đổi đánh giá failure ra sao | Ngân sách tài nguyên | Trạng thái |
|---|---|---|---|---|---|---|---|
| **`GPU_Job_1`** (`v07_gme_pinpoint_full`) | `A12_gme_protocol`, `F29`, `F12`, `F13`, `F26`, `F02` | Liệu generalist `GME-2B` zero-shot có giữ được ưu thế trước `score_add_dev` khi mở rộng PinPoint từ `corpus_test (8,609)` lên đủ `corpus_full (109,598)` giống 16 model panel? | `GME corpus_full (109,598)`: `multimodal` vs `score_add_dev` vs `score_add_50` (`raw` & `NoRef mAP@10`, `R@1`, `RefCopy@1`); `E05/F29` per-query; `E09/F26` raw 4-cand scores; `E13` 3 contrasts trên cached embeddings; `E05` minimal `K=50` shortlist; **kiểm tra parity** với `v07_gme_pinpoint.json` trên slice `corpus_test (8,609)` | `v07_gme_pinpoint.json` chỉ chạy `corpus_test (8,609)` (`409s`) và không lưu `.npy` embedding cache hay per-query JSONL (`0` embedding trên disk) | Đưa `V07 GME-2B` về **cùng protocol `109,598`** với 16 specialist: xác nhận hoặc bác bỏ thắng lợi `3/3` của GME ở F29, đo F26/RefCopy & E13 routing trên 109k | **~45 min**, `1 GPU` tuần tự (`gme_v2`, HF `9cfa6413f704`), lưu fp16 gallery emb (`~336 MB`) + JSONL | `queued_in_scope` |
| **`GPU_Job_2`** (`v03_mechanism_and_holdout`) | `A08`, `A09a`, `A09b_clip_iou_ci`, `F28`, `F29` | (1) Can thiệp **thật** vào internal Q-Former query tokens (`top-4 mask`) có tái tạo sụt giảm khác sham hay hiệu ứng v2 chỉ đến từ gallery score-order? (2) Kết quả V03 (`vis_zero`, `ROI oracle/CLIP`, `internal/gallery token`) có lặp lại trên holdout rời rạc `edir_v03_holdout (n=120)` với CI theo scene? | Trên **cả** `test_v03 (n=120, diagnostic_enriched)` và `edir_v03_holdout (n=120, independent_confirmation)` cho `sprc`, `conesep` (BLIP-2) & `clip4cir` (đối chứng): `baseline`, `hook_noop` (parity `<1e-6`), `internal_qformer_top4_mask` + `internal_qformer_sham_rand4`, `gallery_token_score_order_ablation` + `sham`, `roi_oracle/sham`, `roi_clip/sham`, `vis_zero` | `v03_causal_v2.json` chỉ có summary trên `test_v03` chồng `60/120` v1, không hook internal Q-Former, không có per-query records/CI/TOST | Phân định dứt khoát giả thuyết Q-Former capacity (`internal query token` vs `gallery score-order`), xác nhận độc lập trên `120` scene sạch và cung cấp paired CI cho ΔR@1 / ΔFWS_R@1 / Δmargin của F28 | **~5 min**, `1 GPU` tuần tự (`ctl312h`), lưu per-query JSONL + source-group CIs + hook parity diagnostics | `queued_in_scope` |
| **`GPU_Job_3`** (`e05_minimal_shortlist_and_locked_banks`) | `A01d`, `A02b`, `A02e`, `A07a`, `A12_484`, `F29`, `F04`, `F26` | **3a:** Trên EDIR (`n=1,003`), tái tính minimal shortlist `K=50` với per-query IDs/ranks, `score_add_compat_dev` rerank và `same_score_control` parity ở `clip4cir`, `conesep`, `sprc` ra sao? **3b:** Lưu đủ float scores (`atomic_scores`, `joint_scores`, `candidate_ids`) trên bank khóa `E08 EDIR (75+139)`, `E08 FIQ (88)`, `E09/F26 PP (88)` cho mọi model panel tương thích | **3a:** `fusion_top50` + `score_add_top50` reranked by `fusion`, `score_add_dev`, `score_add_compat_dev`, `same_score_control` (không sweep K, không chèn pos, giữ đủ miss). **3b:** Raw float score arrays per episode trên 3 bank khóa | `e05_v2.json` chỉ lưu scalar tổng hợp `shortlist_vs_rerank` (thiếu per-query & `same_score_control`); `e08_v04_v2.json` & `e09_v02_v2.json` lưu **`0` float scores** (`A02e`, `A07a`) | **3a** cho CI & parity sạch cho giải thích shortlist-vs-scorer của F29 (thay thế hẳn phép nhân `48.4%`). **3b** khóa toàn bộ score cần thiết để khi có nhãn người từ `E18/Job 6`, lệnh `import-labels -> validate -> aggregate` chạy **0 GPU call** | **~6 min** (`~2m` 3a + `~4m` 3b), `1 GPU` tuần tự (`ctl312h`) | `queued_in_scope` |
| **`CPU_Job_4`** (`e04_fdr_recompute`) | `A11a`, `F01`, `F04`, `F08`, `F09`, `F10`, `F23`, `F24`, `F25`, `V01` | Sửa BH-FDR trên đúng permutation p-value và tăng độ phân giải `B` có giữ các kết luận `E04/V01` không, và bao nhiêu trong `212` ô còn ý nghĩa khi xét both fixed-predictor (`B=999`) và full-pipeline refit (`B=99`)? | Diff `BH(p_onesided)=201/212` vs `BH(p_perm_empirical K=25)=198/212`; **`fixed_predictor_group_perm (B=999, p_min=0.001)`** trên `212` ô; **`full_pipeline_refit_perm (B=99)`** trên các probe mục tiêu (`F09` pre/post, `F23` gaze, `V01` FIQ, `F01/F08/F10` đại diện) | `e04_probes_v2.json` trộn `p_onesided` vào BH-FDR với `K=25` không đủ phân giải `p < 0.0385` (`A11a`) | Chốt chính xác số lượng reject theo BH-FDR chuẩn permutation, phân biệt rõ null kiểm định fixed predictor vs full pipeline refit | **~3 min**, `<= 8 cores` CPU (`ctl312h`), dùng `156` `.npz` có sẵn (`0` GPU) | `queued_in_scope` |
| **`CPU_Job_5`** (`recompute_core_v3`) | `A01–A12` (tất cả phần tái tính không cần GPU) | Tái tính từ raw records & chuẩn hóa diễn giải cho: `E05` (`48` JSONL + GME EDIR), `E13` (`30` JSON), `E16` (100% READ-ONLY audit), `V06/E17` (all-sibling caliper support `1,066/3,500`, SMD, `2 pp` threshold check, rename `epoch_1_val_r10_ge_090_proxy`, direct ep1 `Scene@1`, stochastic-repeat scope), `E08/V04`, `E09/F26`, `E15`, `V05` (`4-combo LOO`) | Paired group CIs E05, exact rescue/harm/tie identities; 3 contrast E13; read-only wraparound & arm comparability E16; all-sibling `0.04/0.06/0.08` caliper SMD EDIR; 4-combo LOO sensitivity V05; tách GT vs proxy E15 & F26 | Báo cáo v2 còn lỗi diễn giải (`F13`, `F26 2-3x`, `ConeSep 2pp`, `90.8% non-identifiable`, `n_groups=80`, `overlap=0`, `R@10 ep1`) dù raw JSON/JSONL có sẵn | Cập nhật trực tiếp verdict & CI đúng cho `F29`, `F04`, `F14`, `F13`, `F17`, `F18`, `F26` từ dữ liệu đã đo | **~1 min**, `<= 8 cores` CPU (`ctl312h`), `0` GPU | `queued_in_scope` |
| **`CPU_Job_6`** (`unified_blind_pack_and_v05_repair`) | `A02`, `A04–A07`, `A11c`, `Mục 3`, `F04`, `F05`, `F17`, `F19`, `F21`, `F26` | Cần hạ tầng chấm mù thống nhất không rò rỉ + code sửa V05 ontology/multi-positive loss/cluster-CI sẵn sàng để nhập nhãn người thật mà không đụng tới GT giả | Package mù thống nhất (`E18 181` + `E08 EDIR/FIQ` + `E09/F26` + `V05` + `E15` unverified negs) tách rời `unblind_key`; `RUBRIC_V3.md`; CLI `import-labels -> validate -> aggregate` & `recompute-only` kiểm thử trên fixture + lát thật; code V05 mới + unit test (`T07, T10, T11`) | Gói `E18` cũ chỉ có `181` mục chưa phủ candidate banks của `E08/E09/V05/E15`; code V05 cũ gộp `sleeve+pattern`, `38` synonym leaks, single-`pos_id` `fn_mask` | Mở khóa quy trình chấm người chuẩn (`awaiting_human` cho kết luận semantic & retrain V05 chính thức theo Mục 3.2 L142) | **~1 min**, CPU (`ctl312h`), `0` GPU; retrain V05 **giữ `awaiting_human`** | `queued_in_scope` |

---

## 3. Các Hạng Mục Loại Bỏ Khỏi Phạm Vi (`deferred_out_of_scope` — ZERO Execution)

Theo phần **Phạm vi đã chốt** của prompt v3, các nhánh sau bị **đình chỉ thực thi tuyệt đối** trong đợt `20261201_repair_v3` (chỉ audit/re-interpret dữ liệu cũ nếu có, không làm giảm giá trị các failure tương ứng khi chưa đo xong):

| `deferred_id` | Hạng mục bị loại khỏi phạm vi chạy | Lý do hoãn theo Phạm vi đã chốt | Ảnh hưởng & Ghi nhận trong báo cáo v3 |
|---|---|---|---|
| `E16_NEW_JOBS` | Mọi lượt train/grad/eval mới cho E16 (`PCGrad`, `balanced`, `single-domain`, thêm batch/seed, hoặc mở `corpus_full`) | E16 không còn là experiment cần chạy bổ sung (Mục 10.2) | Chỉ audit/reaggregate dữ liệu cũ (`CPU Job 5`); giữ `F18` đúng phạm vi `corpus_test`, không kết luận xung đột domain đã bị bác bỏ |
| `STANDALONE_RETRIEVE_RERANK` | Dựng/chạy pipeline `retrieve→rerank` riêng, K-sweep, đo latency, hay retrain khôi phục V06 ckpt để kiểm chứng mốc `48.4%` | Bị cấm trực tiếp ở bảng Phạm vi đã chốt L28 & Mục 11.1 L372 | Rút dự báo `48.4% / +10 pp` không có căn cứ (`A12_484`); giữ diagnostic tối thiểu `K=50` trong E05 (`GPU Job 3a`) |
| `V06_HISTORICAL_MATRIX_COMPLETION` | Chạy nốt phần còn thiếu của ma trận `63 EDIR + 36 PP + 18 E16`, các model ngoài `clip4cir/conesep/sprc`, thêm liều hay mở rộng ngoài caliper `322` | Không hoàn tất ma trận lịch sử chỉ để lấp ô trống (`Mục 9.2 L306`) | Các ô chưa chạy giữ `deferred_out_of_scope`; báo cáo F14 giới hạn trên common support đã đo |
| `E13_ROUTER_TRAINING` | Huấn luyện router phân loại category mới | Phạm vi đã chốt L22 | Tái phân tích 3 contrast E13 từ score cũ + GME `corpus_full` |
| `E14_NEW_SWEEPS` | Mở sweep CSLS / centering / ZCA mới | Phạm vi đã chốt L22 | Reuse kết quả non-transductive v2 |
| `E10_E11_SWEEPS` | Sweep crop / resolution / token | Phạm vi đã chốt L21 | Reuse E10/E11 v2; chỉ thêm hook nội bộ có mục tiêu trong V03 (`GPU Job 2`) |
| `V04_LEARNED_HEAD_RACE` | Cuộc đua train thêm các learned combiner head cho V04 | Phạm vi đã chốt L20 | V04 chỉ so `mean`, `min`, `soft-min` cố định |
| `V07_MODEL_PROMPT_ZOO` | Thêm generalist MLLM khác (`GME-7B`, `VLM2Vec`, `MM-Embed`) hoặc prompt zoo | Phạm vi đã chốt L26 | Giữ duy nhất `gme-Qwen2-VL-2B-Instruct @ 9cfa6413f704`, bổ sung `PinPoint corpus_full` (`GPU Job 1`) |

---

## 4. Bản Đồ Kiểm Thử Bắt Buộc Mục 13 (`T01–T22`) Trước Job Lớn

Mỗi module mới trong `` `workbench/probes_v3/` `` phải kèm bộ kiểm thử tự động chạy **live** bằng `workbench/envs/ctl312h/bin/python` trước khi dispatch `GPU Jobs 1–3`, ánh xạ đủ `22` case bắt buộc tại Mục 13 (`UT01–UT15` kế thừa có kiểm chứng từ [test_logic_v2.py](../../../probes_v2/test_logic_v2.py) và bổ sung/nâng cấp cho các phần sửa v3):

| Test ID | Mô tả bắt buộc theo Mục 13 | Kế thừa / Nâng cấp từ `v2` | Module v3 kiểm chứng | Job mở khóa |
|---|---|---|---|---|
| **`T01`** | Positive thứ 11 tốt nhất; đảo thứ tự qrels không đổi kết quả | Kế thừa `UT01` (verified live) | `v3_metrics_core` | Baseline / E01 |
| **`T02`** | Multi-positive, ties theo global ID, ref trùng positive, missing images & denominator đúng protocol | Mở rộng `UT01/UT03` cho multi-pos + `exclude_ref` + missing guard | `v3_metrics_core`, `v07_gme_v3` | Job 1, Job 3 |
| **`T03`** | Positive-preserving subset monotonicity; ví dụ E13 `oracle−random` âm nhưng `oracle >= full` | Mở rộng `UT14` kiểm tra cả 3 contrast E13 (`oracle−full >= 0` & `oracle−rand < 0`) | `v3_e13_recompute` | Job 1, Job 5 |
| **`T04`** | Gallery prefixes lồng nhau & rank monotonicity dưới fixed scorer/tie | Kế thừa `UT02`, `UT13` | `v3_metrics_core` | Reuse E03 |
| **`T05`** | Fusion rescue/harm identity `Acc(F)-Acc(B)==(rescue-harm)/N`; tie không bị giấu trong wrong | Kế thừa `UT03` + group-CI check | `v3_e05_recompute` | Job 1, Job 3a, Job 5 |
| **`T06`** | Hai ref có valid sets chồng lấn: cùng đáp án không tự là lỗi; disjoint mới bắt buộc đổi | Kế thừa `UT04` | `v3_metrics_core` | Reuse E06 |
| **`T07`** | Áo `printed + long_sleeve` không tự là negative cho `long_sleeve`; missing caption không tự `absent` | **MỚI** (vá `A04a`) | `v3_v05_split_ontology` | Job 6 |
| **`T08`** | E08 atomic chọn valid candidate khác designated target (`a_ij in A_ij`) vẫn đúng; `ANY/ALL` tách biệt; `drop_any == drop_A + drop_B - drop_both`; xử lý `unknown` riêng | Nâng cấp `UT06` (vá `A02b`) | `v3_e08_valid_set` | Job 3b, Job 5, Job 6 |
| **`T09`** | V04 ví dụ bù trừ **3 clause** `(0.99,0.99,0.20)` vs `(0.70,0.70,0.70)` & soft-min ổn định số học (không overflow/underflow với logit cực trị `±1e4`) | Nâng cấp `UT07` (vá `A03_arith` + numerical stability) | `v3_v04_aggregators` | Job 3b, Job 5 |
| **`T10`** | V05 phát hiện held-out combination dù caption không nhắc (synonym `"longer sleeves"`), `unknown` không chứng nhận zero leakage, `combination_id` bất biến theo episode | Nâng cấp `UT12` (vá `A04b_synonym_leak`, `A06a`) | `v3_v05_split_ontology`, `v3_v05_stats` | Job 5, Job 6 |
| **`T11`** | Loss atomic xử lý multi-positive khác ID, preservation và `unknown` đúng ma trận relevance (không đẩy valid candidate khác ID) | Nâng cấp `UT10` (vá `A05`) | `v3_v05_multipos_loss` | Job 6 |
| **`T12`** | F26 cùng keyword/opposite-`l1_interest` không tự cấp verified semantic label; đổi category được yêu cầu (`Context Fit` → Home Decor) không là lỗi preserve | **MỚI** (vá `A07a`) | `v3_f26_audit` | Job 3b, Job 5, Job 6 |
| **`T13`** | `hook_noop` parity (`<1e-6`); internal token mask đúng tensor Q-Former query; gallery fifth-order scorer không được gọi thành internal token ablation | **MỚI** (vá `A09a`) | `v3_v03_hooks` | Job 2 |
| **`T14`** | `Scene@1` không lấy `R@10` proxy; `ForcedWithinScene_R@1` và `CondR@1_given_Scene1` khác mẫu số | **MỚI** (vá `A10c`) | `v3_v06_e17_audit` | Job 5 |
| **`T15`** | E04 BH đọc đúng `p_perm_empirical` của family; test ledger nhỏ tính tay khớp tuyệt đối; hoán vị không xé group không hợp lệ | **MỚI** (vá `A11a`) | `v3_e04_fdr` | Job 4 |
| **`T16`** | E16 phát hiện query IDs wraparound; thống kê không báo số unique bằng draws; seed-init pairing phân biệt `reset_to_init` vs per-seed head init | **MỚI** (vá `A10b`, `A11b`) | `v3_e16_readonly_audit` | Job 5 |
| **`T17`** | E15 nhiều positives: `absent` thay **hết** positives; `present`/`absent` cùng size; positive hạng >1 bị xóa nhưng top-1 score giữ nguyên | Mở rộng `UT08` | `v3_e15_audit` | Job 5, Job 6 |
| **`T18`** | Gói chấm mù không lộ GT/rank/model/stratum; chặn single-rater agreement; disagreement giữ `unresolved` không theo thứ tự CSV; chặn synthetic labels nhập vào production labels | Nâng cấp `UT09` (vá `Mục 3.2`) | `v3_blind_pack_and_import` | Job 6 |
| **`T19`** | `save -> load -> eval` checkpoint/head tái tạo output trong tolerance; lưu đủ record cho paired metrics; training resume không trộn config | **MỚI** (vá `A06b_persist`, `A11d`) | `v3_checkpoint_io`, `v3_v05_train` | Job 2, Job 3, Job 6 |
| **`T20`** | CLI filters (`--suite/--model/--dataset/--arm/--seed`) giới hạn thật job; resume idempotent; đổi cohort/label/protocol invalidate dependency, không ghi đè v1/v2 | **MỚI** (CLI & manifest guard) | `v3_cli_and_manifest` | Jobs 1–6 |
| **`T21`** | E05 minimal shortlist (`K=50`): không ép pos, không bỏ query shortlist miss; `same_score_control` giữ nguyên ranking; endpoint tính trực tiếp, không nhân hai tỷ lệ marginal | **MỚI** (vá `A12_484`) | `v3_e05_shortlist_diag` | Job 1, Job 3a |
| **`T22`** | Independent reducer tự phát hiện báo cáo có 1 headline cố tình sai trên fixture; coverage chặn `semantic_confirmed` khi còn `awaiting_human` / thiếu nhãn bắt buộc; kèm **smoke 1-vector (`clip4cir`) + đa-vector (`conesep`/`sprc`)** và verify CLI `import-labels` & `recompute-only` trên fixture + lát dữ liệu thật | **MỚI** (vá `A11d_verify`, `A12_100pct_clean`) | `v3_verify` & `v3_cli_and_manifest` | Gate cuối pha triển khai |

---

## 5. Trình Tự Thực Thi Khuyến Nghị Sau Khi Khóa Kế Hoạch

1. **Bước A (Code & Kiểm thử trước GPU):** Xây `` `workbench/probes_v3/` `` cho CPU Jobs 4–6 & GPU Jobs 1–3; chạy toàn bộ `T01–T22` (qua `workbench/envs/ctl312h/bin/python -m pytest`) + smoke test CLI (gồm `clip4cir` 1-vector và `conesep`/`sprc` đa-vector, plus `import-labels` & `recompute-only` trên fixture + 1 lát thật).
2. **Bước B (CPU Jobs 4, 5, 6 — không GPU, `<= 8` cores):** Chạy song song/tuần tự nhanh (~5 phút tổng) để khóa BH-FDR (`201` vs `198` vs `B=999` vs `B=99`), tái tính toàn bộ raw records E05/E13/E16/V06/E17/V05, và xuất gói chấm mù thống nhất + `edir_v03_holdout (n=120)`.
3. **Bước C (GPU Jobs 1 → 2 → 3 — TUẦN TỰ 1 GPU một lúc):**
   - `GPU Job 1` (`v07_gme_pinpoint_full`, ~45 min, env `gme_v2`)
   - `GPU Job 2` (`v03_mechanism_and_holdout`, ~5 min, env `ctl312h`)
   - `GPU Job 3` (`e05_minimal_shortlist_and_locked_banks`, ~6 min, env `ctl312h`)
4. **Bước D (Recompute & Báo Cáo v3):** Chạy `recompute-only` và `v3_verify` độc lập, kiểm tra hash/integrity toàn bộ artifact `` `20261201_repair_v3/` ``, rồi sinh bộ báo cáo v3 hoàn chỉnh (`CIR_FAILURE_VALIDATION_V3_REPORT.md`, `CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md`, `CIR_FAILURE_STATUS_F01_F29_V3.md`, `V2_TO_V3_DELTA.md`, `coverage_matrix_v3`, `CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md`, `run_manifest_v3`).
