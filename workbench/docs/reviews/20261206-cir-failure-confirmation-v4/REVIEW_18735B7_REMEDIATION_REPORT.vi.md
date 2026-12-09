# BÁO CÁO KIỂM CHỨNG ĐỘC LẬP & KHẮC PHỤC PHẢN BIỆN COMMIT `18735b7` (`v4.0` → `v4.1`)

- **Commit đối chứng gốc (`v4.0`):** `18735b7e9b21d49ab90e26a16ab991a45ae6ab2f` trên nhánh `research/cir-failure-workbench`
- **Bản chụp giữ nguyên đối chiếu:** [`baseline_18735b7/`](baseline_18735b7/) (`FINAL_STATUS.json`, `failure_status_F01_F29_v4.json`, `table_a_native_adapter.csv`, `parity_summary_v4.json`, `j07_probes_table.csv`, `j07_probes_summary.json`, `j12_v06_aggregate_summary.json`, `j13_e16_aggregate_summary.json`, `j14_weak_data_summary.json`)
- **Nguyên tắc kiểm định:** Kiểm tra trực tiếp mã nguồn + artifact trên đĩa trước khi kết luận; tách bạch tuyệt đối giữa **Kết quả kế thừa (`18735b7`)**, **Kết quả tính lại trên CPU**, và **Thí nghiệm chạy mới trên GPU**; giữ nguyên toàn bộ cổng nhãn người (`0` nhãn LLM, `0` biến thiếu dữ liệu thành `PASS`, `0` giả lập hash hồi tố cho checkpoint đã xóa).

---

## 1. Bảng tổng hợp kết luận 7 điểm phản biện

| Điểm | Nội dung phản biện | Kết luận kiểm chứng | Loại công việc thực hiện | Verdict trước (`v4.0 @ 18735b7`) | Verdict sau (`v4.1`) | Blocker còn lại |
|---|---|---|---|---|---|---|
| **1** | `J01` mới kiểm batch/chunk qua `ModelHandle`, chưa phải native↔adapter độc lập | **`confirmed`** | Sửa `j01_parity.py` + **chạy mới GPU** (`3m25s`) | Gắn nhãn Bảng A `native_adapter` dù chỉ kiểm `bs1/shuf/chunk/fp64` | **Tách 2 lớp:** `12/12` native upstream vs `ModelHandle` đạt `0` non-tie swaps, `top10_overlap=1.0` | Không |
| **2** | Mô tả sai khởi tạo `clip4cir` trong `J12` là "đã fine-tune ở init" | **`confirmed`** | Kiểm toán `train_arms.py` + sửa metadata & báo cáo | Mô tả sai "vốn đã fine-tune ở init" | Sửa thành **`CLIP RN50x4` pretrained + `Combiner` khởi tạo ngẫu nhiên mới** (`dynamic_scalar ≈ 0.5`) | Không |
| **3** | `J12`/`J13` thiếu paired cluster CI, biến thiên seed; cổng `F14` chỉ nhìn mean | **`confirmed`** | Thêm `compute_two_way_paired_stats`, chặt `_j12_passes_2pp` + **recompute CPU** từ per-query JSONLs | `F14: confirmed_in_scope` (chỉ kiểm mean >= +2pp) | **`F14: qualified`** (chỉ `1/3` đạt query CI + seed `t_95%` CI); `F18: qualified_domain_pair_tested` (cảnh báo Domain B `g=10`) | Cần ổn định seed trên kiến trúc 2 lượt (`sprc`) & thêm cụm Domain B |
| **4** | `J07` chưa đủ chứng minh `LayerNorm` mất thông tin; thiếu controls/pooling/stats | **`confirmed`** | Sửa `j07_probes.py` (`LAYER_METADATA`, `B=20` balanced perm, cluster CIs, BH-FDR) + **recompute CPU** (`2m48s`) | Quy kết `L5→out` bị `LayerNorm` làm phẳng; `B=5` rounding perm; không CI/BH-FDR | **Thu hẹp thành quan sát mô tả** (`no LayerNorm ablation`; `L5→L11` `10/12` BH-FDR sig cùng gộp; `L5→out` dính nhiễu gộp `[CLS]` + `PCA-256`) | Chưa có ablation `LayerNorm` / visual-truth nhãn người |
| **5** | `_state_hash` chỉ băm 4096 byte đầu mỗi tensor | **`confirmed`** | Sửa `_state_hash` băm đủ tên+shape+dtype+toàn bộ bytes (`bfloat16`-safe) + test **`T9`** | Hash cắt `[:4096]`, bỏ qua `shape`/`dtype` | Băm toàn bộ tensor cho lượt chạy mới; ghi rõ `legacy_first_4096_bytes_only` cho `18735b7` | Checkpoint trung gian `18735b7` đã xóa trên đĩa nên không hash lại hồi tố |
| **6** | `J14` chưa đọc nhãn mới; `J11` chưa nối đủ LOO/resume qua entry point thật | **`confirmed`** | Hoàn thiện `j14_weak_data_probes.py` `--direct-labels-path` & `j11_v05_train.py --mode train_official` LOO+resume + **re-run `J14` CPU** + test **`T10`, `T11`** | `J14` hardcode `blocked_labels`; `J11` chỉ chạy 1 split `train_single → test_unseen` không `resume_checkpoint` | Đường thực thi CLI hoàn chỉnh và đã kiểm chứng qua proxy-refusal & resume liên tục | Vẫn **`blocked_labels`** thật vì thiếu `validated_labels_v3.json` và nhãn trực tiếp `F23/F09/F24/F21/F13` |
| **7** | Lệch report/status/counts & thiếu evidence + trình tái tính cho reviewer | **`confirmed`** | Sửa `evidence.py`, `j16_finalize.py`, thêm [`verify_v4.py`](../../../probes_v4/verify_v4.py), xuất `45` tệp (`2.47 MiB`) gồm `.jsonl.gz` + test **`T12`, `T13`** | Lệch typo `14→16`, `29/29` vs `31/32`, denominator v3 cũ trên `F08`/`F14`/`F18`, không có `.jsonl.gz` & reducer | Đồng bộ toàn phần (`n_worker_jobs=31`, `n_total_dag_jobs=32`), **`verify_v4.py` = 0 lỗi** ở cả `full` & `--export-only` | Không |

---

## 2. Chi tiết bằng chứng & thay đổi từng nhận định

### Điểm 1 (`J01`): Native↔Adapter độc lập (`confirmed` + Thí nghiệm chạy mới GPU)
- **Bằng chứng trên `18735b7`:** Trong [`workbench/probes_v4/j01_parity.py`](../../../probes_v4/j01_parity.py) cũ, hàm `_specialist_worker_snippet` chỉ khởi tạo duy nhất `ModelHandle(mk, ds, dev)` rồi so sánh nội bộ `bs1 vs bs32`, `shuf vs bs32`, `chunk 64 vs 128`, `fp32 vs fp64` — hoàn toàn không gọi mã suy luận gốc của repo bên thứ 3 dù đặt tên tệp là `table_a_native_adapter.csv`.
- **Thay đổi đã làm:** Viết lại `_specialist_worker_snippet` trong [`j01_parity.py`](../../../probes_v4/j01_parity.py) với 2 pha tách rời:
  - **Part A (`_run_native_reference`):** KHÔNG import `ModelHandle`; nạp trực tiếp từ từng repo upstream (`CLIP4Cir` FP32 thuần theo `validate.py`, `ConeSep` `extract_retrieval_target` + `extract_retrieval_compose` + `np.matmul(...).squeeze().max(-1)` theo `cirr_sub.py`, `SPRC` `extract_target_features` + `model.inference` theo `blip2_qformer_cir_align_prompt.py`, `DCNet` `CENet` single-pass không chunk), giải phóng VRAM xong mới vào Part B.
  - **Part B:** Gọi `ModelHandle` và xuất cột tách biệt `native_reference_method`, `max_abs_diff` (native↔adapter), `native_vs_adapter_p99`, `native_vs_adapter_top10_overlap`, riêng biệt khỏi `adapter_bs1_vs_bs32_max`, `adapter_shuf_vs_bs32_max`, `adapter_chunk_diff_max`, `adapter_internal_non_tie_swaps`.
- **Kết quả chạy mới trên GPU (`3m25s`, 1 GPU process):** `12/12` cặp (`clip4cir, conesep, sprc, dcnet` × `edir, pinpoint, fashioniq`) đều đạt **`0` `non_tie_swaps`**, **`0` `tie_only_swaps`**, và **`top10_overlap = 1.000`**. Đồng thời lộ rõ độ lệch số học thật bị che trước đây trên `clip4cir` giữa native FP32 và adapter `amp.autocast` (`1.36e-3` EDIR, `6.12e-4` PinPoint, `5.89e-4` FIQ vs nội bộ `2.60e-4`) và `dcnet` (`1.43e-2` EDIR, `5.70e-3` PP, `1.02e-2` FIQ); `conesep` (`3.0e-7..3.1e-7`) và `sprc` (`2.4e-7..8.6e-7`) khớp chặt tới mức FP32.

### Điểm 2 (`J12`): Khởi tạo `CLIP4Cir` (`confirmed` + Kiểm toán mã & Báo cáo)
- **Bằng chứng trên `18735b7`:** [`workbench/probes/train_arms.py`](../../../probes/train_arms.py) (`_TrainableCIR._build_base`, dòng 174–192) gọi `clip.load("RN50x4", ...)` (trọng số pretrained OpenAI CLIP gốc) + khởi tạo ngẫu nhiên mới `Combiner(output_dim, 2560, 5120)`. Trong [`combiner.py`](../../../third_party/CLIP4Cir/src/combiner.py) (dòng 62–65), khi khởi tạo ngẫu nhiên `dynamic_scalar = sigmoid(~0) ≈ 0.5`, khiến `init` vận hành gần như tổ hợp cộng zero-shot `0.5·text + 0.5·image` (`R@1=29.21%, Scene@1=84.75%, FWS=34.90%`). Nhận định *"vốn đã fine-tune ở init"* trong báo cáo `v4.0` là **sai**.
- **Thay đổi đã làm:** Ghi tường minh `INIT_PROVENANCE` vào [`j12_v06_train.py`](../../../probes_v4/j12_v06_train.py), [`j13_e16_train.py`](../../../probes_v4/j13_e16_train.py), cả 2 summary JSON hợp nhất, và sửa diễn giải ở Mục 1.2 & Mục 8.1 của báo cáo toàn diện.

### Điểm 3 (`J12`/`J13`): Paired Cluster CI, Phương sai Seed & Cổng `F14` (`confirmed` + Recompute CPU)
- **Bằng chứng trên `18735b7`:** `j12_v06_train.py` và `j13_e16_train.py` có `import paired_cluster_bootstrap_ci` nhưng **chưa gọi**; `_j12_passes_2pp` trong `evidence.py` chỉ kiểm `mean_FWS_R@1_delta >= 0.02`.
- **Thay đổi đã làm:** Thêm [`compute_two_way_paired_stats`](../../../probes_v4/__init__.py) trong `__init__.py`; nâng cấp `run_aggregate` ở `j12_v06_train.py` & `j13_e16_train.py` để tính lại 100% trên CPU (`n_boot = 10,000`, `seed = 20261206`) trực tiếp từ các tệp per-query JSONL đã lưu (`28,084` dòng/model cho `J12`, `4,563` dòng/model cho `J13`, `0` GPU train lại); đồng thời xuất quỹ đạo trung gian `init → ep1 → mid → best_dev` của `J12`. Thắt chặt `_j12_passes_2pp` và kiểm chứng qua test **`T12`**.
- **Số liệu tính lại chính xác (`10,000` bootstrap draws):**
  - **`J12` (`FWS_R@1` `hard_same − hard_other`, `n=1,003, g=958`):**
    - `conesep`: `+3.99pp`, q-CI **`[+2.34, +5.68]pp`** (`p=0.0001`), seed `sd=0.75pp`, seed `t_95%` **`[+2.12, +5.86]pp`** (`3/3` sig), `se_q=0.84pp > se_seed=0.43pp` → **ĐẠT**.
    - `sprc`: `+2.26pp`, q-CI `[+0.89, +3.63]pp` (`p=0.0017`), **nhưng** seed 44 chỉ đạt `+0.10pp (p=1.000)` và `Scene@1` đảo dấu (`+7.88pp` vs `-7.08/-9.37pp`, `seed_sd=9.37pp`) → `FWS` seed `sd=1.95pp`, seed `t_95%` **`[-2.58, +7.10]pp` (cắt qua 0)** → **TRƯỢT CỔNG SEED**.
    - `clip4cir`: `+1.26pp`, q-CI `[-0.10, +2.64]pp` (`p=0.0816`), seed `sd=1.70pp`, seed `t_95%` `[-2.95, +5.48]pp` (`2/3` dương) → **TRƯỢT CẢ HAI**.
    - → **`F14` đổi từ `confirmed_in_scope` (`v4.0`) về `qualified` (`v4.1`)**.
  - **`J13` (`noref_mAP@10`, Domain A `n=299, g=54`; Domain B `n=52, g=10` cụm ref):**
    - Domain A (`mixed − singleA`): `+0.09pp [-1.03,+1.19]` (`clip4cir`), `+0.18pp [-1.18,+1.33]` (`conesep`, `se_seed=1.10 > se_q=0.64`), `+0.16pp [-1.23,+1.58]` (`sprc`, `se_seed=0.99 > se_q=0.71`).
    - Domain B (`mixed − singleB`, `small_cluster_warning=True` vì `g=10`): `+1.04pp [-1.15,+3.04] p=0.3616` (`clip4cir`), `+5.01pp [-0.73,+11.63] p=0.2247` (`conesep`, `se_q=3.18`), `+9.21pp [+0.38,+18.84] p=0.1507` (`sprc`, `se_q=4.77`, seed `t_95% [-0.12,+18.54]`). `F18` giữ **`qualified_domain_pair_tested`**.

### Điểm 4 (`J07`): Controls, Pooling & Giới hạn nhân quả `LayerNorm` (`confirmed` + Recompute CPU)
- **Bằng chứng trên `18735b7`:** Báo cáo `v4.0` quy kết *"bị làm phẳng bởi `LayerNorm`"* nhưng `J07` không làm ablation `LayerNorm`, gộp tầng giữa bằng `mean(h[:, :32, :])` (`768d -> PCA256`) còn `post_fusion_out` dùng `[CLS]` (`256d` nguyên bản), hoán vị chỉ chạy `5` lượt có `round(mean)`, thiếu cluster CI và không tính `q`-value trong `fdr_family`.
- **Thay đổi đã làm (`j07_probes.py`):** Thêm `LAYER_METADATA`, thay hoán vị bằng `_permute_by_stem_size_buckets` bảo toàn chính xác số dương tính trên từng kích thước stem (`B=20` lượt), thêm 95% cluster-bootstrap CI (`n_boot_ba=2000`, `n_boot_auc=500`) theo `958` cụm `stem_base`, tính paired cluster CI + 9,999 sign-flip p-value + **`bh_fdr`** cho 5 họ tương phản trong `contrasts_bh_fdr`, gắn cờ `pooling_and_pca_confound_warning=True` ở `l5_minus_post_fusion_out`, thêm `causal_limitation_note`, và thu hẹp diễn giải nhân quả ở Mục 1.2, 6.3, 12.2.
- **Kết quả chạy lại trên CPU (`2m48s`, 102 probes):** `l5_minus_l11` (sạch nhiễu gộp/PCA) đạt **`10/12` BH-FDR significant** (`conesep` 6/6, `sprc` 4/6), đối lập với `clip4cir` (`0/6` BH-FDR sig, `q >= 0.3207`), trong khi `l5_minus_post_fusion_out` (`8/12`) mang cờ cảnh báo nhiễu phương pháp.

### Điểm 5 (`_state_hash`): Băm đầy đủ tensor (`confirmed` + Test `T9`)
- **Bằng chứng trên `18735b7`:** [`j12_v06_train.py`](../../../probes_v4/j12_v06_train.py) (cũng được `j13_e16_train.py` import) dùng `.tobytes()[:4096]` và bỏ qua `shape`/`dtype`.
- **Thay đổi đã làm:** Sửa `_state_hash` thông qua `_hash_tensor_dict` băm `key`, `tuple(shape)`, `str(dtype)`, độ dài byte và **toàn bộ byte buffer** (hỗ trợ `bfloat16`/`float16`/tensor rỗng thông qua `.view(torch.uint8)`). Bổ sung test **`T9`** chứng minh sửa 1 phần tử ở byte offset `> 256,000` làm đổi hash. Ghi rõ `legacy_first_4096_bytes_only_from_commit_18735b7_checkpoints_deleted_not_retroactively_rehashed` trong aggregate JSONs (không giả lập hash cho checkpoint đã xóa).

### Điểm 6 (`J14` & `J11`): Hoàn thiện đường thực thi, giữ nguyên cổng nhãn người (`confirmed` + Re-run `J14` + Tests `T10`, `T11`)
- **Bằng chứng trên `18735b7`:** `j14_weak_data_probes.py` không có `--direct-labels-path` và luôn ghi `blocked_labels`; `j11_v05_train.py` (`run_train_official`) chỉ chạy 1 pass `train_single → test_unseen`, không có LOO fold, không đo `test_seen`, và không truyền `resume_checkpoint` dù có ghi `_resume.pt`.
- **Thay đổi đã làm:**
  - Nối `--direct-labels-path` vào [`j14_weak_data_probes.py`](../../../probes_v4/j14_weak_data_probes.py), [`queue_def.py`](../../../probes_v4/queue_def.py), [`j16_finalize.py`](../../../probes_v4/j16_finalize.py), [`run_cir_confirm_v4.py`](../../../scripts/run_cir_confirm_v4.py); từ chối mọi nguồn có chữ `proxy`/`vlm`/`llm`/`regex`/`synthetic` hoặc ngoài `ALLOWED_PRODUCTION_LABEL_SOURCES`, tự động tính metrics + cluster CI cho từng F-ID đạt chuẩn, và giữ `blocked_labels` nếu còn F-ID thiếu nhãn người. Chạy lại `j14_weak_data_probes` trên CPU trên dữ liệu thật → **`blocked_labels`** trung thực (`F23/F09/F24/F21/F13`).
  - Nâng cấp `run_train_official` + CLI flags (`--models`, `--seeds`, `--epochs`, `--batch-size`, `--lr`, `--tau`, `--stop-after-epoch`, `--loo-folds`) trong [`j11_v05_train.py`](../../../probes_v4/j11_v05_train.py) để chạy LOO theo từng combination fold bị giữ lại, đo cả `test_seen` & `test_unseen` (`seen_minus_unseen`), tự động skip fold đã xong và resume từ `*_resume.pt`, đồng thời giữ chặt cổng `ALLOWED_PRODUCTION_LABEL_SOURCES` + `audit_v05_split_leakage`.
  - Test **`T10`** & **`T11`** xác minh đầy đủ từ chối proxy qua CLI và resume LOO trùng `final_hash` bit-exact.

### Điểm 7: Đồng bộ Báo cáo / Status / Counts & Trình tái tính độc lập (`confirmed` + [`verify_v4.py`](../../../probes_v4/verify_v4.py) + Test `T13`)
- **Bằng chứng trên `18735b7`:** Lỗi typo `14` vs `16` ở Mục 3.1; `counts` tổng `31` vs văn bản `29/29` không phân rõ `31 worker + 1 finalizer = 32 DAG`; `denominator` của `F08/F14/F18` còn chép chuỗi cũ từ v3 (`Unmeasured trên GME-2B`, `n=322/3,500`); thiếu 8 tệp summary & thiếu per-query `.jsonl.gz` trong `evidence_export/`.
- **Thay đổi đã làm:** Sửa [`evidence.py`](../../../probes_v4/evidence.py) (cập nhật `n_worker_jobs=31`, `n_total_dag_jobs=32`, `counts_including_finalizer`, `v4_0_commit_18735b7_status`, `v4_denominator_overrides`, mở rộng `evidence_export/` lên **`45` tệp / `2.47 MiB`** gồm `j12_*_per_query_eval.jsonl.gz` và `j13_*_per_query.jsonl.gz`); tạo [`verify_v4.py`](../../../probes_v4/verify_v4.py); chạy lại `j16_finalize` và đồng bộ đầy đủ sang [`docs/`](.).

---

## 3. Phân tách nguồn gốc kết quả & Kiểm thử đã thực chạy

1. **Kết quả kế thừa nguyên vẹn từ `18735b7` (không chạy lại GPU):**
   - Toàn bộ 26 worker job còn lại (`J00`, `J02`, `J03`, `J04`, `J05`, `J06`, `J07 capture .npz`, `J08`, `J09`, `J11 feature banks`, toàn bộ 27+36 lượt train & `.jsonl` gốc của `J12`/`J13`, `J15`), các tệp v1/v2/v3 bảo vệ.
2. **Kết quả tính lại trên CPU (0 GPU):**
   - `j12_v06_train --mode aggregate`: `10,000` bootstrap draws × 3 models × 3 seeds + trajectories → `strict_F14_pass=False` (`1/3`: `conesep`).
   - `j13_e16_train --mode aggregate`: `10,000` bootstrap draws × 3 models × 3 seeds trên Domain A (`g=54`) & B (`g=10`) → `neg_transfer=False`.
   - `j07_probes --mode fit` (`2m48s`): `102` probes với `B=20` exact-balance stem permutations, cluster CIs, và 5 họ `BH-FDR`.
   - `j14_weak_data_probes`: kiểm tra đường nạp nhãn trực tiếp thật → giữ `blocked_labels`.
   - `j16_finalize`: tổng hợp report, SHA256 manifest, xuất `45` tệp `evidence_export/`.
3. **Thí nghiệm chạy mới trên GPU (tuần tự 1 GPU process):**
   - `j01_parity` (`3m25s`): thêm tham chiếu native upstream độc lập cho `clip4cir`, `conesep`, `sprc`, `dcnet` × `edir`, `pinpoint`, `fashioniq` (`12/12` `non_tie_swaps=0`, `top10_overlap=1.000`).
4. **Kiểm thử & Trình kiểm định đã thực chạy (với `workbench/envs/ctl312h/bin/python`):**
   - `py_compile` toàn bộ `workbench/probes_v4/*.py` & `run_cir_confirm_v4.py`: **exit `0`**.
   - `pytest workbench/probes_v4/test_v4.py -v -p no:cacheprovider`: **`14 passed`** (`T1–T13`, gồm `T10b`).
   - `verify_v4.py` (`full` & `--export-only` -> [`verify_v4_report.json`](verify_v4_report.json)): **`TOTAL ERRORS=0, WARNINGS=0`**.
   - `workbench/probes_v3/verify_v3.py --skip-live-tests`: chạy xác nhận sau chót không làm hỏng v3.

---

## Mục 4. Hậu kiểm bổ sung trên commit `b7e8c4a` (3 phát hiện)

| # | Phát hiện (review `b7e8c4a`) | Phán quyết kiểm chứng | Bằng chứng & Thay đổi đã triển khai |
|---|---|---|---|
| 1 | `j12_v06_train.py::_hash_tensor_dict`: `t.view(torch.uint8)` không xử lý tensor scalar `0-D` (như CLIP `logit_scale`). | **`confirmed`** | Tái hiện thực bằng PyTorch trước sửa: `_state_hash` ném `RuntimeError: self.dim() cannot be 0 to view Float/Long/BFloat16 as Byte` với scalar `float32`, `int64`, `bfloat16`. Sửa thành `t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b""`, vẫn băm `repr(tuple(t.shape))` và `str(t.dtype)` gốc. Bổ sung kiểm thử scalar `float32/int64/bfloat16/bool`, `()` vs `(1,)`, và `_MiniCLIPWithScalar.state_dict()` trong `T9` của `test_v4.py` (giữ nguyên kiểm thử tail sensitivity & empty tensor). |
| 2 | `j11_v05_train.py::run_train_official`: `fold_seen` gộp mọi tập kiểm thử khác `fold_key`, lẫn cả các tổ hợp chưa từng được học (`unseen`). | **`confirmed`** | Kiểm tra trên code và `cohorts_v2.json["v05_split"]` (`train_combo` 18 tổ hợp; `test_unseen` 4 tổ hợp rời rạc): dòng cũ `fold_seen = [e for e in all_test if _extract_combo_id(e) != fold_key]` đẩy cả các tổ hợp chưa học khác vào `fold_seen`. Sửa để xác định `exposed_train_combos` chỉ từ các episode `kept_train_combo` thực sự đóng góp mẫu huấn luyện; tách `all_test` thành 3 nhóm rời nhau: `fold_unseen`, `fold_seen` (`in exposed_train_combos_set`), và `fold_other_unseen` (các tổ hợp khác không được học trong fold); lọc chồng chéo ảnh và `group_id` giữa train và eval cùng kiểm định `disjointness_audit` (ném `ValueError` nếu vi phạm). Mở rộng `T11` với kịch bản `train_combo=[]` và kịch bản có ≥2 tổ hợp `unseen` + kiểm thử exact stop/resume `final_hash`. |
| 3 | `j14_weak_data_probes.py::ingest_direct_human_labels`: chấp nhận `19` dòng rỗng `{}` + `1` mẫu, trùng `item_id`, thiếu `group_id`, hoặc giá trị `hit=7`. | **`confirmed`** | Code cũ kiểm tra `len(raw_items) >= 20` trước khi kiểm nội dung từng dòng, tạo `group_id` giả `f"{fid}_{idx}"`, không kiểm trùng ID và nhận mọi `float(hv)`. Đã siết validator trong `j14_weak_data_probes.py`: ép kiểu dict gốc/từng dòng, `item_id`/`query_id` duy nhất không rỗng, bắt buộc `group_id`/`scene_id` thật, ép miền nhị phân hữu hạn `{0, 1}` (loại `bool`/`str`/`NaN`/`Inf`/`7`/`0.5`/`-1`), kiểm tra cặp đối chứng `control_hits` bắt buộc theo probe (`F24/F21/F13`) & cấm orphan `control_hits`, đếm số mẫu hợp lệ (`>=20`) và số nhóm (`>=2`) **riêng cho từng model sau validation**, giữ nguyên `blocked_labels` khi thiếu/lỗi. Bổ sung `test_t10b_j14_strict_validation_regressions`. |

**Phạm vi chạy lại sau 3 bản vá:** `0 GPU` bị ảnh hưởng (`J12`/`J13` đã hoàn tất trước khi gặp scalar `logit_scale`; `J11` và `J14` đang ở trạng thái khóa nhãn người `blocked_labels`). Đã chạy lại trên CPU: `j14_weak_data_probes`, `j16_finalize`, `pytest` (`14/14 passed`), `verify_v4.py` (`full` & `--export-only`), và `verify_v3.py --skip-live-tests`.
