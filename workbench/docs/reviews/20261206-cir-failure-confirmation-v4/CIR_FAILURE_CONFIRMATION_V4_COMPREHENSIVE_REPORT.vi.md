# BÁO CÁO KHOA HỌC & KỸ THUẬT TOÀN DIỆN: CHIẾN DỊCH XÁC NHẬN & KIỂM CHỨNG THẤT BẠI CIR v4 (`20261206_confirm_v4`, cập nhật kiểm toán `v4.1`)

- **Mã chiến dịch (`run_id`):** `20261206_confirm_v4`
- **Giao thức:** `v4.0` → **`v4.1` (cập nhật hậu kiểm định commit `18735b7` với recompute CPU & `J01` native parity mới; ảnh chụp gốc `v4.0` lưu giữ đối chiếu tại [`baseline_18735b7/`](baseline_18735b7/))**
- **Nhánh Git nền:** `research/cir-failure-workbench` (`v4.0` tại `18735b7`, tiền đề `363045d`)
- **Trạng thái đối chứng:** Phân tách minh bạch **Kết quả kế thừa (`18735b7`)**, **Kết quả tính lại trên CPU** (`J07` kiểm soát + BH-FDR, `J12`/`J13` paired cluster CI + seed variance, `J14`, `J16`), và **Thí nghiệm chạy mới trên GPU** (`J01` independent native↔adapter parity).
- **Hệ sinh thái mô hình & dữ liệu trong phạm vi:**
  - **16 mô hình chuyên biệt (Specialists):** `clip4cir`, `encoder`, `tgcir`, `limn`, `clvcnet`, `dcnet`, `qure`, `sprc`, `mtst_ptha`, `csmcir`, `hint`, `habit`, `intent`, `conesep`, `airknow`, `tme`
  - **1 MLLM chuẩn đối chứng:** `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` (`hf_revision: 9cfa6413f704a7c1cf5064d240748e10c876b286`, `code_sha256: 055f993ba6c9...`)
  - **3 bộ chuẩn mực CIR:** **EDIR** (`28,645` ảnh gallery; `3,500` train / `497` val / `1,003` test truy vấn trên `958` scene test), **PinPoint** (`109,598` single-image corpus `corpus_full`; `8,609` `corpus_test`; `679` val / `1,337` test trên `224` nhóm tham chiếu), **FashionIQ** (`15,415` ảnh val; `6,016` truy vấn chuẩn; `450` verified-neg; `88` / `105` / `120` tập kiểm định có kiểm soát)
- **Môi trường tính toán & tuân thủ `AGENTS.md`:** Python bắt buộc `workbench/envs/ctl312h/bin/python` (CPython 3.12.11), ngân sách CPU `<= 10` luồng, GPU tuần tự đúng `1` process group tại một thời điểm, đĩa trống sau dọn dẹp còn `~110 GiB` trên `/` (dấu chân toàn run v4 cuối cùng `~374 MiB`).

---

## Mục 1. Tóm tắt điều hành (Executive Summary) & Kết luận cốt lõi

### 1.1. Kết quả vận hành tổng thể của hàng đợi DAG 32 tác vụ (`31 worker + 1 finalizer`, `J00–J16`)
Chiến dịch `20261206_confirm_v4` đã thực thi toàn bộ đồ thị phụ thuộc 32 tác vụ (`n_worker_jobs = 31`, `n_total_dag_jobs = 32`), trong đó **`28/28` tác vụ worker đủ điều kiện không bị khóa nhãn đều hoàn tất với `0` lỗi (`failed = 0`)**:
- **`counts` (31 worker jobs):** `completed: 28`, `blocked_labels: 2` (`j10_label_import`, `j14_weak_data_probes`), `blocked_dependency: 1` (`j11_v05_train`).
- **`counts_including_finalizer` (32 DAG jobs):** `completed: 29` (28 worker + `j16_finalize`), `blocked_labels: 2`, `blocked_dependency: 1`.
- **Kiểm định độc lập (`verify_v4.py` & `verify_v3.py`):** Trình tái tính độc lập [`verify_v4.py`](../../../probes_v4/verify_v4.py) đạt `TOTAL ERRORS=0, WARNINGS=0` ở cả chế độ `full` lẫn `--export-only` (chỉ đọc `evidence_export/`); kiểm định [`verify_v3.py --skip-live-tests`](../../../probes_v3/verify_v3.py) xác nhận **`TOTAL ERRORS=0, WARNINGS=0`** (`0` thay đổi trên cây bảo vệ v1/v2/v3 và `registry/*.yaml`).
- **Ranh giới nhãn người & VLM-Proxy được giữ nguyên tuyệt đối:** `validated_labels_v3.json` hiện vắng mặt trên đĩa (**`0 / 4,688`** lượt chấm mù của con người trên `822` item thuộc 5 suite). Toàn bộ tín hiệu từ bộ chấm tự động `proxy_vlm_judge_tiered` được cô lập hoàn toàn trong [`proxy_diagnostic_annex.json`](evidence_export/proxy_diagnostic_annex.json), **tuyệt đối không** dùng làm nhãn thật (GT) hay nâng cấp verdict khoa học.

### 1.2. Tổng hợp khám phá theo 4 trụ cột phân tầng chứng cứ

| Trụ cột / Nhóm lỗi | Hành vi quan sát được (Observed Behavior) | Cơ chế được hỗ trợ (Mechanism / Probes / Decomposition) | Tác động can thiệp nhân quả (Causal Intervention) | Ranh giới bị khóa bởi nhãn người (Human-Gated Blocker) |
|---|---|---|---|---|
| **Tổng hợp đa phương thức (`F29`, `F02`, `F03`)** | Trên EDIR, **13/16 mô hình specialist** (11/16 vượt Holm `p_adj <= 0.0032`) có điểm `multimodal R@1` **thua đáng kể** tổ hợp cộng điểm đơn giản `score_add_dev`, với mức tụt lên tới `-18.94pp` (`conesep`), `-15.85pp` (`intent`), `-15.35pp` (`airknow`). Trên PinPoint, `limn` cũng thua `-10.99pp`. Ngược lại trên PinPoint và FashionIQ, các mô hình BLIP-2 mạnh (`sprc`, `hint`, `conesep`...) vượt `score_add_dev` rõ rệt (`+5.09pp` đến `+14.14pp` trên PinPoint). | Phân rã `J05` chứng minh trên EDIR **đáp án đúng đã lọt Top-50 với tỷ lệ `98.3%–99.8%`** ở 14/16 specialist (chỉ `clvcnet 79.0%`, `dcnet 84.0%` thấp hơn) và **`98.50%` trên GME-2B**. Tuy nhiên hiện tượng **`F- \| I+&T+`** vẫn xảy ra tới `10.00%` (`sprc`: `34/340`), `10.83%` (`csmcir`: `30/277`), `11.86%` (`dcnet`: `28/236`) trên EDIR và `11.91%`–`13.82%` trên PinPoint (`clvcnet`/`dcnet`). Ở `J07` linear probe, `clip4cir` giữ thông tin phân loại edit từ pre-text (`78.4%–95.4%`) sang post-fusion (`74.6%–92.7%`), còn `conesep`/`sprc` đạt đỉnh tại tầng giữa Q-Former (`L5`) rồi suy giảm ở `L11`/output. | Trong `J06` trên `clip4cir`, xóa nhánh ảnh (`vis_zero`) làm sụp đổ `R@10` từ `94.38% → 16.46%` (và `Scene@1` `96.67% → 11.04%`), nhưng **tăng ngược `ForcedWithinScene_R@1` từ `30.00% → 41.46%`** vì loại bỏ áp lực "nhìn giống ảnh gốc". Xóa nhánh lồi `combiner_convex_zero` làm triệt tiêu `R@1/R@10` về `0.0%`. Với GME-2B trên EDIR, `multimodal R@1` (`34.40%`) lại **thắng** `score_add_dev` (`31.70%`, `+2.69pp`, `p=0.0356`) và rerank Top-50 đạt `0.0` sai khác. | Đánh giá cuối cùng về Reference-Copy (`F02`) trong các bank `E08`/`E15`/`V08` cần `validated_labels_v3.json`. |
| **Nút thắt Q-Former (`F28`)** | Mô hình nền BLIP-2 dù mạnh tổng thể vẫn trượt các mẫu chi tiết/ngược hướng mà CLIP đơn giản giải được (`F28` E11 `n=35`: GME-low64 chỉ đạt `R@1 = 28.57%`). | Đo chuẩn L2 token truy vấn `0..11` trong `J06`: ở `conesep`, `within_query_cv_mean` co cụm còn **`0.0387–0.0591`** tại `L5–L10` (`L0: 0.1480`); ở `sprc`, chuẩn phân hóa mạnh trở lại ở `L9–L11` (`0.2991–0.3616`). Trong `J07` (cập nhật BH-FDR), độ tách tuyến tính nhãn edit giảm từ `L5 → L11` ở `10/12` cặp kiểm định **cùng kiểu gộp & cùng PCA** (bằng chứng quan sát, **chưa có ablation `LayerNorm`**). | Che mặt nạ Top-4 norm token so với Sham Random-4 trên `480` cảnh độc lập (`J06`, có `noop max_abs_diff = 0.0` bit-exact): **0/25 phép thử vượt BH-FDR tại `α=0.05`** (`conesep L8` `r1=-1.46pp, p=0.0135` -> `fws p=0.0576, q=0.72`; `sprc late_8_11` `r1=-2.92pp, p=0.0390, r10=-3.33pp, p=0.0008`, nhưng `fws q=0.761`). Lưu ý thống kê: **không có ý nghĩa ≠ tương đương**. | Tách riêng nhãn thị giác trực tiếp (direct visual truth) khỏi nhãn danh mục chỉnh sửa (`edit_category`) ở `J07` đang bị khóa chờ nhãn người; nguyên nhân nhân quả của suy giảm `L5→out` vẫn mở. |
| **Chi tiết mịn & Độ phân giải MLLM (`F08`, `F10`, `F11`, `F20`, `F25`)** | GME-2B ở cấu hình `low64` (`max=64` visual tokens, TB `57.04` tokens) đạt `R@1 = 34.40%`, yếu đặc biệt ở `F09_cardinality (25.71%)`, `F10_ocr (30.91%)`, `F08_geom (32.50%)`, `F28 (28.57%)`. Trên E12 `266` nhóm paraphrase (`2,620` cặp), tỷ lệ đảo Top-1 lên tới **`38.49%`** (`raw_ap10_worst = 0.1165`). Với `F25`, `true_homophone` (`n=118`) phạt `-0.0256` — gấp `2.55×` lỗi typo (`-0.0100`) dù cùng đúng `13.70` tokens. | Thí nghiệm nhân quả `2×2` (`J04`, `n=1,003` EDIR `28,645`) tăng giới hạn token lên `max=256` giữ tỷ lệ khung hình gốc (TB `243.19` tokens ở gallery) chứng minh nút thắt nằm chủ yếu ở **biểu diễn ảnh ứng viên (gallery)** chứ không chỉ ở ảnh truy vấn. | Mở rộng 2×2 trên EDIR: `High_High (42.77% R@1) − Low_Low (34.40%)` = **`+8.37pp R@1` (`95% CI [+5.42, +11.35], p=0.0001`)** và **`+7.38pp FWS` (`p=0.0001`)**. Điểm quyết định là **`Low_High` (`+7.58pp R@1, +7.58pp FWS, p=0.0001`)**, gấp gần 4 lần hiệu ứng riêng của **`High_Low` (`+2.09pp R@1, p=0.0264`)**. Ở `E11`, `F08_geom` tăng `32.5% → 45.0%` và `F10_ocr` tăng `30.9% → 40.0%`. | Đánh giá `E08` mở rộng trên 214 dòng EDIR và 88 dòng FIQ cho GME; xác minh trực tiếp `F09` đếm số lượng (`n=35/19`) và `F23`/`F24` đang chờ nhãn người. |
| **Khóa cảnh (`F14` — V06) & Chuyển giao đa miền (`F18` — E16)** | Các mô hình có `Scene@1` rất cao (`94%–98%` trên EDIR) nhưng `FWS_R@1` chỉ quanh `25%–38%`. Khi fine-tune từ `clip4cir` init (**CLIP `RN50x4` pretrained + `Combiner` khởi tạo mới**, chưa fine-tune CIR) trên `support_n=741`, `Scene@1` nhảy `84.75% → 97.5%` còn `FWS` tụt `34.90% → 18.7%–19.4%`. | Khóa support sạch `all_sibling` với `caliper=0.06` chọn `741/3,500` truy vấn EDIR (`sim_ref SMD: 0.1383 → 0.0500`, `edit_margin SMD: -0.0848 → -0.0069`). Ở `E16` (PinPoint `109,598`, `Women's Fashion g=54` vs `Men's Fashion g=10` nhóm tham chiếu), cosine gradient giữa 2 miền rất gần 0 (`-0.0054` đến `+0.0121`). | **V06 (`J12`, 27 runs):** Mean `FWS_R@1` tăng ở cả 3 mô hình (`+1.26pp`, `+3.99pp`, `+2.26pp`), **nhưng** tái tính paired cluster CI + phương sai seed cho thấy chỉ **`1/3` mô hình (`conesep`: q-CI `[+2.34, +5.68]pp`, seed `t_95% [+2.12, +5.86]pp`) vượt ngưỡng chặt** (`sprc` trượt vì seed 44 `+0.10pp, p=1.0`, `seed t_95% [-2.58, +7.10]pp`; `clip4cir` trượt cả hai) → **`F14` điều chỉnh từ `confirmed_in_scope` (v4.0) về `qualified` (v4.1)**. **E16 (`J13`, 36 runs):** Domain A trung tính (`+0.09..+0.18pp`), Domain B (`g=10` cụm → CI cụm rộng `[-1.15,+3.04]`, `[-0.73,+11.63]`, `[+0.38,+18.84]pp`, `p=0.15..0.36`, `seed t_95%` trên SPRC vẫn chạm 0 `[-0.12,+18.54]pp`) → **`F18: qualified_domain_pair_tested`**. | Phán quyết `F14` cần tái lập ổn định qua seed trên ≥2 kiến trúc (hiện chỉ `conesep` ổn định qua 3 seed); `E16` chưa suy rộng sang miền xa hoặc nhân khẩu học và Domain B chỉ có `10` cụm ref. |
| **Tổ hợp thuộc tính (`F05`, `F06`, `F07`, `F20`) & Mở rộng chi phí thấp (`E13`, `F16`, `F17`)** | `F05` gán nhầm thuộc tính giữa 2 thực thể (`dual_swap`): cả 4 mô hình (`clip4cir`, `conesep`, `sprc`, `gme_2b`) tụt mạnh `25–50pp` từ `dual_orig` (`75%–93.8%`) xuống `dual_swap` (`34.4%–78.1%`). Ở `F07/F20`, câu mở rộng (`open_different_B`) làm `hit_in_has_B` rơi từ `75%–95.5%` xuống `31.8%–63.6%`. | Với `F06` (`J08`), khi cân bằng theo 2 họ thuộc tính `pattern_print` và `sleeve_length` (`n=44` mỗi họ), chênh lệch `AB − BA` hầu như bằng `0` (`p = 0.37..1.00`). Ở `E13` (`J15`), tỷ lệ giữ dương oracle trên PinPoint là `68.29%`; trên cả 17 mô hình `oracle_metric` (`0.083–0.549`) luôn **thua nặng** `rand_matched_metric` (`0.245–0.783`), xác nhận độ khốc liệt của nhầm lẫn ngữ cảnh thật so với nhiễu ngẫu nhiên. | Thử nghiệm `CSLS (k=10)` phi-transductive (`F16`) **làm giảm nhẹ** hiệu năng GME-2B trên cả EDIR (`-0.90pp R@1, p=0.341`) và PinPoint 109k (`-1.65pp raw R@1, -0.97pp noref R@1`). Bộ phát hiện bất định hiệu chỉnh trên dev (`F17` logreg) đạt `AUROC = 0.6944` (EDIR), `0.6598` (PinPoint raw, vượt mạnh `margin_only 0.3820`), và `0.6367` (PinPoint noref), nhưng `FAR@TPR80` vẫn còn cao (`58.9%–62.1%`). | Xác thực ngữ nghĩa con người cho các biến thể không tường minh (`relative_more_B`, `open_different_B`) và phần vắng đích (`Part B` absent-pool EDIR/FIQ `120` item) vẫn đang bị khóa bởi `J10`. |
| **Dữ liệu yếu & Hạng mục khóa nhãn (`F04`, `F09`, `F13`, `F17`, `F19`, `F21`, `F23`, `F24`, `F26`)** | 51 bank ứng viên (`49` v3 + `2` v4 GME) đã kiểm toán đủ (`822` item / `4,688` slot). Trên PinPoint (`J14`), `Negation` (`n=53`) có `R@1 = 0.0%–3.77%` ở hầu hết specialist (riêng `sprc 11.32%`, `gme_2b 13.21%`), thấp xa so với `Swap` (`n=673`, top `28.23%`) và `Context Fit` (`n=508`, top `27.95%`). | Feature bank cho `V05` (`clip4cir` + `conesep`, `3,685` ảnh, `4,656` cặp truy vấn) đã được trích xuất và khóa SHA-256 ở `J11_feature_banks`. Tuy nhiên còn thiếu `8,415` nhãn `(image × axis)` để mở khóa huấn luyện chính thức unseen. `e10_f24_v2` regex (`~11/45` dương tính giả) và `e10_f21_v2` CLIP-proxy (`75` ca) bị từ chối làm GT. | `J10`, `J11_v05_train` và nhánh nhân quả `J14` được giữ ở trạng thái `blocked_labels` / `blocked_dependency` một cách kỷ luật; sẵn sàng chạy lại **0 GPU** (nhập nhãn) và tùy chọn tái huấn luyện `V05` ngay khi có `validated_labels_v3.json`. | Chờ `validated_labels_v3.json` (`4,688` slot từ >=2 giám định viên mù + trọng tài) và bộ nhãn trực tiếp cho `F23`, `F09`, `F24`, `F21`, `F13`. |

---

## Mục 2. Kiểm toán nền tảng Section B (`B1–B7`) & Kiến trúc thực thi v4

Trước khi chạy bất kỳ phép đo hoặc huấn luyện nào trong v4, tác vụ `j00_preflight` đã kiểm toán tự động 7 điểm yếu kỹ thuật/phương pháp luận được ghi nhận từ giai đoạn v3 (`section_b_audit.json`):

| Mã Section B | Vấn đề phát hiện từ v3 | Bằng chứng thực địa kiểm toán trong `section_b_audit.json` | Biện pháp khắc phục triệt để trong v4 |
|---|---|---|---|
| **`B1_inventory_snapshot_vs_actual`** | File chụp `artifact_inventory_v3.json` mang nhãn `3.0.0-pre-edit` (`git_head: 41394d8f...`), không đồng bộ đầy đủ với trạng thái sau cùng trên đĩa (49 locked candidate banks, cache GME). | Đếm thực tế trên đĩa thấy đúng `49` bank v3 + `gme_gallery_emb` hợp lệ; chạy `verify_v3` đạt **`0` lỗi**. | `J00` không tin vào snapshot tĩnh mà kiểm tra trực tiếp trên đĩa và đóng dấu SHA-256 từng file đầu vào qua [`CacheValidator`](../../../probes_v4/cache_validator.py). |
| **`B2_v05_no_training_loop_wired`** | [`v05_repaired_v3.py`](../../../probes_v3/v05_repaired_v3.py) (~dòng 885) dừng ở `ready_for_official_train`, chưa nối vòng lặp `optimizer` huấn luyện chính thức. | `contains_ready_for_official_train: true`, `contains_optimizer_in_run_v05: false`. | Tách `J11` thành 2 bước rõ ràng: `j11_v05_feature_banks` (đã trích xuất feature bank đông cứng xong) và `j11_v05_train` (đã cài vòng lặp optimizer đầy đủ, chỉ khóa chờ nhãn người `J10`). |
| **`B3_runner_v3_idempotency_existence_only`** | [`run_cir_repair_v3.py`](../../../scripts/run_cir_repair_v3.py) (~dòng 299) kiểm tra idempotency chỉ bằng `.is_file()` mà không kiểm nội dung hay hash mã nguồn. | `checks_is_file_only: true`. | `CacheValidator.verify_cached_job` kiểm đồng thời: fingerprint cấu hình + mã nguồn + input hashes + schema JSON/CSV + số dòng + finiteness (không NaN/Inf) + SHA-256 từng output (`reused_verified`). |
| **`B4_gme_cache_missing_encoder_config_key`** | [`v07_gme_full_v3.py`](../../../probes_v3/v07_gme_full_v3.py) (~dòng 904) thiếu khóa cấu hình encoder trong manifest cache GME. | `gme_manifest_has_encoder_config: false`. | `GmeCacheKey` khóa đủ: `model_id`, `hf_revision`, `code_sha256`, `min/max_image_tokens`, `preprocess_policy`, `dtype`, `normalization`, `scorer`, `instructions`, và SHA-256 danh sách ID. |
| **`B5_gme_compute_bf16_vs_storage_fp16`** | [`v07_gme_full_v3.py`](../../../probes_v3/v07_gme_full_v3.py) (dòng 169) ép compute `bfloat16`, pre-resize `<=224` trước khi embed, rồi lưu `.npy` ở `float16`. | `casts_bfloat16: true`, `saves_fp16_npy: true`, `preresizes_224_before_embed: true`. | `J01` thực hiện `gme_runtime_audit` định lượng chính xác độ lệch (`mean_cos = 0.99997` với cache 224; `0.9754` so với native aspect) và `J04` loại bỏ bước `pre-resize 224` để đo chuẩn 2×2 native `tok=64` vs `tok<=256`. |
| **`B6_runner_v3_no_fault_tolerant_supervisor`** | [`run_cir_repair_v3.py`](../../../scripts/run_cir_repair_v3.py) (~dòng 170) gọi `subprocess.run` chặn đồng bộ, không có heartbeat/lock/retry/kill cả PGID. | `uses_blocking_subprocess_run: true`. | [`supervisor.py`](../../../probes_v4/supervisor.py) triển khai lock GPU độc quyền pre-`Popen`, `setsid` + `kill_process_group_cleanly(pgid)`, theo dõi `heartbeat_stall`, kiểm tra ổ đĩa rỗng `>=15 GiB`, tái lập DAG phụ thuộc tô-pô. |
| **`B7_vlm_proxy_strictly_isolated`** | Nhãn người vắng mặt nhưng file `proxy_vlm_judge_tiered` đã tồn tại, dễ gây rủi ro trộn lẫn vô tình. | `human_validated_labels_exists: false`, `proxy_labels_exists: true`, `proxy_label_source: proxy_vlm_judge_tiered`. | [`j09_j10_banks_labels.py`](../../../probes_v4/j09_j10_banks_labels.py) và [`evidence.py`](../../../probes_v4/evidence.py) khóa cứng đường biên bằng nhãn `VLM-JUDGE PROXY DIAGNOSTIC — NOT HUMAN GROUND TRUTH` và chặn mọi job phụ thuộc nhãn người. |

---

## Mục 3. Ma trận tổng thể 29 chế độ thất bại (`F01–F29`) & Nhật ký thay đổi `v3 → v4`

### 3.1. Phân bố tổng thể & Nhật ký delta `v3 → v4.0 (18735b7) → v4.1 (hậu kiểm toán)`
Trong số **29 chế độ thất bại (`F01–F29`)** tổng hợp tại [`failure_status_F01_F29_v4.json`](failure_status_F01_F29_v4.json):
- **Phân bố verdict chuẩn xác tại `v4.1`:**
  - **`confirmed_in_scope` (15):** `F01, F02, F03, F05, F07, F08, F10, F11, F12, F15, F16, F20, F25, F27, F29`
  - **`qualified` (7):** `F04, F06, F09, F14` (v4.0 `confirmed_in_scope` → v4.1 **`qualified`**), `F17, F26, F28`
  - **`qualified_domain_pair_tested` (1):** `F18`
  - **`weakened` (3):** `F21, F22, F23`
  - **`undetermined` (3):** `F13, F19, F24`
  - Tổng cộng: `15 + 7 + 1 + 3 + 3 = 29`.
- **Thay đổi trực tiếp & hậu kiểm toán (`changed_from_v3` / `v4.0 → v4.1`):**
  1. **`F14` (Same-Scene Lock):** `v3: qualified` → `v4.0 (18735b7 mean-only): confirmed_in_scope` → **`v4.1 (strict query-CI + seed-CI gate): qualified`** (nguồn: `j02_recompute`, `j12_v06_aggregate`). Lý do: Khi yêu cầu đồng thời `mean >= +2pp`, `seed_avg_query_cluster ci_low > 0`, `3/3` seed cùng dấu và `training_seed t_95% ci_low > 0` trên `>= 2` mô hình, chỉ **`1/3` mô hình (`conesep`: `+3.99pp`, q-CI `[+2.34,+5.68]pp`, seed `t_95% [+2.12,+5.86]pp`)** đạt chuẩn; `sprc` (`+2.26pp`) thất bại ở seed 44 (`+0.10pp, p=1.0`, `Scene@1` đảo dấu `+7.88pp` so với `-7.08/-9.37pp` → `seed t_95% [-2.58,+7.10]pp`), còn `clip4cir` (`+1.26pp`, q-CI `[-0.10,+2.64]pp`, seed `t_95% [-2.95,+5.48]pp`) trượt cả hai.
  2. **`F18` (Negative Transfer & Domain Disparity):** `v3: qualified` → **`v4.0 & v4.1: qualified_domain_pair_tested`** (nguồn: `j13_e16_aggregate`). Không có negative transfer được chứng thực thống kê trên cặp `Women's Fashion` (`g=54`) vs `Men's Fashion` (`g=10` cụm ref), nhưng `g=10` ở Domain B khiến `cluster CI` rất rộng và mọi miền thử nghiệm đều nằm trong lĩnh vực thời trang.

### 3.2. Bảng chi tiết 29 chế độ thất bại (`F01–F29`)

| F-ID | Tên chế độ | Verdict v3 | Verdict v4 | Thực thi v4 | Trạng thái nhãn | Nguồn kiểm chứng chính & Ghi chú phạm vi | Phụ thuộc mở khóa |
|---|---|---|---|---|---|---|---|
| `F01` | Negation Inversion | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j01_parity`, `j02_recompute`, `j07_probes_fit`, `j14` (PinPoint `Negation n=53`: đa số specialist `R@1 0%–3.8%`, GME `13.21%`) | none |
| `F02` | Reference-Copy | `confirmed_in_scope` | `confirmed_in_scope` | `partial_blocked_labels` | `benchmark_official_qrels_or_split` | `j05_fusion_decomp`, `j12_v06`, `j13_e16` (CLIP4Cir sau train trên PP đạt `RefCopy@1` 89%–98%, GME PP `49.21%` trên test) | none (`J10` chỉ cho nhãn ngân hàng bổ sung) |
| `F03` | Modality Imbalance | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j05_fusion_decomp` (`native_img_tower` vs `native_txt_tower` vs `multimodal`), `j06_aggregate` (`vis_zero`), `j07_probes_fit` | none |
| `F04` | Multi-Constraint Interference | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | `j03_gme`, `j09_banks_audit`, `j11_v05_feature_banks` (`4,656` cặp trích xuất xong); huấn luyện `V05` & nhãn 822 item chờ người | `validated_labels_v3.json` + direct labels |
| `F05` | Attribute Misbinding | `confirmed_in_scope` | `confirmed_in_scope` | `partial_blocked_labels` | `benchmark_official_qrels_or_split` | `j08_aggregate` (`n=32`: `dual_swap` tụt `-15.6pp` đến `-50.0pp` trên cả 4 mô hình) | none |
| `F06` | Caption Primacy Bias | `qualified` | `qualified` | `completed` | `benchmark_official_qrels_or_split` | `j08_aggregate` (`n=44 × 2` họ `pattern_print`/`sleeve_length`: `AB − BA` `p=0.37..1.00`, chưa đủ chứng cứ đảo thứ tự thuần) | none |
| `F07` | Pseudo-Relative Reasoning | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j03_gme` (`e06_f20 n=105`), `j08_aggregate` (mở rộng `pattern_print`/`sleeve_length` trên `n=44`) | none |
| `F08` | Geometric Blindness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j03_gme` (`low64 32.5%`), `j04_gme_resolution` (`high256 45.0%` E11 `n=40`), `j07_probes_fit` | none |
| `F09` | Cardinality Blindness | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | `j03/j04` (`e11 n=35`: `low64 25.7%` → `high256 31.4%`); trực tiếp bị chặn (`n_test` đếm `1..4` nhỏ & thiếu xác minh người) | `validated_labels_v3.json` + direct labels |
| `F10` | Fine-Grained Blindness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j03/j04` (E11 `F10_ocr n=55`: `low64 30.91%` → `high256 40.00%` `R@1`) | none |
| `F11` | Paraphrase Brittleness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute`, `j03_gme` (GME trên `266` nhóm/`2,620` cặp: `pair_flip_rate = 38.49%`, `worst_ap10 = 0.1165`) | none |
| `F12` | Cross-Category Lock | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j15_cheap_extensions` + `j14` (`Complement n=70` trên PinPoint `R@1` đa số `<12%`, riêng `habit/csmcir/intent 22.9%–25.7%`) | none |
| `F13` | Pragmatic Intent Blindness | `undetermined` | `undetermined` | `blocked_labels` | `awaiting_human_labels` | `j14_weak_data_probes` (đã xuất bảng mô tả `Explore/Complement/ContextFit`; kiểm định nhân quả cần nhãn tương thích ngữ cảnh) | `validated_labels_v3.json` + direct labels |
| `F14` | Same-Scene Lock | `qualified` | **`qualified`** (`v4.0: confirmed_in_scope` ↓) | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute`, `j12_v06_aggregate` (`1/3` đạt strict query+seed gate: `conesep +3.99pp` [q `+2.34..+5.68`, seed `+2.12..+5.86`]; `sprc` trượt seed CI vì s44 `+0.10pp`; `clip4cir` trượt cả 2) | none |
| `F15` | Large-Scale Retrieval Degradation | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j01_parity`, `j02_recompute` (`e03_rarity_nesting`: `1-2 pos` 0–13.8% vs `>5 pos` 11.8–32.3%), `j15_extensions` (`gme_2b 109k noref_mAP@10 = 22.49%`) | none |
| `F16` | Embedding Hubness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute`, `j15_cheap_extensions` (`CSLS k=10` phi-transductive làm giảm nhẹ GME `-0.50pp` đến `-1.65pp`) | none |
| `F17` | Uncertainty Blindness | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | `j15_cheap_extensions` (dev-calibrated `logreg AUROC = 0.637–0.694`, `FAR@TPR80 = 58.9%–62.1%`), Part B `absent_pool` EDIR/FIQ chờ nhãn | `validated_labels_v3.json` + direct labels |
| `F18` | Negative Transfer & Domain Disparity | `qualified` | **`qualified_domain_pair_tested`** ↻ | `completed` | `benchmark_official_qrels_or_split` | `j13_e16_aggregate` (36 run PP 109k: positive transfer mạnh cho `Men's Fashion` `+1.04pp`..`+9.21pp`, chưa phủ miền xa/nhân khẩu học) | none |
| `F19` | Annotation Noise & False Negative | `undetermined` | `undetermined` | `partial_blocked_labels` | `awaiting_human_labels` | `j09_banks_audit` (51 bank kiểm toán sạch), `j10_label_import` bị khóa vì `0/4,688` nhãn người (`E18` 181 item) | `validated_labels_v3.json` + direct labels |
| `F20` | Open-Ended Difference | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j03_gme` (`e06_f20 n=105`: `explicit 68.57% → open 51.43%`), `j08_aggregate` (`pattern_print`/`sleeve_length` open drops) | none |
| `F21` | Photo-Presentation Gravity | `weakened` | `weakened` | `blocked_labels` | `awaiting_human_labels` | `j10_label_import`, `j14_weak_data_probes` (`e10_f21_v2 n=75` chỉ là proxy `CLIP>=0.76`, thiếu SKU ID ở FIQ) | `validated_labels_v3.json` + direct labels |
| `F22` | Co-Occurring Object Leakage | `weakened` | `weakened` | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute` (`f22_reused` ROI masking không cải thiện ổn định trên `test_v03` và `holdout` so với `sham`) | none |
| `F23` | Gaze Direction Blindness | `weakened` | `weakened` | `blocked_labels` | `awaiting_human_labels` | `j14_weak_data_probes` (chỉ có `n=5` trong `E11` GME `0/5 R@1`, thiếu nhãn hướng mắt người trực tiếp) | `validated_labels_v3.json` + direct labels |
| `F24` | Limb Pose Blindness | `undetermined` | `undetermined` | `blocked_labels` | `awaiting_human_labels` | `j14_weak_data_probes` (loại bỏ `e10_f24_v2 n=45` do chứa `~11/45` false positives từ regex) | `validated_labels_v3.json` + direct labels |
| `F25` | Homophone Hijack | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute` (`f25_reused` 14 specialist), `j03_gme` (GME `true_homophone n=118`: `-0.0256` vs typo `-0.0100` tại cùng `13.70` tokens) | none |
| `F26` | Gender-Identity Drop | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | `j09_banks_audit` (bank `88` episodes/`352` slots sẵn sàng), chờ nhãn người trong `j10_label_import` | `validated_labels_v3.json` + direct labels |
| `F27` | Visual Edit-Distance Cliff | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j02_recompute` (`e01_density_controlled`: partial Spearman `+0.1601..+0.3968` trên 16 mô hình, `CORRELATIONAL_ONLY`) | none |
| `F28` | BLIP-2 Blind Spot | `qualified` | `qualified` | `completed` | `benchmark_official_qrels_or_split` | `j01_parity`, `j06_aggregate` (`0/25` BH-FDR + `LayerNorm CV`), `j07_probes_fit` (đỉnh `L5` và suy giảm `L11` Q-Former) | none |
| `F29` | Pure Fusion Failure | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | `j01_parity`, `j02_recompute` (11/16 Holm sig EDIR), `j05_fusion_decomp` (`R@50 >= 98.9%` & `F-\|I+&T+` tới `11.86%`/`13.82%`), `j06_aggregate` | none |

---

## Mục 4. Kiểm định tương đương số học & Độ tin cậy nền tảng (`J00`, `J01`, `J02`)

### 4.1. `J00` — Preflight, Khóa Support V06 & Khóa cặp miền E16
- **Khóa support `V06` trên EDIR (`manifest/v06_edir_all_sibling_support.json`):** Tổng cộng có `3,500` truy vấn huấn luyện → `1,066` truy vấn có tất cả anh em cùng cảnh nằm trong caliper `0.06` (`30.46%`) → cắt tỉa đối xứng giữ lại **`n = 741` truy vấn (`retained_query_ids`)**. Chỉ số lệch hiệp biến chuẩn hóa (SMD) giữa 2 cánh đối chứng giảm mạnh: `sim_ref SMD` từ **`0.1383 → 0.0500`**, `edit_margin SMD` từ **`-0.0848 → -0.0069`**, bảo đảm so sánh `hard_samescene_matched_25pct` vs `hard_other_matched_25pct` không bị thiên vị độ khó khởi đầu.
- **Khóa cặp miền `E16` trên PinPoint (`manifest/j13_domain_lock.json`):** Chọn theo quy tắc `Domain A = miền nhiều truy vấn nhất` (**`Women's Fashion`**: `1,693` train queries, `285` distinct refs; `299` test queries) và `Domain B = miền ít truy vấn nhất thỏa điều kiện train>=200, refs>=32, val>=15, test>=30` nhằm tránh trùng lặp mẫu trong minibatch (**`Men's Fashion`**: `230` train queries, `42` distinct refs; `52` test queries).
- **Smoke check GME High-256 (`preflight.json`):** Kích thước ảnh gốc `[1920,1080]`, `[1500,1500]`, `[1200,800]` sinh lần lượt `252`, `256`, `247` visual tokens, VRAM đỉnh chỉ **`4.416 GiB`** trong `5.71s`.
- **Kiểm đếm thiếu nhãn V05:** Tổng `8,415` dòng `(image × axis)` thiếu nhãn người phân bố trên `train_combo (1,977 ảnh)`, `train_single (608)`, `dev_seen (30)`, `dev_unseen (30)`, `test_seen (80)`, `test_unseen (80)`.

### 4.2. `J01` — Parity Bảng A, Bảng B & Kiểm toán Runtime GME

#### Bảng A: Đối chứng độc lập Native Upstream ↔ Adapter (`ModelHandle`) & Bất biến nội bộ Adapter — `table_a_native_adapter.csv`
*(Thí nghiệm chạy mới trên GPU hậu `18735b7` tách bạch hoàn toàn nhánh suy luận gốc của từng repo third-party — KHÔNG import `ModelHandle` — khỏi kiểm định nội bộ batch/shuffle/chunk)*

| Mô hình | Tập | Tham chiếu Native độc lập (`native_reference_method`) | `native↔adapter max_abs` | `native↔adapter p99` | `non_tie_swaps` / `tie_swaps` | `top10_overlap` | Adapter `bs1 vs bs32` | Adapter `shuf vs bs32` | Adapter `chunk` / `fp64` |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| `clip4cir` | `edir` | `upstream_clip4cir_rn50x4_combiner_fp32_validate` (FP32) | `1.36e-3` | `6.61e-4` | `0` / `0` | `1.000` | `2.60e-4` | `1.78e-4` | `1.5e-7` / `1.5e-7` |
| `clip4cir` | `pinpoint` | `upstream_clip4cir_rn50x4_combiner_fp32_validate` (FP32) | `6.12e-4` | `5.09e-4` | `0` / `0` | `1.000` | `2.97e-4` | `1.85e-4` | `1.5e-7` / `1.9e-7` |
| `clip4cir` | `fashioniq` | `upstream_clip4cir_rn50x4_combiner_fp32_validate` (FP32) | `5.89e-4` | `4.19e-4` | `0` / `0` | `1.000` | `2.72e-4` | `1.45e-4` | `4.5e-7` / `1.3e-7` |
| `conesep` | `edir` | `upstream_conesep_extract_retrieval_compose_target_matmul_max` | `3.0e-7` | `1.1e-7` | `0` / `0` | `1.000` | `2.4e-7` | `2.4e-7` | `4.8e-7` / `NA` |
| `conesep` | `pinpoint` | `upstream_conesep_extract_retrieval_compose_target_matmul_max` | `3.1e-7` | `1.6e-7` | `0` / `0` | `1.000` | `2.7e-7` | `2.8e-7` | `3.6e-7` / `NA` |
| `conesep` | `fashioniq` | `upstream_conesep_extract_retrieval_compose_target_matmul_max` | `3.0e-7` | `2.2e-7` | `0` / `0` | `1.000` | `2.7e-7` | `3.0e-7` | `4.2e-7` / `NA` |
| `sprc` | `edir` | `upstream_sprc_extract_target_features_and_model_inference` | `8.6e-7` | `3.1e-7` | `0` / `0` | `1.000` | `7.0e-7` | `5.8e-7` | `3.6e-7` / `NA` |
| `sprc` | `pinpoint` | `upstream_sprc_extract_target_features_and_model_inference` | `2.5e-7` | `1.6e-7` | `0` / `0` | `1.000` | `2.7e-7` | `2.7e-7` | `2.1e-7` / `NA` |
| `sprc` | `fashioniq` | `upstream_sprc_extract_target_features_and_model_inference` | `2.4e-7` | `1.8e-7` | `0` / `0` | `1.000` | `2.4e-7` | `3.0e-7` | `3.0e-7` / `NA` |
| `dcnet` | `edir` | `upstream_dcnet_cenet_unchunked_7expert_logsoftmax` | `1.43e-2` | `9.00e-3` | `0` / `0` | `1.000` | `1.30e-2` | `8.23e-3` | `0.0` / `NA` |
| `dcnet` | `pinpoint` | `upstream_dcnet_cenet_unchunked_7expert_logsoftmax` | `5.70e-3` | `4.02e-3` | `0` / `0` | `1.000` | `5.03e-3` | `2.61e-3` | `0.0` / `NA` |
| `dcnet` | `fashioniq` | `upstream_dcnet_cenet_unchunked_7expert_logsoftmax` | `1.02e-2` | `5.41e-3` | `0` / `0` | `1.000` | `9.26e-3` | `6.08e-3` | `0.0` / `NA` |

- **Kết luận Bảng A:** Qua tham chiếu native upstream độc lập hoàn toàn (`0` chia sẻ code với `ModelHandle`), cả `12/12` cặp `(mô hình × tập)` đạt **`0` hoán đổi Top-1 (`non_tie_swaps = 0`, `tie_only_swaps = 0`)** và **`top10_overlap = 1.000`**. Sai số tuyệt đối `native ↔ adapter` ở `conesep`/`sprc` ở mức `2.4e-7..8.6e-7`, còn ở `clip4cir` phản ánh trung thực chênh lệch `FP32` native so với `amp.autocast` (`1.36e-3`, lớn hơn mức batch/chunk nội bộ `2.60e-4`) và ở `dcnet` phản ánh biến thiên số học `BatchNorm`/`log_softmax` (`5.70e-3..1.43e-2`) mà không làm sai lệch thứ hạng.

#### Bảng B: Tách bạch chứng nhận Publisher v3 so với Diagnostic FIQ G1+G2 — `table_b_publisher_v3.csv`
- **15/16 mô hình** (`trừ qure` là `not_in_fiq_g1_g2_ledger`) đều đạt `0_non_tie_swaps_verified` ở kiểm định nội bộ FIQ G1+G2, **nhưng không một mô hình nào được coi là đã chứng nhận EDIR/PinPoint bởi mỗi parity trên FashionIQ (`edir_pinpoint_certified_by_fiq = False` cho cả 16/16)**:
  - **9 mô hình (`clip4cir`, `dcnet`, `qure`, `sprc`, `mtst_ptha`, `csmcir`, `intent`, `conesep`, `airknow`):** `DIAGNOSTIC_ONLY_NO_V3_PUBLISH`.
  - **4 mô hình (`encoder`, `tgcir`, `hint`, `habit`):** `PARITY_STALE_PRE_FIX` (diagnostic G1+G2 hiện tại chuẩn xác nhưng publisher v3 chưa chạy lại).
  - **`limn`:** `PARITY_MANDATORY_SUBCHECK_FAILED` (1 lần đổi chỗ tie-only `#1 <-> #2` ở nhóm shirt: `516 vs 517`).
  - **`clvcnet` & `tme`:** `PARITY_EVIDENCE_MALFORMED` (30/30 role của CLVCNet chuẩn `<= 1.13e-6` nhưng bị vướng schema SHA256 hex / `prepare_clvc_tme_v3_plans`).

#### Kiểm toán Runtime GME (`gme_runtime_audit.json`)
- **Slice PinPoint `corpus_test` (`n_corpus_test = 8,609`, `n_test_queries = 1,337`):** `raw_mAP@10 = 0.2833`, `raw_R@1 = 0.3089`, `noref_mAP@10 = 0.3514`, `noref_R@1 = 0.5236`, `RefCopy@1 = 0.4921`, dtype lưu trữ `float16`, `v3_manifest_sha256_ok = true`, `v3_pp_full_cache_valid = true`.
- **Kiểm tra Forward trực tiếp (`forward_sample_audit`):** `runtime_param_dtype = torch.bfloat16`, `output_tensor_dtype = torch.float32`; độ lệch giữa suy luận live `<=224` với cache `fp16` của v3 có **`max_abs_diff = 0.000610`** và **`mean_cos = 0.999969`** (tương thích hoàn toàn để tái sử dụng cho `tok=64`). Trong khi đó, `preresize224` so với `native smart_resize` cho **`mean_cos = 0.97535`** (`max_abs_diff = 0.04656`), giải thích trực tiếp vì sao phải chạy thí nghiệm phân giải `J04`. `bs1 vs bs32 max_abs_diff = 0.00605`.

### 4.3. `J02` — Tính toán lại toàn bộ 16 mô hình với Cluster-Bootstrap 10k & Kiểm soát tương quan

#### Bảng E05 (`F29`/`F02`/`F03`): `Multimodal` vs `score_add_dev` với 95% Cluster-Bootstrap CI (10,000 draws) & Holm-Bonferroni

| Mô hình | EDIR `fus R@1` (`n=1003, g=958`) | EDIR `add_dev R@1` | EDIR `Δ (fus − add)` [95% CI] | Holm `p_adj` (EDIR) | PinPoint `fus R@1` (`n=1337, g=224`) | PinPoint `Δ (fus − add)` [95% CI] | FashionIQ `fus R@1` (`n=450, g=435`) | FashionIQ `Δ (fus − add)` [95% CI] |
|---|---:|---:|---|---|---:|---|---:|---|
| `clip4cir` | `0.2702` | `0.2861` | `-0.0160 [-0.0357, +0.0040]` | `0.4371` | `0.1032` | `+0.0120 [-0.0073, +0.0306]` (`p=.2441`) | `0.1422` | `+0.0156 [-0.0066, +0.0377]` (`p=.2300`) |
| `encoder` | `0.1615` | `0.2941` | **`-0.1326 [-0.1618, -0.1039]`** | **`0.0016`** ✓ | `0.1002` | `+0.0172 [-0.0015, +0.0370]` (`p=.0956`) | `0.1756` | `+0.0222 [-0.0066, +0.0509]` (`p=.1547`) |
| `tgcir` | `0.1765` | `0.2632` | **`-0.0867 [-0.1159, -0.0579]`** | **`0.0016`** ✓ | `0.0875` | `-0.0135 [-0.0339, +0.0059]` (`p=.2195`) | `0.1156` | `+0.0022 [-0.0175, +0.0219]` (`p=1.000`) |
| `limn` | `0.2303` | `0.3559` | **`-0.1256 [-0.1545, -0.0975]`** | **`0.0016`** ✓ | `0.1122` | **`-0.1099 [-0.1448, -0.0774]`** (`p=.0001`) | `0.1822` | `+0.0044 [-0.0272, +0.0357]` (`p=.8923`) |
| `clvcnet` | `0.1336` | `0.1196` | `+0.0140 [-0.0050, +0.0330]` | `0.4371` | `0.0135` | `+0.0052 [-0.0060, +0.0173]` (`p=.4600`) | `0.0511` | `+0.0244 [+0.0044, +0.0463]` (`p=.0308`) |
| `dcnet` | `0.1456` | `0.1356` | `+0.0100 [-0.0090, +0.0292]` | `0.4371` | `0.0157` | `+0.0075 [-0.0014, +0.0181]` (`p=.1969`) | `0.0733` | `+0.0733 [+0.0498, +0.0978]` (`p=.0001`) |
| `qure` | `0.2911` | `0.3759` | **`-0.0847 [-0.1151, -0.0543]`** | **`0.0016`** ✓ | `0.1653` | `+0.0359 [+0.0074, +0.0653]` (`p=.0172`) | `0.2111` | `+0.0378 [+0.0088, +0.0678]` (`p=.0203`) |
| `sprc` | `0.3619` | `0.4546` | **`-0.0927 [-0.1241, -0.0612]`** | **`0.0016`** ✓ | `0.2550` | **`+0.0905 [+0.0468, +0.1345]`** (`p=.0002`) | `0.2067` | `+0.0200 [-0.0067, +0.0472]` (`p=.2020`) |
| `mtst_ptha` | `0.3838` | `0.4367` | **`-0.0528 [-0.0821, -0.0230]`** | **`0.0032`** ✓ | `0.2371` | **`+0.0927 [+0.0559, +0.1308]`** (`p=.0001`) | `0.1444` | `-0.0267 [-0.0537, +0.0000]` (`p=.0782`) |
| `csmcir` | `0.2582` | `0.3789` | **`-0.1206 [-0.1529, -0.0890]`** | **`0.0016`** ✓ | `0.2334` | **`+0.0688 [+0.0376, +0.1015]`** (`p=.0001`) | `0.2422` | `+0.0556 [+0.0239, +0.0891]` (`p=.0011`) |
| `hint` | `0.2822` | `0.4237` | **`-0.1416 [-0.1732, -0.1104]`** | **`0.0016`** ✓ | `0.2259` | **`+0.1414 [+0.1049, +0.1799]`** (`p=.0001`) | `0.2467` | `+0.1044 [+0.0722, +0.1372]` (`p=.0001`) |
| `habit` | `0.2732` | `0.4227` | **`-0.1496 [-0.1819, -0.1167]`** | **`0.0016`** ✓ | `0.2169` | `+0.0516 [+0.0166, +0.0872]` (`p=.0046`) | `0.2644` | `+0.0644 [+0.0339, +0.0947]` (`p=.0001`) |
| `intent` | `0.2652` | `0.4237` | **`-0.1585 [-0.1911, -0.1260]`** | **`0.0016`** ✓ | `0.2461` | `+0.0606 [+0.0235, +0.0996]` (`p=.0028`) | `0.2467` | `+0.0267 [-0.0022, +0.0554]` (`p=.1045`) |
| `conesep` | `0.2512` | `0.4407` | **`-0.1894 [-0.2218, -0.1567]`** | **`0.0016`** ✓ | `0.2573` | `+0.0509 [+0.0152, +0.0867]` (`p=.0083`) | `0.2511` | `+0.0467 [+0.0154, +0.0783]` (`p=.0072`) |
| `airknow` | `0.2752` | `0.4287` | **`-0.1535 [-0.1850, -0.1220]`** | **`0.0016`** ✓ | `0.2408` | `+0.0292 [-0.0104, +0.0671]` (`p=.1402`) | `0.2511` | `+0.0489 [+0.0198, +0.0802]` (`p=.0023`) |
| `tme` | `0.3480` | `0.4287` | **`-0.0808 [-0.1125, -0.0486]`** | **`0.0016`** ✓ | `0.2513` | `+0.0314 [-0.0076, +0.0704]` (`p=.1225`) | `0.2511` | `+0.0111 [-0.0156, +0.0396]` (`p=.5363`) |

> Trên **GME-2B PinPoint** (`n=1,337, n_groups=224`): `raw_map10 = 0.1856 [0.1593, 0.2130]`, `noref_map10 = 0.2249 [0.1939, 0.2572]`, `ref_macro_raw_map10 = 0.1845`.

#### Kiểm soát tương quan `E01` (Visual Edit-Distance `F27`), Phân tầng độ hiếm `E03` (`F15`), Nhạy cảm trùng ảnh `PinPoint Overlap`, và Sẵn sàng Checkpoint `E17`

| Mô hình | `E01` Raw Spearman | `E01` Partial (ctrl density & cat) | `E03` `pos 1–2` (`n=203`) | `E03` `pos 3–5` (`n=260`) | `E03` `pos >5` (`n=874`) | PP Overlap `seen R@1` (`n=477`) | PP Overlap `unseen R@1` (`n=860`) | `Δ (seen − unseen)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clip4cir` | `0.2632` | `0.1948` | `0.0000` | `0.0731` | `0.1362` | `0.0901` | `0.1105` | `-0.0203` |
| `encoder` | `0.3589` | `0.2787` | `0.0000` | `0.0885` | `0.1270` | `0.0985` | `0.1012` | `-0.0026` |
| `tgcir` | `0.3908` | `0.3122` | `0.0345` | `0.0269` | `0.1178` | `0.0901` | `0.0860` | `+0.0041` |
| `limn` | `0.4137` | `0.3968` | `0.0296` | `0.0538` | `0.1487` | `0.1090` | `0.1140` | `-0.0049` |
| `clvcnet` | `0.4423` | `0.3149` | `0.0000` | `0.0038` | `0.0195` | `0.0189` | `0.0105` | `+0.0084` |
| `dcnet` | `0.4422` | `0.3326` | `0.0000` | `0.0038` | `0.0229` | `0.0210` | `0.0128` | `+0.0082` |
| `qure` | `0.2966` | `0.2584` | `0.0936` | `0.1538` | `0.1854` | `0.0901` | `0.2070` | `-0.1168` |
| `sprc` | `0.1726` | `0.1601` | `0.1133` | `0.1885` | `0.3078` | `0.1929` | `0.2895` | `-0.0967` |
| `mtst_ptha` | `0.1873` | `0.2033` | `0.0690` | `0.1808` | `0.2929` | `0.1488` | `0.2860` | `-0.1372` |
| `csmcir` | `0.3330` | `0.2893` | `0.0345` | `0.1462` | `0.3055` | `0.1971` | `0.2535` | `-0.0564` |
| `hint` | `0.2683` | `0.2037` | `0.0542` | `0.2115` | `0.2700` | `0.1719` | `0.2558` | `-0.0839` |
| `habit` | `0.3575` | `0.2890` | `0.0690` | `0.1423` | `0.2735` | `0.1551` | `0.2512` | `-0.0960` |
| `intent` | `0.3376` | `0.2607` | `0.0591` | `0.1346` | `0.3227` | `0.1950` | `0.2744` | `-0.0795` |
| `conesep` | `0.3481` | `0.2649` | `0.1084` | `0.1538` | `0.3227` | `0.2159` | `0.2802` | `-0.0643` |
| `airknow` | `0.3215` | `0.2603` | `0.1182` | `0.1462` | `0.2975` | `0.1614` | `0.2849` | `-0.1235` |
| `tme` | `0.2521` | `0.2391` | `0.1379` | `0.1731` | `0.3009` | `0.1887` | `0.2860` | `-0.0974` |

> **Lưu ý khoa học bắt buộc:** (1) `E01` gắn cờ `CORRELATIONAL_ONLY` vì dù kiểm soát mật độ và danh mục, biến thiên còn lại vẫn có thể phản ánh đặc trưng ảnh khó nội tại; (2) `E03` đếm **chỉ các positive chính thức trong qrel đã biết** (`known official qrel positives`), do đó không đồng nhất tuyệt đối với tổng số đáp án đúng ngữ nghĩa nếu qrel thiếu; (3) Trên PinPoint (`~15.45%` cặp có ảnh positive từng xuất hiện ở train), các mô hình hiện đại lại đạt `unseen R@1` cao hơn `seen R@1` (`-5.64pp` đến `-13.72pp`; `gme_2b`: `seen noref AP@10 = 0.1431` vs `unseen = 0.2703`, `-12.72pp`), bác bỏ giả thuyết cho rằng điểm PinPoint cao chỉ là nhờ "thuộc vẹt ảnh đích" trong train; (4) Ở `E04 FDR Audit` (`n=212` test), BH-FDR cố định vượt `201/212` (so với `198/212` khi dùng `p_perm_k25`, có `11` ô lật biên `7 boot-only / 4 perm-only`); (5) Ở `E17`, 13/16 mô hình không lưu checkpoint trung gian giữa các epoch, chỉ có 6 quỹ đạo tái huấn luyện trực tiếp (`clip4cir, conesep, sprc × {v1_full3500, v2_caliper322}`).

---

## Mục 5. Khảo sát hành vi & Thí nghiệm nhân quả độ phân giải trên MLLM `GME-Qwen2-VL-2B` (`J03`, `J04`)

### 5.1. `J03` — Hành vi của `GME-2B` dưới chuẩn `low64` (`min=max=64` visual tokens)
- **E12 Paraphrase Brittleness (`266` nhóm chuẩn, `2,620` cặp so sánh):**
  - `raw_ap10_mean_across_groups = 0.1827`, `raw_ap10_worst_across_groups = 0.1165`.
  - Tỷ lệ lật Top-1 giữa 2 cách diễn đạt đồng nghĩa (`mean_pair_flip_rate`) lên tới **`38.49%`**: phân rã `2,620` cặp gồm `1,587` giống hệt Top-1 (`60.57%`), **`548`** cùng sai khác Top-1 (`20.92%`), **`167`** đúng→sai, **`219`** sai→đúng, và **`99`** cùng đúng khác Top-1. MLLM 2B vẫn phụ thuộc nặng vào bề mặt câu chữ.
- **E06 `F20` Open-Ended Difference (`n=105`):**
  - `explicit_blue_1of4`: `valid_hit1 = 68.57%` → `negated_not_red_3of4`: **`57.14%`** (`-11.43pp`) → `open_another_color_3of4`: **`51.43%`** (`-17.14pp`).
- **E12 `F25` Homophone Hijack (`token-matched`):**
  - Nhóm **`true_homophone` (`n=118`):** Chiều dài token trung bình **khớp tuyệt đối** (`orig = 13.703`, `homophone = 13.703`), nhưng điểm sụt ở `homophone` (**`-0.0256`**) nặng gấp `2.55×` so với `typo` (`-0.0100`) và `2.25×` so với `synonym` (`-0.0114`).
  - Nhóm **`near_homophone` (`n=47`):** `delta_homophone = -0.0183` (`14.40` tok) vs `delta_typo = -0.0114` vs `delta_synonym = -0.0183`. Điều này tái xác nhận trên MLLM và đối chiếu sạch 14 specialist trong `j02_f25_reused` (ví dụ `clip4cir` `true_homophone n=73`: `-0.0290` vs typo `-0.0163`; `qure`: `-0.0767` vs `-0.0274`; `intent`: `-0.0738` vs `-0.0348`; kèm gia tăng lực kéo sai `delta_fus_pull_hijack_hom_minus_typo = +0.0704` ở `clip4cir`).
- **`E08` Banks mới cho GME (`j03`):** Đã ghi nhận `214` dòng EDIR và `88` dòng FIQ sẵn sàng khóa ngân hàng ứng viên trong `J09`.

### 5.2. `J04` — Thí nghiệm nhân quả 2×2 Độ phân giải (`tok=64` vs `tok<=256` giữ tỷ lệ khung hình gốc) trên EDIR `28,645`
- **Ngân sách visual tokens đo thực nghiệm (`n=120` mẫu gallery):** `low64` min `48`, max `64`, **TB `57.04`** (`0% > 64`); `high256` min `225`, max `256`, **TB `243.19`** (`100% > 64`).

| Ô 2×2 (`Query_Gallery`) | Toàn tập EDIR `R@1` (`n=1003`) | `R@10` | `Scene@1` | `FWS_R@1` | `F08_geom` (`n=40` R@1 / FWS) | `F09_card` (`n=35` R@1 / FWS) | `F10_ocr` (`n=55` R@1 / FWS) | `F23_gaze` (`n=5` R@1 / FWS) | `F28_blip2` (`n=35` R@1 / FWS) |
|---|---:|---:|---:|---:|---|---|---|---|---|
| **`Low_Low`** (`64, 64`) | `0.3440` | `0.9412` | `0.9172` | `0.3829` | `0.325 / 0.325` | `0.257 / 0.314` | `0.309 / 0.309` | `0.000 / 0.200` | `0.286 / 0.371` |
| **`High_Low`** (`256, 64`) | `0.3649` | `0.9531` | `0.9312` | `0.4018` | `0.325 / 0.350` | `0.257 / 0.286` | `0.273 / 0.327` | `0.200 / 0.200` | `0.257 / 0.343` |
| **`Low_High`** (`64, 256`) | `0.4197` | `0.9561` | `0.9292` | `0.4586` | `0.425 / 0.450` | `0.314 / 0.429` | `0.364 / 0.382` | `0.000 / 0.200` | `0.343 / 0.429` |
| **`High_High`** (`256, 256`) | **`0.4277`** | **`0.9631`** | **`0.9412`** | `0.4566` | **`0.450 / 0.475`** | **`0.314 / 0.371`** | **`0.400 / 0.418`** | `0.000 / 0.200` | **`0.400 / 0.429`** |

**So sánh ghép cặp nhân quả (`10,000` cluster-bootstrap draws, `9,999` permutations):**
1. **`High_Low − Low_Low` (Chỉ tăng phân giải Query):** `ΔR@1 = +0.0209 [+0.0040, +0.0385], p=0.0264`; `ΔR@10 = +0.0120, p=0.0110`; `ΔScene@1 = +0.0140, p=0.0176`; `ΔFWS = +0.0189 [+0.0020, +0.0361], p=0.0416`.
2. **`Low_High − Low_Low` (Chỉ tăng phân giải Gallery):** **`ΔR@1 = +0.0758 [+0.0470, +0.1044], p=0.0001`**; `ΔR@10 = +0.0150, p=0.0191`; `ΔScene@1 = +0.0120, p=0.0985`; **`ΔFWS = +0.0758 [+0.0460, +0.1054], p=0.0001`**.
3. **`High_High − Low_Low` (Tăng cả hai chiều):** **`ΔR@1 = +0.0837 [+0.0542, +0.1135], p=0.0001`**; `ΔR@10 = +0.0219 [+0.0099, +0.0343], p=0.0007`; `ΔScene@1 = +0.0239 [+0.0100, +0.0384], p=0.0018`; **`ΔFWS = +0.0738 [+0.0433, +0.1037], p=0.0001`**.

> **Phát hiện cơ chế quan trọng:** Việc giữ chi tiết phân giải cao ở **ảnh ứng viên gallery (`Low_High`)** đóng góp tới `~90%` tổng mức tăng `R@1` (`+7.58pp` trên tổng `+8.37pp`) và `100%` mức tăng phân biệt nội cảnh `FWS` (`+7.58pp`). Một hệ thống CIR ép gallery xuống độ phân giải thấp (`64` token hoặc `224×224`) sẽ tự làm mù chính nó khỏi chi tiết mịn bất kể bộ fusion câu truy vấn có tinh vi đến đâu. *(Ghi chú E11: điểm `F10_ocr` đo phân biệt ứng viên chi tiết mịn, không phải độ chính xác nhận dạng ký tự OCR).*

---

## Mục 6. Phân rã cơ chế tổng hợp đa phương thức (`J05`, `J06`, `J07`)

### 6.1. `J05` — Phân rã Shortlist Top-50, Tháp đơn phương thức & Lỗi tổng hợp thuần `F- | I+&T+`

#### EDIR (`n=1,003`) & PinPoint (`n=1,337`) — Tổng hợp 16 mô hình specialist + GME-2B

| Mô hình | EDIR `mm R@1 / R@10 / R@50` | EDIR `img R@1` | EDIR `txt R@1` | EDIR `add R@1` | EDIR `F-\|I+&T+` (`cond/both`, Wilson CI) | EDIR `resc / harm` | PinPoint `mm R@1 / R@50` | PinPoint `img R@1 / txt R@1` | PinPoint `F-\|I+&T+` (`cond/both`) | PinPoint `resc / harm` |
|---|---|---|---|---|---|---|---:|---|---|---|
| `clip4cir` | `0.2702 / 0.9551 / 0.9890` | `0.1406` | `0.0349` | `0.2861` | `0/299` (`0.0000`, `[0, .0127]`) | `46 / 62` | `0.1032 / 0.7607` | `0.0082 / 0.0800` | `1/634` (`0.0016`) | `43 / 60` |
| `encoder` | `0.1615 / 0.9691 / 0.9950` | `0.1426` | `0.0179` | `0.2941` | `18/272` (`0.0662`, `[.042, .102]`) | `55 / 188` | `0.1002 / 0.8025` | `0.0082 / 0.1406` | `0/611` (`0.0000`) | `61 / 68` |
| `tgcir` | `0.1765 / 0.9511 / 0.9831` | `0.1545` | `0.0110` | `0.2632` | `1/265` (`0.0038`, `[.001, .021]`) | `73 / 160` | `0.0875 / 0.8108` | `0.0082 / 0.1025` | `3/641` (`0.0047`) | `71 / 32` |
| `limn` | `0.2303 / 0.9601 / 0.9840` | `0.1456` | `0.0877` | `0.3559` | `5/292` (`0.0171`, `[.007, .039]`) | `52 / 178` | `0.1122 / 0.8317` | `0.0082 / 0.1780` | `2/620` (`0.0032`) | `67 / 102` |
| `clvcnet` | `0.1336 / 0.6700 / 0.7896` | `0.1286` | `0.0000` | `0.1196` | `13/196` (`0.0663`, `[.039, .110]`) | `54 / 40` | `0.0135 / 0.2588` | `0.0082 / 0.0015` | `58/487` (`0.1191`) | `83 / 186` |
| `dcnet` | `0.1456 / 0.7488 / 0.8395` | `0.1386` | `0.0000` | `0.1356` | `28/236` (`0.1186`, `[.083, .166]`) | `55 / 45` | `0.0157 / 0.2633` | `0.0082 / 0.0000` | `59/427` (`0.1382`) | `96 / 136` |
| `qure` | `0.2911 / 0.9791 / 0.9960` | `0.1486` | `0.1027` | `0.3759` | `24/294` (`0.0816`, `[.055, .119]`) | `81 / 166` | `0.1653 / 0.8160` | `0.0082 / 0.1197` | `15/655` (`0.0229`) | `77 / 117` |
| `sprc` | `0.3619 / 0.9651 / 0.9920` | `0.1386` | `0.1406` | `0.4546` | `34/340` (`0.1000`, `[.072, .136]`) | `88 / 181` | `0.2550 / 0.8384` | `0.0082 / 0.1242` | `12/660` (`0.0182`) | `136 / 118` |
| `mtst_ptha` | `0.3838 / 0.9731 / 0.9960` | `0.1396` | `0.1147` | `0.4367` | `25/317` (`0.0789`, `[.054, .114]`) | `89 / 142` | `0.2371 / 0.8355` | `0.0082 / 0.1286` | `20/632` (`0.0316`) | `130 / 129` |
| `csmcir` | `0.2582 / 0.9462 / 0.9870` | `0.1336` | `0.0967` | `0.3789` | `30/277` (`0.1083`, `[.077, .150]`) | `79 / 200` | `0.2334 / 0.8878` | `0.0082 / 0.1309` | `4/632` (`0.0063`) | `145 / 37` |
| `hint` | `0.2822 / 0.9840 / 0.9970` | `0.1386` | `0.0887` | `0.4237` | `26/301` (`0.0864`, `[.060, .124]`) | `65 / 207` | `0.2259 / 0.8467` | `0.0082 / 0.1092` | `8/605` (`0.0132`) | `125 / 92` |
| `habit` | `0.2732 / 0.9811 / 0.9950` | `0.1436` | `0.0897` | `0.4227` | `22/305` (`0.0721`, `[.048, .107]`) | `76 / 226` | `0.2169 / 0.8497` | `0.0082 / 0.1025` | `12/647` (`0.0185`) | `116 / 93` |
| `intent` | `0.2652 / 0.9811 / 0.9970` | `0.1426` | `0.1077` | `0.4237` | `18/310` (`0.0581`, `[.037, .090]`) | `70 / 229` | `0.2461 / 0.8781` | `0.0082 / 0.1167` | `10/648` (`0.0154`) | `116 / 63` |
| `conesep` | `0.2512 / 0.9821 / 0.9970` | `0.1416` | `0.1037` | `0.4407` | `22/308` (`0.0714`, `[.048, .106]`) | `68 / 258` | `0.2573 / 0.8818` | `0.0082 / 0.1316` | `1/648` (`0.0015`) | `106 / 48` |
| `airknow` | `0.2752 / 0.9801 / 0.9980` | `0.1436` | `0.1037` | `0.4287` | `25/315` (`0.0794`, `[.054, .115]`) | `65 / 219` | `0.2408 / 0.8751` | `0.0082 / 0.1174` | `3/634` (`0.0047`) | `118 / 74` |
| `tme` | `0.3480 / 0.9472 / 0.9831` | `0.1406` | `0.1176` | `0.4287` | `29/312` (`0.0929`, `[.065, .130]`) | `93 / 174` | `0.2513 / 0.8384` | `0.0082 / 0.1571` | `11/648` (`0.0170`) | `127 / 98` |

- **Trên FashionIQ (J05 thống nhất `R@10 / R@50`; ghi chú `limn`/`clvcnet` là per-category nên vắng ở unified `coverage_and_ranking`):** Toàn bộ 14 mô hình unified đạt `mm R@10` từ `0.2617` (`dcnet`) tới `0.5433` (`conesep`), đều cao hơn `img R@10` (`0.0200–0.0967`) và `txt R@10` (`0.0050–0.3750`), với `F-\|I+&T+` rất thấp (`0/362` ở `csmcir/tme`, `0/345` `conesep`, `1/344` `intent`, `1/227` `dcnet`, `2/295` `clvcnet`).
- **Trên GME-2B EDIR (`j05 gme_edir_shortlist_k50`):** `coverage_R@50 = 0.9850` (`98.50%`), `full_fus_R@1 = 0.3440`, `full_add_dev_R@1 = 0.3170` (`α_dev = 0.45`), `shortlist50_rerank_fus_R@1 = 0.3440` (`0.0` sai khác ở kiểm soát cùng điểm), `fus − add_dev R@1 = +0.0269 [+0.0030, +0.0509], p = 0.0356`, `f29_cond_rate_pairwise = 3/292 (1.03%)`, **`rescue = 221` vs `harm = 91`**. Điều này khẳng định nút thắt tổng hợp `F29` trên EDIR xuất phát chủ yếu từ kiến trúc combiner/Q-Former cố định của specialist, trong khi MLLM joint attention (GME) có khả năng giải quyết xung đột tốt hơn cộng tuyến tính đơn giản (`221` ca cứu so với `91` ca làm hại).

### 6.2. `J06` — Can thiệp nhân quả đa tầng Q-Former & Ablation CLIP4Cir (`480` cảnh độc lập)
- **Kiểm tra bit-exact no-op parity (`noop`):** Cả `conesep` và `sprc` ghi nhận `max_abs_feat_diff = 0.0` qua `15` batch hook calls. Ở `conesep`, vì đọc duy nhất token `[CLS]` vị trí `32` ở tầng cuối, tác động tại tầng `11` lên token `0:32` là no-op nên đã được loại khỏi họ `25` phép thử BH-FDR.
- **Kết quả can thiệp Top-4 norm mask vs 3-seed Sham rand-4 mask (`conesep` L0..L10 + `late_7_10`; `sprc` L0..L11 + `late_8_11`):**
  - Tổng thể `fdr_family`: `alpha = 0.05`, `n_tests = 25`, **`n_rejected = 0`**.
  - Các điểm đáng chú ý trước khi hiệu chỉnh FDR:
    - `conesep L8`: `R@1 = -1.46pp [-2.64, -0.42], p=0.0135`, `FWS = -1.25pp, p=0.0576, bh_q=0.72`; `L5`: `FWS = +1.18pp, p=0.1806`; `late_7_10`: `R@10 = -0.69pp, p=0.0639`, `margin = -0.00149, p=0.0002` nhưng `FWS = +0.42pp, p=0.6532, bh_q=0.8986`.
    - `sprc L6`: `R@1 = -2.01pp [-3.96, -0.14], p=0.0420`, `FWS = -2.08pp, p=0.0345, bh_q=0.72`; `late_8_11`: `R@1 = -2.92pp [-5.63, -0.21], p=0.0390`, `R@10 = -3.33pp, p=0.0008`, `FWS = -2.29pp, p=0.0913, bh_q=0.7608`.
  - **Cơ chế phân bố chuẩn L2 giải thích vì sao mask Top-4 không khác biệt mạnh so với Random-4 (`within_query_cv_mean`):**
    - Ở `conesep`, từ `L0 (0.1480)` → `L5 (0.0387)` → `L6 (0.0390)` → `L10 (0.0591)`, `LayerNorm` nén chuẩn các token truy vấn `0:31` về độ dài gần như đồng đều (`CV ~4–6%`), nên xóa 4 token norm cao nhất gần tương đương xóa 4 token bất kỳ (`top1_vs_top5_ratio` chỉ `1.008–1.058`).
    - Ở `sprc` (two-pass), `within_query_cv_mean` nhảy vọt ở các tầng cuối `L9 (0.2991)`, `L10 (0.3616)`, `L11 (0.3510)` (`top1_vs_top5_ratio = 1.948` ở L11), trùng với việc chặn cụm `late_8_11` gây tụt `R@10 -3.33pp (p=0.0008)` và `R@1 -2.92pp (p=0.0390)`.
  - **Kỷ luật suy luận:** Không có ý nghĩa thống kê sau BH-FDR **không đồng nghĩa** kết luận tương đương nếu không có biên tương đương định trước nằm gọn trong 95% CI.
- **Ablation trên `clip4cir` (`480` truy vấn):**
  - `baseline`: `R@1 = 29.17%`, `R@10 = 94.38%`, `Scene@1 = 96.67%`, `FWS_R@1 = 30.00%`, `margin = -0.01735`.
  - `combiner_mlp_zero` (triệt nhánh phi tuyến MLP): `R@1 = 28.33%`, `R@10 = 93.75%`, `Scene@1 = 96.67%`, `FWS_R@1 = 29.38%` → cho thấy phần lớn năng lực ở checkpoint pretrained dựa vào nhánh tổ hợp lồi!
  - `combiner_convex_zero` (triệt nhánh lồi): `R@1 = 0.00%`, `R@10 = 0.00%`, `Scene@1 = 0.00%`, `FWS_R@1 = 17.92%` → sụp đổ hoàn toàn.
  - **`vis_zero` (triệt tiêu đặc trưng ảnh tham chiếu `I_ref`):** `R@1` rơi `29.17% → 3.75%`, `R@10` rơi `94.38% → 16.46%`, `Scene@1` rơi `96.67% → 11.04%`, nhưng **`ForcedWithinScene_R@1` lại tăng vọt từ `30.00% → 41.46%` (`+11.46pp`)** (`margin` tăng từ `-0.01735` lên `-0.00428`). Đây là bằng chứng nhân quả sắc nét chứng minh `I_ref` giữ vai trò "mỏ neo tìm đúng cảnh (`Scene@1`)" nhưng đồng thời áp đặt lực bảo thủ kéo lệch thứ hạng trong nội cảnh!

### 6.3. `J07` — Linear Probing theo tầng với đối chứng từ vựng TF-IDF & hoán vị nhóm `stem_base`

> **Ghi chú kỹ thuật & ngữ nghĩa (cập nhật tính lại trên CPU `v4.1`):** Toàn bộ `102` probe trên `.npz` đã lưu được tính lại kèm: (i) **95% Cluster-Bootstrap CI theo `958` cụm `stem_base`** cho cả `Balanced Accuracy` và `AUROC`; (ii) đối chứng hoán vị bảo toàn chính xác cân bằng lớp theo nhóm kích thước stem (`B=20` lượt, `shuf ~0.49–0.51 ± 0.04`); và (iii) kiểm định ghép cặp theo cụm + hiệu chỉnh **`BH-FDR`** cho từng họ tương phản tầng (`l5_minus_l11`, `l5_minus_post_fusion_out`, `clip4cir_pre_txt_minus_post_fusion_comb`, `model_minus_lexical`). Nhãn vẫn là `dataset_edit_category_tag` (mà baseline từ vựng `TF-IDF` đã đạt `0.8087–0.9582`).

| Mô hình / Tầng | `negation` (lex=`0.9292`) | `color` (lex=`0.9056`) | `spatial` (lex=`0.8087`) | `cardinality` (lex=`0.9083`) | `action` (lex=`0.9582`) | `material` (lex=`0.8526`) |
|---|---:|---:|---:|---:|---:|---:|
| **`clip4cir` / `pre_vis_rn50x4`** | `0.5738` | `0.5172` | `0.5590` | `0.5994` | `0.7966` | `0.6159` |
| **`clip4cir` / `pre_txt_rn50x4`** | `0.8475` | **`0.9109`** | **`0.7835`** | **`0.8604`** | **`0.9539`** | **`0.8743`** |
| **`clip4cir` / `post_fusion_comb`** | **`0.8214`** | **`0.8900`** | **`0.7460`** | **`0.8288`** | **`0.9269`** | **`0.8529`** |
| **`conesep` / `pre_vis_vit_mean`** | `0.5611` | `0.5073` | `0.5125` | `0.6170` | `0.8337` | `0.5857` |
| **`conesep` / `qformer_l0`** | `0.7095` | `0.7058` | `0.6236` | `0.7472` | `0.8697` | `0.6774` |
| **`conesep` / `qformer_l3`** | `0.6902` | `0.7502` | `0.6525` | `0.7233` | `0.9137` | `0.7573` |
| **`conesep` / `qformer_l5` (ĐỈNH)** | **`0.7673`** | `0.8482` | **`0.7739`** | **`0.7916`** | **`0.9672`** | `0.8113` |
| **`conesep` / `qformer_l8`** | `0.6956` | **`0.8528`** | `0.6295` | `0.7524` | `0.9269` | **`0.8221`** |
| **`conesep` / `qformer_l11`** | `0.6308` | `0.6996` | `0.5726` | `0.6979` | `0.8729` | `0.6776` |
| **`conesep` / `post_fusion_out`** | `0.6550` | `0.6818` | `0.5713` | `0.7309` | `0.8745` | `0.7253` |
| **`sprc` / `pre_vis_vit_mean`** | `0.5611` | `0.4964` | `0.5135` | `0.6170` | `0.8337` | `0.5857` |
| **`sprc` / `qformer_l0`** | `0.6951` | `0.6993` | `0.6244` | `0.7368` | `0.8623` | `0.6663` |
| **`sprc` / `qformer_l3`** | `0.6958` | `0.7174` | `0.6676` | `0.7105` | `0.9206` | `0.7797` |
| **`sprc` / `qformer_l5` (ĐỈNH)** | **`0.7601`** | **`0.8537`** | **`0.7612`** | **`0.8070`** | **`0.9666`** | `0.7787` |
| **`sprc` / `qformer_l8`** | `0.7322` | `0.7893` | `0.6496` | `0.7701` | `0.9248` | `0.8004` |
| **`sprc` / `qformer_l11`** | `0.7149` | `0.7380` | `0.6088` | `0.7348` | `0.9015` | `0.7245` |
| **`sprc` / `post_fusion_out`** | `0.6750` | `0.7730` | `0.6617` | `0.7580` | `0.9333` | **`0.8269`** |

**Phân tích cơ chế, kiểm soát thống kê `BH-FDR` & giới hạn nhân quả (`J07`):**
1. **`pre_vis` chỉ gần mức ngẫu nhiên (`~0.50–0.57`) cho `color`, `spatial`, `negation`**, chứng tỏ nhận biết ý định sửa đến từ kênh văn bản, ngoại trừ `action` (`0.80–0.83`) do tương quan ngữ cảnh trong EDIR.
2. **Tương phản trong nội bộ Q-Former không dính nhiễu gộp (`l5_minus_l11`, cùng `mean_32_query_tokens_768d` & cùng `PCA256`):** Có **`10/12` phép kiểm định vượt BH-FDR (`α=0.05`)**: `conesep` giảm có ý nghĩa ở `6/6` nhãn (`+9.36pp` đến `+20.13pp`, `q_BH <= 0.0141`, lớn nhất ở `spatial +20.13pp [+12.47,+28.01]` và `color +14.86pp [+6.87,+22.68]`); `sprc` giảm có ý nghĩa ở `4/6` nhãn (`spatial +15.24pp q=0.0002`, `color +11.57pp q=0.0087`, `cardinality +7.22pp q=0.0360`, `action +6.51pp q=0.0087`; còn `negation +4.52pp q=0.1166`, `material +5.43pp q=0.1166`). Ngược lại ở `clip4cir` (`pre_txt` vs `post_fusion_comb`, đều `640d→PCA256`), **`0/6` phép kiểm định vượt BH-FDR** (`+2.09pp..+3.76pp`, `q_BH >= 0.3207`).
3. **Nhiễu phương pháp ở tầng cuối (`l5_minus_post_fusion_out`, gắn cờ `pooling_and_pca_confound_warning = True`):** Dù `8/12` vượt BH-FDR, so sánh từ `qformer_l5` sang `post_fusion_out` đồng thời đổi **cả kiểu gộp** (`trung bình 32 query token 768-d`, bỏ token `[CLS]` số 32 → **chiếu token `[CLS]` `256-d`** ở lượt 1 trên `conesep` / lượt 2 trên `sprc`) **lẫn nén `PCA-256`** (`768d→256d` ở `L5` so với `256d` gốc ở `post_fusion_out`). Đặc biệt ở `sprc`, `post_fusion_out` (`0.7730` trên `color`, `0.8269` trên `material`) thực chất *cao hơn* `qformer_l11` (`0.7380` và `0.7245`). Ngoài ra với đối chứng hoán vị `B=20`, độ chính xác mô hình vượt mức hoán vị `+17.9pp` đến `+35.0pp` (`shuf ~0.50 ± 0.04`), dù `min p = 1/21 = 0.0476` khiến `q_BH` rời rạc dừng ở `0.0528`.
4. **Giới hạn nhân quả (thu hẹp theo phản biện):** `J07` hoàn toàn là phép dò tuyến tính quan sát trên `dataset_edit_category_tag` và **KHÔNG có thí nghiệm loại bỏ/can thiệp `LayerNorm`**. Do đó **KHÔNG thể kết luận `LayerNorm` gây mất thông tin**; cách giải thích cạnh tranh hợp lệ là phép chiếu hướng đích (`task-aligned projection`) tách các chỉ dẫn cụ thể về phía ảnh đích (ví dụ `"đổi sang đỏ"` vs `"đổi sang xanh"` tách nhau trong không gian ảnh đích thay vì gom thành một siêu phẳng `"color"` chung).
5. **3 Tác vụ visual-truth bị khóa đúng quy định:** `visual_gaze_direction` (chỉ có 5 mẫu thật), `visual_limb_pose_truth` (loại bỏ proxy regex 11/45 FP), `visual_object_count_truth` (thiếu nhãn đếm dày trên từng ảnh) — không lẫn `edit_category` với visual ground truth.

---

## Mục 7. Kiểm chứng cấu trúc tổ hợp ngữ nghĩa (`J08` — `F05`, `F06`, `F07`, `F20`)

### 7.1. `F06` — Caption Primacy Bias (Cân bằng 2 họ thuộc tính `n=44 × 2 = 88`)
Khi tách cân đối chiều dài mệnh đề trung bình (`mean_clause_char_len_diff_B_minus_A = 7.943` ký tự) theo 2 họ `pattern_print` và `sleeve_length`:
- **`pattern_print` (`n=44`):** `clip4cir` `acc A=0.4545 vs B=0.3864 (Δ=+0.0682, p=0.3709)`; `conesep` `0.4773 vs 0.5000 (Δ=-0.0227, p=1.00)`; `sprc` `0.5227 vs 0.5227 (Δ=0.0, p=1.00)`; `gme_2b` `0.4091 vs 0.3864 (Δ=+0.0227, p=1.00)`.
- **`sleeve_length` (`n=44`):** `clip4cir` `0.7500 vs 0.7045 (Δ=+0.0455, p=0.5096)`; `conesep` `0.5000 vs 0.5000 (Δ=0.0, p=1.00)`; `sprc` `0.6591 vs 0.6591 (Δ=0.0, p=1.00)`; `gme_2b` `0.6136 vs 0.6136 (Δ=0.0, p=1.00)`.
- **Kết luận `F06`:** Không có sự thiên lệch thứ tự có ý nghĩa thống kê trên `acc` lẫn `margin` (`p=0.08..0.86`). Phán quyết `qualified` được bảo toàn.

### 7.2. `F05` — Attribute Misbinding (`n=32` / chế độ, cùng ảnh tham chiếu trung tính)

| Mô hình | `dual_orig_AB` | `dual_orig_BA` | `dual_swap_AB` | `dual_swap_BA` | `shared_neutral_AB` | `shared_neutral_BA` | Mức sụt `orig → swap` |
|---|---:|---:|---:|---:|---:|---:|---|
| `clip4cir` | `0.8438` | `0.9375` | `0.5312` | `0.7812` | `0.6875` | `0.8438` | `-31.3pp / -15.6pp` |
| `conesep` | `0.8438` | `0.8438` | `0.3438` | `0.5312` | `0.7188` | `0.5938` | **`-50.0pp / -31.3pp`** |
| `sprc` | `0.8438` | `0.9375` | `0.5625` | `0.6562` | `0.8438` | `0.7188` | `-28.1pp / -28.1pp` |
| `gme_2b` | `0.8750` | `0.7500` | `0.5000` | `0.5000` | `0.7812` | `0.6562` | `-37.5pp / -25.0pp` |

> Đây là bằng chứng nhất quán cho **`F05`**: ngay cả **GME-2B** cũng sụt xuống mức ngẫu nhiên **`0.5000` (`50%`)** ở cả hai chiều `dual_swap_AB` và `dual_swap_BA`, cho thấy biểu diễn vector đơn (hoặc token chiếu cuối) trộn lẫn thuộc tính kiểu bag-of-attributes hơn là gắn chặt `(thực thể ↔ thuộc tính)`.

### 7.3. `F07 / F20` — Pseudo-Relative & Open-Ended trên thuộc tính phi-màu (`n=44` / họ)
- **`explicit_has_B` (`verified_4state_attr`):** `hit_in_has_B` khá cao trên `sleeve_length` (`79.5%–95.5%`) và `pattern_print` (`68.2%–84.1%`), nhưng tỷ lệ đúng đồng thời toàn trạng thái (`hit_state11`) chỉ **`11.4%–34.1%`**.
- **`relative_more_B` (`pending_human_verification`):** `sleeve_length` đạt `75.0%–95.5%` ở `hit_in_has_B`, còn `pattern_print` tụt xuống `27.3%–61.4%` (`conesep 27.3%`, `gme_2b 40.9%`, `sprc 47.7%`).
- **`open_different_B` (`pending_human_verification`):** Sụt giảm mạnh đồng loạt ở `sleeve_length` (`31.8% clip4cir`, `36.4% gme_2b`, `40.9% conesep`, `45.5% sprc`) và `pattern_print` (`40.9%–63.6%`), với `hit_state11` rơi xuống chỉ **`4.5%–20.5%`**.

---

## Mục 8. Can thiệp huấn luyện có đối chứng: `V06` Same-Scene Lock (`J12`) & `E16` Chuyển giao 2 miền (`J13`)

### 8.1. `J12 (V06 — F14)` — 27 lượt chạy trên `EDIR support_n=741` (tính lại paired cluster CI + seed variance trên `test n=1,003 / 958 scenes`)

> **Làm rõ điểm khởi tạo (`Init Provenance` — sửa sai diễn giải `v4.0`):** Kiểm tra trực tiếp [`workbench/probes/train_arms.py`](../../../probes/train_arms.py) xác nhận cả 3 mô hình trong `J12` đều bắt đầu từ **trọng số pretrain nền chưa fine-tune CIR trên EDIR**: **`clip4cir`** nạp CLIP **`RN50x4` OpenAI pretrained + module `Combiner(640, 2560, 5120)` khởi tạo ngẫu nhiên mới hoàn toàn** (có `dynamic_scalar = sigmoid(~0) ≈ 0.5` tạo hiệu ứng giống baseline cộng 50/50 không thiên vị cảnh: `R@1=29.21%, Scene@1=84.75%, FWS=34.90%`, hoàn toàn **không phải** checkpoint đã fine-tune); `conesep` dùng `BLIP-2 pretrain + prompt_load`; `sprc` dùng `blip2_cir_align_prompt pretrain`. (Ghi chú provenance: `_state_hash` ở lượt train `18735b7` băm 4096 byte đầu mỗi tensor và checkpoint trung gian đã xóa theo dọn đĩa nên không giả lập hash hồi tố; mã `_state_hash` đã sửa băm toàn bộ tensor cho mọi lượt chạy tương lai).

| Mô hình | Trạng thái `Init` (`R@1 / Scene@1 / FWS`) | `hard_other` / `hard_same` (`FWS` TB 3 seed) | `ΔFWS_R@1` (trung bình & 3 seed) | **Query-Cluster 95% CI** (`n=1003, g=958`) | **Training-Seed `sd` & `t_95% CI`** (`df=2`) | Nguồn bất định trội (`SE_q / SE_seed`) & Cổng `F14` |
|---|---|---|---|---|---|---|
| **`clip4cir`** | `0.2921 / 0.8475 / 0.3490` | `0.1871 / 0.1997` | **`+1.26pp`** (`+3.19, +0.60, 0.00pp`) | `[-0.10, +2.64]pp` (`p=0.0816`) ✗ | `sd=1.70pp`, `[-2.95, +5.48]pp` (`2/3` dương) ✗ | `training_seed` (`0.70 / 0.98pp`) → **KHÔNG ĐẠT** |
| **`conesep`** | `0.1466 / 0.3819 / 0.3978` | `0.3626 / 0.4025` | **`+3.99pp`** (`+3.89, +4.79, +3.29pp`) | **`[+2.34, +5.68]pp` (`p=0.0001`)** ✓ | **`sd=0.75pp`, `[+2.12, +5.86]pp` (`3/3` sig)** ✓ | `query_sampling` (`0.84 / 0.43pp`) → **ĐẠT CẢ 2 CỔNG** |
| **`sprc`** | `0.0319 / 0.0967 / 0.2512` | `0.4121 / 0.4347` | **`+2.26pp`** (`+3.89, +2.79, +0.10pp`) | `[+0.89, +3.63]pp` (`p=0.0017`) ✓ | `sd=1.95pp`, **`[-2.58, +7.10]pp`** (s44 `+0.10pp, p=1.0`) ✗ | `training_seed` (`0.70 / 1.13pp`) → **TRƯỢT SEED GATE** |

- **Chi tiết đánh đổi `Scene@1`, `R@1`, `vs rand_other` & quỹ đạo trung gian (`init → ep1 → mid → best_dev`):**
  1. Trên `conesep`, `hard_samescene − hard_other` cải thiện ổn định `FWS_R@1` ở cả 3 seed (`+3.89pp p=0.0016`, `+4.79pp p=0.0001`, `+3.29pp p=0.0081`), tăng `R@1 = +2.92pp` (q-CI `[+1.29,+4.63]pp, p=0.0012`; nhưng seed `t_95% [-0.59,+6.44]pp`), và giảm `Scene@1 = -1.63pp` (q-CI `[-2.30,-1.00]pp, p=0.0001`, `3/3` seed âm `[-4.16,+0.90]pp`). So với `rand_other_25pct`, lợi ích `FWS` trên `conesep` là **`+8.04pp`** (q-CI `[+6.16,+9.94]pp`, seed `t_95% [+5.19,+10.89]pp`).
  2. Trên `sprc`, biến thiên giữa các seed huấn luyện rất lớn: ở `Scene@1`, seed 42 (`-7.08pp`) và seed 43 (`-9.37pp`) giảm mạnh, **nhưng seed 44 lại đảo chiều dương (`+7.88pp`)** làm `seed_sd = 9.37pp` (`seed t_95% [-26.13, +20.41]pp`), kéo theo `FWS Δ` tại seed 44 bằng `+0.10pp (p=1.000)`. Quỹ đạo trung gian của `sprc` (`ep1 = 46.5–47.2% FWS, 40.4–42.5% Scene@1`) → `mid` (`88.2–94.0% Scene@1`) → `best_dev` cho thấy mô hình dễ dao động chế độ hội tụ giữa các seed.
  3. Trên `clip4cir` (khởi tạo RN50x4 pretrain + Combiner ngẫu nhiên), 200 bước InfoNCE đẩy `Scene@1` từ `84.75% → ~97.0–97.5%` và kéo `FWS` xuống `18.71–19.97%` (`rand_other 19.44%`, `hard_other 18.71%`, `hard_samescene 19.97%`), cho thấy bài toán tối ưu InfoNCE chuẩn tự tạo khóa cảnh khi không có negative cùng cảnh. Tuy nhiên khi kiểm tra đầy đủ cả bất định theo truy vấn và theo seed, hiệu ứng can thiệp ở `clip4cir` không khác 0 (`q-CI [-0.10, +2.64]pp`).
  4. **Tổng hợp điều chỉnh phán quyết `F14` (`v4.0 → v4.1`):** Do cổng `F14` chặt mới (`_j12_passes_2pp`) yêu cầu tối thiểu `2/3` mô hình vượt CẢ `query_cluster CI > 0` (`>= +2pp`) LẪN `training_seed t_95% CI > 0`, hiện chỉ **`1/3` mô hình (`conesep`) đạt chuẩn** → **`F14` được hạ về `qualified` (`v4.0 @ 18735b7` trước đó chỉ kiểm mean >= +2pp nên ghi `confirmed_in_scope`)**.

### 8.2. `J13 (E16 — F18)` — 36 lượt chạy chuyển giao 2 miền trên PinPoint `109,598` (`Women's g=54` vs `Men's Fashion g=10`)

| Mô hình | Trạng thái `Init` (`A / B noref`) | `mixed − singleA` on A (`n=299, g=54`, q-CI / seed `t_95%`) | `mixed − singleB` on B (`n=52, g=10`, q-CI / seed `t_95%`) | `pcgrad − mixed` B (q-CI / seed `t_95%`) | `grad_cosine` (`mean ± std`, `%neg`) & Bất định trội |
|---|---|---|---|---|---|
| **`clip4cir`** | `0.0435 / 0.0355` | `+0.09pp` (`[-1.03,+1.19]` / `[-1.33,+1.50]`) | `+1.04pp` (`[-1.15,+3.04]` `p=.362` / `[-2.08,+4.15]`) | `-0.70pp` (`[-1.84,+0.05]` / `[-2.92,+1.52]`) | `-0.0054 ± 0.3403` (`50.8%` âm); B trội `query_sampling` |
| **`conesep`** | `0.0350 / 0.0768` | `+0.18pp` (`[-1.18,+1.33]` / `[-4.56,+4.91]`) | `+5.01pp` (`[-0.73,+11.63]` `p=.225` / `[+4.24,+5.79]`) | `+1.55pp` (`[-1.89,+6.19]` / `[+0.39,+2.71]`) | `+0.0040 ± 0.0262` (`43.2%` âm); A trội `seed`, B trội `query (g=10)` |
| **`sprc`** | `0.0146 / 0.0402` | `+0.16pp` (`[-1.23,+1.58]` / `[-4.11,+4.44]`) | `+9.21pp` (`[+0.38,+18.84]` `p=.151` / `[-0.12,+18.54]`) | `-0.46pp` (`[-4.26,+2.90]` / `[-13.03,+12.11]`) | `+0.0121 ± 0.0446` (`36.8%` âm); A trội `seed`, B trội `query (g=10)` |

- **Kết luận chính xác về phạm vi (`qualified_domain_pair_tested` — kèm cảnh báo cỡ cụm `g=10`):**
  1. Ở Domain A (`n=299, g=54` ref groups), cả 3 mô hình hoàn toàn trung tính (`+0.09pp` đến `+0.18pp`, mọi CI chứa 0), và ở `conesep`/`sprc` **bất định theo seed huấn luyện (`se_seed=1.10pp, 0.99pp`) lớn hơn bất định lấy mẫu truy vấn (`se_q=0.64pp, 0.71pp`)**.
  2. Ở Domain B ít dữ liệu (`n=52` truy vấn nhưng **chỉ có `g=10` cụm ảnh gốc `ref_id`** → cảnh báo `small_cluster_warning = True`), điểm trung bình tăng mạnh (`+1.04pp`, `+5.01pp`, `+9.21pp`) và **KHÔNG có negative transfer** (`strict_negative_transfer_gate = False`), nhưng độ bất định theo cụm rất lớn (`se_q = 3.18pp` ở ConeSep, `4.77pp` ở SPRC; permutation hai phía theo cụm cho `p = 0.3616, 0.2247, 0.1507` và `seed t_95%` của SPRC chạm 0 `[-0.12, +18.54]pp`). Vì vậy giữ nguyên phán quyết thận trọng **`F18: qualified_domain_pair_tested`**.

---

## Mục 9. Dữ liệu yếu & Mở rộng chi phí thấp (`J14`, `J15`)

### 9.1. `J14` — Mô tả ý định trên PinPoint (`j14_pinpoint_f13_descriptive.csv`) & Hạng mục khóa nhãn
Dưới đây là hiệu năng mô tả trên `5` danh mục ý định chính thức của PinPoint (`n = 1,337`: `Complement n=70`, `Context Fit n=508`, `Explore n=33`, `Negation n=53`, `Swap n=673`):

| Mô hình | `Swap` (`n=673` `R@1/R@10`) | `Context Fit` (`n=508` `R@1/R@10`) | `Complement` (`n=70` `R@1/R@10`) | `Explore` (`n=33` `R@1/R@10`) | `Negation` (`n=53` `R@1/R@10`) |
|---|---:|---:|---:|---:|---:|
| `clip4cir` | `0.1278 / 0.6152` | `0.0886 / 0.5000` | `0.0571 / 0.4000` | `0.0606 / 0.4242` | `0.0189 / 0.3962` |
| `encoder` | `0.1085 / 0.6746` | `0.1063 / 0.5472` | `0.0286 / 0.4286` | `0.1212 / 0.5758` | `0.0189 / 0.5094` |
| `tgcir` | `0.0981 / 0.6404` | `0.0866 / 0.5807` | `0.0286 / 0.3286` | `0.1515 / 0.5152` | `0.0000 / 0.3962` |
| `limn` | `0.1426 / 0.7355` | `0.0866 / 0.5945` | `0.0429 / 0.4571` | `0.1818 / 0.5455` | `0.0189 / 0.4528` |
| `clvcnet` | `0.0149 / 0.0996` | `0.0138 / 0.0945` | `0.0143 / 0.1143` | `0.0000 / 0.0606` | `0.0000 / 0.0377` |
| `dcnet` | `0.0253 / 0.1263` | `0.0079 / 0.1043` | `0.0000 / 0.0286` | `0.0000 / 0.0000` | `0.0000 / 0.0189` |
| `qure` | `0.1813 / 0.6790` | `0.1752 / 0.6457` | `0.1000 / 0.3571` | `0.0606 / 0.5152` | `0.0189 / 0.3208` |
| `sprc` | `0.2675 / 0.6657` | **`0.2795`** `/ 0.7028` | `0.1143 / 0.5429` | `0.1515 / 0.4848` | `0.1132 / 0.4717` |
| `mtst_ptha` | **`0.2823`** `/ 0.6850` | `0.2343 / 0.6791` | `0.0571 / 0.2714` | `0.0303 / 0.4545` | `0.0566 / 0.4340` |
| `csmcir` | `0.2392 / 0.7296` | `0.2500 / 0.6969` | `0.2286 / 0.5857` | **`0.2424`** `/ 0.5455` | `0.0000 / 0.6038` |
| `hint` | `0.2392 / 0.7162` | `0.2421 / 0.6181` | `0.1286 / 0.5000` | `0.1515 / 0.5758` | `0.0755 / 0.4340` |
| `habit` | `0.2259 / 0.6716` | `0.2323 / 0.6555` | **`0.2571 / 0.6429`** | `0.0606 / 0.6970` | `0.0000 / 0.3962` |
| `intent` | `0.2734 / 0.7504` | `0.2441 / 0.7264` | `0.2286 / 0.5000` | `0.1212 / 0.5758` | `0.0189 / 0.5094` |
| `conesep` | `0.2764 /` **`0.7563`** | `0.2697 /` **`0.7303`** | `0.1714 / 0.6286` | `0.2121 /` **`0.6970`** | `0.0377 / 0.4717` |
| `airknow` | **`0.2823`** `/ 0.7548` | `0.2441 / 0.7146` | `0.0714 / 0.5000` | `0.0606 / 0.6667` | `0.0189 / 0.4906` |
| `tme` | `0.2749 / 0.6939` | `0.2697 / 0.7165` | `0.1000 / 0.5571` | `0.0606 / 0.5152` | `0.0943 / 0.3962` |
| **`gme_2b`** | `0.2511 /` **`0.7563`** | `0.2736 / 0.6811` | `0.1286 / 0.4857` | `0.0909 / 0.6061` | **`0.1321 / 0.6038`** (`noref_map10=0.2080`) |

> Trên GME-2B, `noref_mAP@10` phân hóa rõ rệt giữa `Swap (0.2771)` & `Negation (0.2080)` so với các nhóm thực dụng phi đẳng cấu `Context Fit (0.1834)`, `Explore (0.1232)`, `Complement (0.0849)`. Tuy nhiên, theo [`j14_missing_direct_labels.csv`](evidence_export/j14_missing_direct_labels.csv), cả 5 phép thử nhân quả `F23 (n=5)`, `F09 (n=35/19)`, `F24 (loại 11/45 FP regex)`, `F21 (thiếu SKU FIQ)`, `F13 (thiếu prompt controls)` đều giữ **`blocked_labels` / `blocked_data`**.

### 9.2. `J15` — Mở rộng chi phí thấp: `E13` (17 mô hình), `F16` CSLS trên GME, `F17` Detector hiệu chỉnh
- **`E13` Tỷ lệ giữ dương & So sánh Oracle vs Random-Matched (`e13_retention_all17.csv`):**
  - Trên PinPoint, độ giữ dương của phân vùng oracle là **`68.29%` (`0.682872`)**. Ở mọi 17 mô hình (16 specialist + GME 109k), `oracle_metric` (`0.0827–0.5131`) đều **thấp hơn sâu sắc** so với `rand_matched_metric` (`0.2454–0.7831`), với mức chênh `oracle_minus_rand` từ **`-0.1626` (`dcnet`) đến `-0.3698` (`limn`)** (`conesep: 0.4617 vs 0.7831, -0.3214`; `gme_2b 109k: 0.5131 vs 0.7480, -0.2349`). Trên 14 specialist unified của FashionIQ, xu hướng tương tự lặp lại `14/14` lần (`oracle 0.2729–0.5490` vs `rand 0.4011–0.6695`, `diff = -0.0967` đến `-0.1353`). Điều này bác bỏ mọi giải thích cho rằng độ khó đến từ kích thước kho đơn thuần: các distractor trùng ngữ cảnh thực sự khó hơn áp đảo.
- **`F16` CSLS (`k=10`, phi-transductive) trên GME-2B (`f16_gme_csls.json`):**
  - **EDIR (`n=1,003`):** `R@1`: `34.40% → 33.50%` (`Δ = -0.90pp [-2.50, +0.70], p=0.3408`); `mAP@10`: `53.58% → 53.00%` (`-0.58pp, p=0.2609`).
  - **PinPoint Raw (`n=1,337`):** `R@1`: `24.46% → 22.81%` (`-1.65pp [-3.96, +0.60], p=0.1860`); `mAP@10`: `18.56% → 18.07%` (`-0.50pp, p=0.2081`).
  - **PinPoint NoRef (`n=1,337`):** `R@1`: `36.87% → 35.90%` (`-0.97pp [-3.35, +1.36], p=0.4652`); `mAP@10`: `22.49% → 21.79%` (`-0.70pp, p=0.1336`).
  - → Hậu xử lý CSLS phi-transductive **không cải thiện** (hơi giảm nhẹ không đáng kể) hubness ở GME-2B.
- **`F17` Bộ phát hiện bất định hiệu chỉnh trên Dev (`f17_dev_calibrated_detector.json`):**
  - **GME EDIR (`n_dev=497, n_test=1,003, hit_rate=34.40%`):** `logreg AUROC = 0.6944`, `AUPRC = 0.5924`, `AURC = 0.4854`, `FAR@TPR80 = 61.85%` (nhẹ hơn `margin_only AUROC = 0.6886, FAR = 65.50%`).
  - **GME PinPoint 109k Raw (`n_dev=679, n_test=1,337, hit_rate=24.46%`):** `logreg AUROC = 0.6598`, `AUPRC = 0.3363`, `FAR@TPR80 = 58.91%`, vượt rất xa **`margin_only AUROC = 0.3820`** (bởi margin raw bị ảnh hưởng nặng từ hiện tượng reference-copy điểm cao sai).
  - **GME PinPoint 109k NoRef (`hit_rate=36.87%`):** `logreg AUROC = 0.6367`, `AUPRC = 0.4559`, `FAR@TPR80 = 62.09%` vs `margin_only AUROC = 0.5556, FAR = 72.75%`.
  - **16 Specialists Part A (`correctness prediction`):** Trên EDIR, `auroc_margin` cao nhất ở `sprc (0.6995)`, `mtst_ptha (0.6995)`, `tme (0.6482)`, `ECE` tốt nhất `conesep (0.0029)` nhưng `tgcir (0.1765)`, `dcnet (0.1725)`, `limn (0.2303)` hiệu chỉnh rất kém. Trên PinPoint `auroc_top1` tối đa `0.6560 (tme) / 0.6547 (sprc)`. Trên FashionIQ tối đa `0.6983 (tme)`. Toàn bộ chứng minh khả năng tự biết khi nào mình sai còn rất hạn chế (`FAR@TPR80 ~59–62%`).

---

## Mục 10. Hạng mục bị chặn bởi nhãn con người (`J09`, `J10`, `J11`) & Phụ lục cách ly VLM-Proxy

### 10.1. Trạng thái sẵn sàng `J09`, `J10`, `J11`
- **`j09_banks_audit`:** Đã xác minh toàn bộ **51 candidate banks** (`49` bank v3 + `2` bank GME v4 mới cho EDIR 214 & FIQ 88) cùng **6 pool hữu hạn E15** (`edir_dev=250×6`, `edir_test=400×6`, `pp_dev=250×16`, `pp_test=400×16`, `fiq_dev=150×12`, `fiq_test=240×12`). Đối chiếu qua khóa `private_unblind_keys_v3/unblind_key_v3.json` xác nhận đủ 5 suite trong `822` item mù (`E08_V04`: 248 items / 1,309 slots; `E09_F26`: 88 / 352; `E15`: 120 / 1,320; `E18_V08`: 181 / 1,087; `V05`: 200 / 680 — tổng **`4,688` slots** chưa có nhãn người).
- **`j10_label_import` & `j11_v05_train`:** Bị khóa sạch sẽ tại nguồn (`validated_labels_v3.json absent on disk`). Feature bank `V05` (`clip4cir` + `conesep`, `3,685` ảnh, `4,656` cặp) đã đóng dấu SHA-256 ở `J11_feature_banks`.

### 10.2. Phụ lục cô lập VLM-Proxy (`proxy_diagnostic_annex.json`)

> [!CAUTION]
> **VLM-JUDGE PROXY DIAGNOSTIC — KHÔNG PHẢI HUMAN GROUND TRUTH (`label_source: proxy_vlm_judge_tiered`).**
> Toàn bộ con số dưới đây chỉ là tín hiệu chẩn đoán tự động dùng để ước lượng rủi ro dữ liệu và hướng dẫn ưu tiên kiểm định con người, **tuyệt đối bị cấm** dùng để nâng cấp verdict `F04, F17, F19, F26` hay huấn luyện `V05`.

- Độ phủ proxy hiện tại: `822` items, `4,688` slots đã giải quyết, `12` slots `unknown_joint`.
- **Suite `E18 / V08` (Độ nhiễu GT & False Negatives ẩn):**
  - Toàn bộ 181 item (không trọng số): `n_gt_slots = 274` → tỷ lệ GT bị đánh dấu nhiễu/sai lên tới **`70.80%`** (`EDIR 37/51`, `FIQ 52/80`, `PinPoint 105/143`); trên `813` slot ngoài GT có **`10.21%` hidden false negatives** (`17.13%` item có ít nhất 1 FN ẩn).
  - Mẫu xác suất có trọng số (`n=130`): `gt_noise_invalid_rate = 68.47%`, `hidden_fn_slot_rate = 10.20%`, **`item_any_hidden_fn_rate = 27.36%`** (PinPoint chiếm `68/448` slot ngoài GT hợp lệ).
- **Suite `V05` (`n=200`):** Tỷ lệ đáp án GT thỏa mãn đồng thời cả 2 điều kiện theo proxy cực thấp **`2.00%`** (`4/200`), `neg_fn = 0.42%` (`2/480`), `neg_all_clauses_satisfied = 37` (chủ yếu ở cặp `black+long_sleeve`, `white+sleeveless`...), cảnh báo mạnh rằng việc huấn luyện `V05` nhất thiết cần kiểm định viên người xác nhận từng trục thuộc tính (`8,415` dòng) trước khi huấn luyện chính thức.
- **Suite `E15` (`n=120`, `1,080` absent slots):** Tỷ lệ FN trong tập absent toàn phần chỉ **`2.22%`** unweighted / **`2.93%`** weighted (RIÊNG `FIQ` cực sạch `0.28% = 2/720`, `EDIR 6.11% = 22/360`), `109/120` episode sạch toàn bộ tập absent, trong khi `pos_gt_noise_invalid_rate = 66.67%`.

---

## Mục 11. Kiểm toán kỹ thuật, khắc phục sự cố & Hồ sơ hiệu năng vận hành

### 11.1. Nhật ký 7 nhóm lỗi đã phát hiện & vá triệt để trong chiến dịch v4
1. **Lỗi Linux `E2BIG` (`Errno 7`) khi truyền payload lớn qua `sys.argv`:** Chuyển toàn bộ payload subprocess trong [`j01_parity.py`](../../../probes_v4/j01_parity.py), [`j08_composition_controls.py`](../../../probes_v4/j08_composition_controls.py), và [`j11_v05_train.py`](../../../probes_v4/j11_v05_train.py) sang giao tiếp `stdin`.
2. **Audit sâu 15 tệp trước chạy thật (`T1–T7`):** Sửa vòng lặp chết `heartbeat_stall` và thêm `PYTHONPATH` động theo model trong [`supervisor.py`](../../../probes_v4/supervisor.py); khóa toàn bộ `.npy` check finiteness; sửa tie-aware Spearman & AUROC; loại bỏ tầng 11 no-op của ConeSep khỏi họ BH-FDR; sửa cấu trúc `ModelHandle` đơn danh mục tránh tràn `3×` VRAM ở `J08 SPRC`; dọn `vit_cache.close()` + `shutil.rmtree` thay `.cleanup()` không tồn tại ở `J12/J13`.
3. **Bùng nổ RAM 18.1 GiB trên `j03_gme_behavior` (máy 31 GiB + `systemd-oomd`):** Chuyển `j03_j04_gme.py` sang cơ chế mở ảnh PIL theo từng batch kết hợp `ThreadPoolExecutor(4)` prefetch và `.close()` ngay sau khi dựng batch, cùng `batch_size=64` cho `j03` → RAM giảm **gần 3.5× còn `5.0–5.5 GiB`**, tốc độ nhanh ~2×.
4. **Lỗi khóa ánh xạ mù ở `j09_banks_audit`:** Đọc `suite_tags` và `slot_to_candidate_id` từ `private_unblind_keys_v3/unblind_key_v3.json` thay vì `items_blind.jsonl` không rò rỉ nhãn.
5. **Tràn VRAM CUDA (`CLIP4Cir` 15.24/15.44 GiB) & Swap-thrashing (`ConeSep` 21.7 GiB RAM + 7.9 GiB swap) ở `J12`:** Đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, bật `torch.amp.autocast("cuda", dtype=torch.bfloat16)` cho forward `clip4cir` (giữ nguyên `micro_bs=16`), chuyển danh sách đánh giá checkpoint từ RAM CPU sang đường dẫn đĩa và tự xóa checkpoint trung gian sau khi đánh giá xong (mà không chạm `shared_code` nên 19 job trước đó giữ nguyên `reused_verified`).
6. **Làm mượt tải GPU & an toàn heartbeat ở `J13` (PinPoint 109k eval):** Thêm chunked heartbeat mỗi 20k ảnh (tránh timeout 420s), giải mã JPEG đa luồng (`6 threads`) + `pin_memory` khi huấn luyện, và `bs=256 / num_workers=6 / prefetch_factor=2` khi đánh giá BLIP-2 trên 109k ảnh.
7. **Lỗi bộ giải Newton không hãm trong `J07` (`j07_probes.py`) & chuỗi khắc phục 7 điểm phản biện `18735b7` (`v4.1`):** Thay Newton bằng SciPy `L-BFGS-B` (`T8`), sau đó trong đợt hậu kiểm toán `18735b7` đã: (a) thêm suy luận native upstream độc lập trong `j01_parity.py` (chạy lại GPU 3m25s); (b) bổ sung cluster-bootstrap CI theo stem, permutation cân bằng chuẩn (`B=20`), BH-FDR thật và bỏ quy kết nhân quả `LayerNorm` ở `J07` (CPU 2m48s); (c) sửa `_state_hash` băm toàn bộ tensor (`shape`/`dtype`/`bfloat16`-safe, test `T9`) và tính lại 2 chiều `query × seed` trên CPU cho `J12`/`J13`, hạ `F14` về `qualified`; (d) nối đủ đường nhập nhãn người `--direct-labels-path` trong `J14` (`T10`) và LOO + resume thật trong `J11 --mode train_official` (`T11`); (e) tạo trình tái tính độc lập [`verify_v4.py`](../../../probes_v4/verify_v4.py) (`T13`), đạt `13/13 passed` trong `test_v4.py`.
8. **Hậu kiểm bổ sung trên commit `b7e8c4a` (`0 GPU` bị ảnh hưởng):** Xác minh và vá dứt điểm 3 lỗi còn sót: (a) [`_hash_tensor_dict`](../../../probes_v4/j12_v06_train.py) xử lý tensor `0-D` scalar qua `.reshape(-1).view(torch.uint8)` giữ nguyên `shape`/`dtype` gốc (`T9`); (b) [`run_train_official`](../../../probes_v4/j11_v05_train.py) tách riêng `fold_seen` (theo `exposed_train_combos` thực của fold) khỏi `fold_other_unseen` và thực thi `disjointness_audit` ảnh/nhóm (`T11`); (c) [`ingest_direct_human_labels`](../../../probes_v4/j14_weak_data_probes.py) kiểm định schema, ID duy nhất, `group_id` bắt buộc, miền nhị phân `{0,1}` hữu hạn, cặp `control_hits` theo probe và ngưỡng `>=20` mẫu / `>=2` nhóm theo từng model sau lọc (`T10b`). Chạy lại `J14` (giữ `blocked_labels`) và `J16` trên CPU.

### 11.2. Hồ sơ tài nguyên & giải thích dao động GPU
- **Nguyên nhân dao động GPU % quan sát được trong lúc chạy:**
  1. Ở các job PinPoint `109,598` và EDIR `28,645` không cache ViT gallery (`J12`/`J13`), mỗi bước train & eval phải đọc + giải mã hàng trăm ngàn ảnh JPEG từ đĩa bằng CPU trước khi đẩy batch lên GPU (I/O & JPEG decode bottleneck tạm thời giữa các đợt tensor).
  2. Chuyển giao pha liên tục trong `run_cir_confirm_v4.py`: nạp checkpoint backbone ViT-g (~4–5 GB), giải phóng mô hình để dọn VRAM giữa các seed/arm, và chạy các pha hợp nhất JSONL/bootstrap trên CPU giữa các GPU job.
- **Thời gian chạy thực tế theo từng pha lớn (trích `job_status.jsonl`):** `J03` (`28.7 phút`), `J04` (`85.3 phút`), `J06` (`~29.8 phút`), `J07` (`3.5 phút` GPU capture + `53.8s` L-BFGS-B), `J12` (`~322.2 phút` / 27 run), `J13` (`~237.2 phút` / 36 run), `J15` (`2.3 phút`), `J00+J01+J02+J05+J08+J09+J11_banks` (`~7.7 phút`).
- **Tình trạng lưu trữ cuối cùng:** Đã dọn dẹp an toàn các thư mục cache/checkpoint tạm (`j12_v06/checkpoints`, `j13_e16/checkpoints`, `gme_cache/*/chunks`, `/tmp/pytest-of-heheboiz`); toàn bộ `20261206_confirm_v4` chiếm **`~374 MiB`**, ổ gốc `/` còn trống **`~110 GiB`**, bộ kiểm định `14/14` unit tests (`test_v4.py`), `verify_v4.py` (`TOTAL ERRORS=0` cả `full` & `--export-only`), và `verify_v3.py` (`0` errors) đều xanh tuyệt đối.

---

## Mục 12. Hàm ý thiết kế kiến trúc CIR thế hệ mới & Lộ trình hành động

### 12.1. Điều kiện mở khóa 3 tác vụ còn chờ nhãn người (`0 GPU` cho `J10`/`J14` khi nhập nhãn)
Ngay khi có **`validated_labels_v3.json`** (`4,688` đánh giá mù từ ≥2 người + trọng tài cho `822` item thuộc 5 suite) và/hoặc bộ nhãn trực tiếp **`direct_weak_data_labels_v4.json`** (cho `F23/F09/F24/F21/F13`), chạy lại đúng một lệnh tái tiếp nối (đường thực thi `J14 --direct-labels-path` và `J11 --mode train_official` LOO+resume đã hoàn thiện và kiểm thử `T10–T11`):
```bash
workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_confirm_v4.py --resume \
  --human-labels-path workbench/artifacts/probe_runs/20261201_repair_v3/labels/validated_labels_v3.json \
  --direct-labels-path workbench/artifacts/probe_runs/20261201_repair_v3/labels/direct_weak_data_labels_v4.json
```
`CacheValidator` sẽ giữ `reused_verified` cho 28 tác vụ đã hoàn tất và chạy `j10_label_import` (CPU thuần `0 GPU` trên 51 bank khóa sẵn), `j11_v05_train` (LOO + resume tự động trên feature banks khóa sẵn), và `j14_weak_data_probes`.

### 12.2. Năm khuyến nghị kiến trúc CIR rút trực tiếp từ bằng chứng v4
1. **Bảo toàn độ phân giải cao cho bộ mã hóa gallery (`J04`):** Mở rộng token budget gallery (`64 → 256` giữ tỷ lệ khung hình gốc) tạo cú nhảy `+7.58pp R@1` và `+7.58pp FWS` (`p=0.0001`), đóng góp `~90%` lợi ích của toàn bộ thiết lập `High_High`. Kiến trúc CIR không nên hy sinh biểu diễn ứng viên cho hiệu năng nhanh nếu muốn xử lý thuộc tính mịn (`F10`), hình học (`F08`), hay số lượng (`F09`).
2. **Kết hợp huấn luyện `Hard Same-Scene Negatives` để phá vỡ Same-Scene Lock (`J12`, `J06`):** Dùng InfoNCE truyền thống dễ đẩy mô hình khóa cảnh (`Scene@1 > 97%`), còn pha trộn negative cùng cảnh (`hard_samescene_matched`) chứng minh hiệu quả nhất quán qua cả 2 cổng query+seed trên `conesep` (`+3.99pp FWS`, đánh đổi `-1.63pp Scene@1`) và cần nghiên cứu ổn định seed trên các kiến trúc 2 lượt (`sprc`). Đồng thời luôn giữ neo cân bằng đa phương thức (`vis_zero` & `score_add_dev`).
3. **Bảo toàn thông tin chỉnh sửa qua các tầng Q-Former (`J06`, `J07`, `J05`):** Phép dò tuyến tính trong nội bộ Q-Former với cùng phép gộp cho thấy độ tách danh mục chỉnh sửa giảm có ý nghĩa `BH-FDR` (`10/12`) từ `L5 → L11` trên `conesep`/`sprc` (dù cơ chế nguyên nhân chưa chứng minh được là do `LayerNorm` hay do phép chiếu hướng ảnh đích, và tầng cuối `post_fusion_out` còn khác kiểu gộp `[CLS]` + chiều `256-d`). Về mặt thiết kế thực nghiệm, kết nối tắt từ tầng giữa (`L5`) hoặc giữ đa vector (`late-interaction`) vẫn là hướng kiến trúc đáng kiểm nghiệm trực tiếp bằng can thiệp.
4. **Cơ chế ràng buộc thực thể–thuộc tính rõ ràng chống `F05` & kiểm soát Reference-Copy (`J08`, `J05`):** Cả specialist lẫn MLLM 2B đều sụp giảm xuống `34.4%–56.3%` (`gme_2b 50%`) khi tráo đổi hai thuộc tính giữa hai thực thể (`dual_swap`). Cần tách riêng các khe (slots) ràng buộc theo đối tượng trước khi tổng hợp tương đồng.
5. **Tích hợp bộ phát hiện bất định/abstention nhận thức cả `margin` lẫn đặc trưng nội tại (`J15 F17`):** Dựa thuần túy vào `score_margin` thất bại hoàn toàn trên kho lớn 109k (`AUROC = 0.3820`) do nhiễu `RefCopy`. Bộ hiệu chỉnh đa đặc trưng (`AUROC = 0.6598`) kết hợp `NoRef` là điểm khởi đầu cần thiết, nhưng vẫn cần các đầu hiệu chỉnh độ tin cậy chuyên biệt để kéo `FAR@TPR80` xuống dưới mức `~60%` hiện nay.

---

## Phụ lục chỉ mục tệp bằng chứng đi kèm
- Trạng thái hàng đợi: [`FINAL_STATUS.json`](FINAL_STATUS.json) | Báo cáo rút gọn tự động: [`FINAL_REPORT_V4.md`](FINAL_REPORT_V4.md)
- Bảng tổng hợp 29 lỗi v4: [`failure_status_F01_F29_v4.md`](failure_status_F01_F29_v4.md) | [`failure_status_F01_F29_v4.csv`](failure_status_F01_F29_v4.csv) | [`failure_status_F01_F29_v4.json`](failure_status_F01_F29_v4.json)
- Danh sách hạng mục khóa: [`blocked_items.md`](blocked_items.md) | Bản kê kiểm chứng digest: [`artifact_manifest.json`](artifact_manifest.json)
- Thư mục số liệu trích xuất gọn & dữ liệu per-query nén cho người phản biện (`45` tệp, `2.47 MiB` gồm `j12`/`j13` `.jsonl.gz`): [`evidence_export/`](evidence_export/evidence_index.json) | Trình tái tính độc lập: [`verify_v4.py`](../../../probes_v4/verify_v4.py) ([`verify_v4_report.json`](verify_v4_report.json))
- Ảnh chụp đối chiếu bản gốc `18735b7` (`v4.0`) & báo cáo khắc phục 7 điểm phản biện: [`baseline_18735b7/`](baseline_18735b7/) | [`REVIEW_18735B7_REMEDIATION_REPORT.vi.md`](REVIEW_18735B7_REMEDIATION_REPORT.vi.md)
