# Hướng Dẫn Bàn Giao Chấm Nhãn Mù & Tái Tính Không GPU (`BLIND_LABELING_HANDOFF_V3`)

> Tài liệu hướng dẫn quy trình chấm nhãn người thật (2 rater độc lập + 1 trọng tài) trên gói chấm mù thống nhất v3, chạy lệnh `import-labels -> validate -> aggregate` & `recompute_only` với **`0` lượt gọi GPU**, và tra cứu toàn bộ embeddings/candidate banks/JSONLs đã lưu trữ trên đĩa. Liên kết liên quan: [run_cir_repair_v3.py](../../../scripts/run_cir_repair_v3.py), [semantic_labels_v3.py](../../../probes_v3/semantic_labels_v3.py), [CIR_FAILURE_VALIDATION_V3_REPORT.md](CIR_FAILURE_VALIDATION_V3_REPORT.md).

## 1. Tóm Tắt Gói Chấm Mù Thống Nhất (`blind_labeling_pack_v3`)

| Thông số gói | Giá trị thực đo (`manifest_blind.json` + audit) | Ghi chú bảo mật zero-leak |
|---|---|---|
| **Thư mục phát hành cho người chấm** | `` `workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/` `` | Chỉ chứa `REF` + `CAND_A..CAND_K` (đã xáo thứ tự ngẫu nhiên), text prompt/clauses và templates |
| **Khóa giải mã (GIỮ KÍN, tách rời)** | `` `workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json` `` | Tuyệt đối không gửi file này hay `verify` nội bộ cho người chấm |
| **Tổng số item độc lập / slots ứng viên** | **`822` items / `4688` slots** | `15` item trùng nhau giữa `E08_V04` và `E18_V08` được khử trùng lặp thành 1 item duy nhất |
| **Ảnh JPEGs (`jpeg_256px_exif_stripped`)** | **`5,510` JPEGs (`37,887,062` bytes = `36.13 MiB`)** | Đã xóa EXIF/metadata; kiểm toán zero-leak quét 100% file: **`0` leaks** |
| **File chấm cho người dùng** | `rater1_template.csv`, `rater2_template.csv`, `adjudication_template.csv`, `items_blind.jsonl`, `RUBRIC_V3.md` | Mỗi CSV ứng từng cặp `(item_id, candidate_slot)` |

### Độ Phủ Theo Từng Suite (`822` Items Sau Khử Trùng Lặp)

| Suite Tag | Số items trong gói | Tập gốc / Mục đích mở khóa | Trạng thái hiện tại |
|---|---:|---|---|
| `E08_V04` | **248** | EDIR `75 dev + 139 test` + FIQ `88` stratified subset *(phủ các episode đa ràng buộc)* | `proxy_awaiting_human` |
| `V05` | **200** | Các cặp ảnh FashionIQ thuộc tập kiểm định/train tổ hợp mới (`v05_repaired_v3.py`) | `awaiting_human` |
| `E18_V08` | **181** | 130 mẫu xác suất Horvitz-Thompson + 51 case studies *(gồm cross-format & tail noise)* | `awaiting_human` |
| `E15` | **120** | Các pool hữu hạn EDIR (`pool=6`) & FashionIQ (`pool=12`) phục vụ `absent-target` `Part B` | `proxy_awaiting_human` |
| `E09_F26` | **88** | Toàn bộ `88` episodes `e09_f26_v2` (phân tách `Context Fit -> Home Decor` & `preservation`) | `proxy_awaiting_human` |
| *Phân bổ hợp nhất không trùng (`suite_tags`)* | **822** | `E08_V04`: 233, `E08_V04+E18_V08`: 15, `E09_F26`: 88, `E15`: 120, `E18_V08`: 166, `V05`: 200 | Zero leaks |

## 2. Tóm Tắt Rubric Bắt Buộc (`RUBRIC_V3.md`)

1. **Bốn trạng thái điều kiện chuẩn:** `satisfied` | `violated` | `unknown` | `not_applicable` *(không ép đoán bừa thành `violated` khi ảnh mờ/bị che hoặc câu lệnh mơ hồ — chọn **`unknown`**)*.
2. **Tách `preservation_status` vs `category_field`:** Đánh giá giữ nguyên thuộc tính nền vào `preservation_status_json`, ghi thông tin danh mục (`requested_category_change`, `candidate_category`) vào `category_field`. Nếu câu lệnh **yêu cầu rõ ràng đổi danh mục** (ví dụ sang đồ trang trí nhà cửa), đáp án thuộc danh mục mới **KHÔNG** bị phạt trong `preservation_status` (`T12`).
3. **Gắn kết thực thể (`entity_binding_status`):** Đánh dấu `violated` nếu thuộc tính bị tráo sang nhầm vật thể/bộ phận (ví dụ: chữ màu đen trên nền trắng thành áo đen chữ trắng).
4. **Quy tắc kiểm định chất lượng nhãn trong `semantic_labels_v3.py` (`T18`):** Cấm tính inter-rater agreement nếu chỉ có 1 rater; bất đồng giữa `R1` và `R2` giữ trạng thái `unresolved` cho đến khi có `adjudication_file` (không tự chọn dòng đầu/cuối CSV); **từ chối tuyệt đối** `label_source = synthetic_test_only` ở chế độ production (`--allow-fixture` bị tắt mặc định).

## 3. Lệnh Nhập Nhãn, Tái Tính Báo Cáo & Kiểm Chứng (`0` GPU Calls)

Đã xác minh thực tế qua selftest (`import_recompute_selftest_v3.json`): **`passed = True`**, **`prod_rejected_synthetic = True`**, fixture `cohens_kappa = 0.8182`, chạy trên lát dữ liệu thật `5` items / `34` slots với `5` bank khóa thật cho **`agg_gpu_calls = 0`**.

```bash
# Bước 1 (tùy chọn): Kiểm tra gói chấm mù vẫn sạch 0 leaks trước khi phát / sau khi nhận CSV
workbench/envs/ctl312h/bin/python -m workbench.probes_v3.semantic_labels_v3 audit \
  --pack-dir workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3 \
  --key-path workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json

# Bước 2: Nhập nhãn thật (2 rater CSV + file trọng tài adjudication CSV) -> tự validate & khóa validated_labels_v3.json
workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py \
  --stage import_labels \
  --rater-files /path/to/rater1_filled.csv /path/to/rater2_filled.csv \
  --adjudication-file /path/to/adjudication_filled.csv

# Bước 3: Tái tính toàn bộ điểm E05 & aggregate E08/V04/F26/E18 trên 49 candidate banks đã khóa (0 GPU calls!)
workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py \
  --stage recompute_only

# Bước 4: Sinh lại trọn bộ báo cáo v3 & chạy verifier độc lập (22/22 live tests + link/semantic gates, idempotent)
workbench/envs/ctl312h/bin/python -m workbench.probes_v3.report_v3
# (hoặc qua orchestrator: workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage build_report)
workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage verify
```

## 4. Chỉ Mục Truy Xuất Embeddings, Candidate Banks & JSONLs Đã Lưu (Không Cần Chạy Lại GPU)

| Thành phần lưu trữ | Đường dẫn trên đĩa (`workbench/artifacts/probe_runs/20261201_repair_v3/`) | Quy mô / Nội dung | Dùng cho tác vụ nào? |
|---|---|---|---|
| **GME PP 109k Gallery Embeddings** | `` `v07_gme_pinpoint_full/gallery_embs_fp16.npy` `` (+ `chunks/`, `query_*_fp16.npy`) | `[109598, 1536]` (`float16`), `11` chunks, `336,685,184` bytes | Tái đánh giá GME-2B trên PinPoint `109,598` không chạy forward VLM (~7,188s đã tiết kiệm) |
| **Locked Candidate Score Banks (`49` pairs)** | `` `locked_candidate_banks/` `` & `` `locked_banks/{edir,fashioniq,pinpoint}/` `` | 16 models x 3 tập (`E08 EDIR 75+139`, `E08 FIQ 88`, `E09/F26 PP 88`) + `pinpoint__v07_gme_2b__e09_f26_scores.jsonl` | Tái tính `top1 in A_ij`, `V04 raw/z`, `F26 4-state` với `0` GPU ngay khi có `validated_labels_v3.json` |
| **E08 FIQ Stratified Split Manifest** | `` `locked_banks/e08_fiq_4state_stratified_split.json` `` | Split phân tầng 88 episodes FIQ | Giữ dev/heldout ổn định không phụ thuộc lát cắt `[:44]` cũ |
| **V03 Per-Query JSONLs (`6` files)** | `` `v03_mechanism/v03_{clip4cir,conesep,sprc}_{test_v03,edir_v03_holdout}_per_query.jsonl` `` | Từng query x can thiệp (`baseline`, `hook_noop`, `top4`, `sham4`, `tok5`, `roi`, `vis_zero`) | Tính thêm mọi contrast / CI phụ không cần GPU (~816s đã tiết kiệm) |
| **V03 Disjoint Holdout Manifest** | `` `v03_mechanism/edir_v03_holdout_manifest.json` `` | 120 scenes / 120 queries khóa sẵn (`seed=20261201`) | Đảm bảo tái lập holdout V03 độc lập |
| **E05 Shortlist `K=50` JSONLs (`3+1` files)** | `` `e05_shortlist_k50/e05_shortlist_k50_{clip4cir,conesep,sprc}_edir_per_query.jsonl` `` & `` `v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl` `` | Từng query top-50 candidate hits & direct rerank ranks | Tính lại bất kỳ cắt K hoặc subgroup shortlist nào không GPU |
| **Recompute Core & E04 `212+60` JSONs** | `` `recompute/*.json` `` & `` `e04_fdr/e04_fdr_v3.json` `` | Toàn bộ tái tính CPU v3 (dựa trên 156 `.npz` & 48 JSONLs v2) | Tái kiểm định bất kỳ thống kê nhánh nào |

*(Lưu ý checkpoint: đối với các model nền ban đầu `58/58` checkpoint gốc trên đĩa xem bảng digest đầy đủ tại `artifact_inventory_v3.json`; V05 `v05_repaired_v3.py` đã sẵn sàng lưu `state_dict` + `init_hash` + `per_episode` nhưng chủ động KHÔNG train trước khi có nhãn người.)*