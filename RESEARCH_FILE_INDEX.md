# Mục lục toàn bộ file Research trong repo CIR

> **Nhánh:** `research/cir-failure-workbench` | **Mốc kiểm kê:** commit `874cf55` (15/12/2026, trước khi thêm file mục lục này)
>
> File này tổng hợp **đầy đủ 100%** các tài liệu, báo cáo, bảng số liệu, biểu đồ, dashboard, dữ liệu chạy thô và mã nguồn phục vụ nghiên cứu Composed Image Retrieval (CIR) trong toàn bộ repo `/home/heheboiz/data/cir` (gồm cả file git-tracked lẫn file local/untracked).

## Điểm vào nhanh (nên mở trước)

1. **Báo cáo tổng hợp đầy đủ 29 failure (mới nhất, đã qua Dense AI + Audit R1–R6 + Overlap):** [workbench/docs/reviews/20261209-failure-impact-ranking/REPORT_FULL29.vi.md](workbench/docs/reviews/20261209-failure-impact-ranking/REPORT_FULL29.vi.md)
2. **Dashboard tương tác Full-29 (mở bằng trình duyệt):** [workbench/docs/reviews/20261209-failure-impact-ranking/index.html](workbench/docs/reviews/20261209-failure-impact-ranking/index.html)
3. **Bảng xếp hạng & phân tích overlap chính:** [workbench/docs/reviews/20261209-failure-impact-ranking/failure_impact_ranking.csv](workbench/docs/reviews/20261209-failure-impact-ranking/failure_impact_ranking.csv), [workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_model_failures.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_model_failures.csv), [workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_overlap_analysis.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_overlap_analysis.csv)
4. **29 Evidence Cards riêng cho từng failure:** `workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F01.md` … `F29.md`
5. **Báo cáo xác nhận v4 / v4.1 (J00–J16):** [workbench/docs/reviews/20261206-cir-failure-confirmation-v4/CIR_FAILURE_CONFIRMATION_V4_COMPREHENSIVE_REPORT.vi.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/CIR_FAILURE_CONFIRMATION_V4_COMPREHENSIVE_REPORT.vi.md)
6. **Báo cáo kiểm định v3 & trạng thái F01–F29 v3:** [workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md) & [workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md)
7. **Tổng hợp khảo sát failure ban đầu & bảng benchmark EDIR/PinPoint:** [workbench/docs/reviews/20261125-cir-failure-research/CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md) & [workbench/docs/reviews/20261123-edir-pinpoint-splits/MASTER_BENCHMARK_SUMMARY.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/MASTER_BENCHMARK_SUMMARY.md)

---

## Tổng quan số lượng file dành cho Research

### A. Chương trình nghiên cứu CIR Failure (Giai đoạn 1 → 7, từ 22/11/2026 đến 15/12/2026)

| Nhóm file | Phạm vi | Tổng số file | Phân rã chi tiết |
|---|---|---:|---|
| **1. Deliverables chính thức (Giai đoạn 1 → 7)** | `workbench/docs/reviews/20261122..20261209` (8 thư mục) | **182** | **72 `.md`** (`43` báo cáo/phụ lục + `29` evidence cards `F01–F29`), **1 `.html`** dashboard, **30 `.csv`**, **62 `.json`**, **4 `.svg`**, **7 `.txt`** split IDs, **6 `.jsonl.gz`** |
| **2. Tài liệu/HTML độc lập trong `probe_runs/`** | `workbench/artifacts/probe_runs/` (không đếm trùng snapshot/mirror) | **9** | **6** file ở `vlm_proxy_judge/` (`1 .md` + `5 .html`) + **3** file rubric chấm nhãn `.md` (v1, v2, v3) |
| **→ Tổng tài liệu đọc trực tiếp (`.md` + `.html`, mục 1 + 2)** | Giai đoạn 1 → 7 | **82** | **76 `.md`** (`47` báo cáo/rubric + `29` evidence cards) + **6 `.html`** *(cộng thêm [README.md](workbench/failure_impact_ranking/README.md) của module ranking là **83**)* |
| **3. Dữ liệu chạy thô & Artifacts thí nghiệm** | `workbench/artifacts/{probe_runs,benchmark_runs,transfer_evals}` | **10,282** | `probe_runs/`: **9,963** (`2,607` file dữ liệu/log/snapshot + `7,356` ảnh `.jpg` blind audit/escalation); `benchmark_runs/`: **194**; `transfer_evals/`: **125** |
| **4. Mã nguồn thí nghiệm nghiên cứu** | 6 package trong `workbench/` + 6 runner trong `workbench/scripts/` | **105** | `benchmarks` (23), `probes` (12), `probes_v2` (16), `probes_v3` (10), `probes_v4` (24), `failure_impact_ranking` (14: `13 .py` + `1 .md`), `scripts` chạy thí nghiệm (6) |

### B. Tóm tắt theo từng giai đoạn trong `workbench/docs/reviews/`

| Giai đoạn | Thư mục | Tổng | `.md` | `.html` | `.csv` | `.json` | `.svg` | `.txt` | `.jsonl.gz` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1a.** Kiểm định Parity G1/G2 (22/11/2026) | `workbench/docs/reviews/20261122-g1-g2-parity-verification/` | **4** | 3 | 0 | 0 | 1 | 0 | 0 | 0 |
| **1b.** Splits, Leaderboard & Transfer/In-Domain EDIR & PinPoint (23–25/11/2026) | `workbench/docs/reviews/20261123-edir-pinpoint-splits/` | **16** | 7 | 0 | 0 | 2 | 0 | 7 | 0 |
| **2.** Khảo sát sâu CIR Failure & Taxonomy (25/11/2026) | `workbench/docs/reviews/20261125-cir-failure-research/` | **7** | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| **3.** Thí nghiệm Probe v1 (28/11/2026) | `workbench/docs/reviews/20261128-cir-one-run-probes/` | **4** | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| **4.** Thí nghiệm Rerun v2 & Tổng hợp Roadmap (29/11–01/12/2026) | `workbench/docs/reviews/20261129-cir-rerun-v2/` | **8** | 3 | 0 | 0 | 5 | 0 | 0 | 0 |
| **5.** Kiểm định & Sửa lỗi v3 + Chẩn đoán VLM-Proxy 4 tầng (01–04/12/2026) | `workbench/docs/reviews/20261201-cir-failure-validation-v3/` | **19** | 12 | 0 | 1 | 6 | 0 | 0 | 0 |
| **6.** Xác nhận One-Run Verification v4 & Khắc phục v4.1 (06–09/12/2026) | `workbench/docs/reviews/20261206-cir-failure-confirmation-v4/` | **64** | 6 | 0 | 13 | 39 | 0 | 0 | 6 |
| **7.** Full-29 Failure Impact Ranking + Dense AI Annotation + Independent Scientific Audit R1–R6 & Overlap Analysis (09–15/12/2026) | `workbench/docs/reviews/20261209-failure-impact-ranking/` | **60** | 32 | 1 | 16 | 7 | 4 | 0 | 0 |
| **Tổng cộng (8 thư mục)** | `workbench/docs/reviews/20261122..20261209` | **182** | **72** | **1** | **30** | **62** | **4** | **7** | **6** |

---

## Phần I. Danh sách đầy đủ 7 giai đoạn nghiên cứu (182 deliverables + 9 tài liệu/HTML trong `probe_runs/`)

### Giai đoạn 1a. Kiểm định Parity G1/G2 (22/11/2026)

- **Thư mục:** `workbench/docs/reviews/20261122-g1-g2-parity-verification/` — **4 file** (1 `.json`, 3 `.md`)
- **Nội dung:** Đối chiếu bit-exact G1/G2 giữa adapter và native trên các model chủ chốt.

- [PARITY_V3_PAUSE_HANDOFF.md](workbench/docs/reviews/20261122-g1-g2-parity-verification/PARITY_V3_PAUSE_HANDOFF.md) (`8.6 KB`)
- [REPORT.md](workbench/docs/reviews/20261122-g1-g2-parity-verification/REPORT.md) (`11.1 KB`)
- [TOP10_BOUNDARY_AND_DCNET_DIFFS.md](workbench/docs/reviews/20261122-g1-g2-parity-verification/TOP10_BOUNDARY_AND_DCNET_DIFFS.md) (`9.4 KB`)
- [g1_real_worker_9models.json](workbench/docs/reviews/20261122-g1-g2-parity-verification/g1_real_worker_9models.json) (`3.7 KB`)

### Giai đoạn 1b. Splits, Leaderboard & Transfer/In-Domain EDIR & PinPoint (23–25/11/2026)

- **Thư mục:** `workbench/docs/reviews/20261123-edir-pinpoint-splits/` — **16 file** (2 `.json`, 7 `.md`, 7 `.txt`)
- **Nội dung:** Thiết lập split chuẩn 70/10/20 (seed 42), bảng xếp hạng 16 model in-domain & 38/38 transfer evals.
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/benchmark_runs/` (**194 file**) và `workbench/artifacts/transfer_evals/` (**125 file**).

- [LEADERBOARD_EDIR.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/LEADERBOARD_EDIR.md) (`4.2 KB`)
- [LEADERBOARD_PINPOINT.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/LEADERBOARD_PINPOINT.md) (`2.9 KB`)
- [MASTER_BENCHMARK_SUMMARY.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/MASTER_BENCHMARK_SUMMARY.md) (`8.8 KB`)
- [PILOT_EDIR_CLIP4CIR_SPRC.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/PILOT_EDIR_CLIP4CIR_SPRC.md) (`5.4 KB`)
- [SPLIT_AND_TRAINING_PROTOCOL.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/SPLIT_AND_TRAINING_PROTOCOL.md) (`17.8 KB`)
- [TRANSFER_AND_INDOMAIN_EDIR.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/TRANSFER_AND_INDOMAIN_EDIR.md) (`6.7 KB`)
- [TRANSFER_AND_INDOMAIN_PINPOINT.md](workbench/docs/reviews/20261123-edir-pinpoint-splits/TRANSFER_AND_INDOMAIN_PINPOINT.md) (`6.3 KB`)
- [manifests/edir_70_10_20_seed42.json](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/edir_70_10_20_seed42.json) (`70.0 KB`)
- [manifests/edir_test_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/edir_test_ids.txt) (`4.7 KB`)
- [manifests/edir_train_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/edir_train_ids.txt) (`16.3 KB`)
- [manifests/edir_val_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/edir_val_ids.txt) (`2.3 KB`)
- [manifests/pinpoint_70_10_20_seed42.json](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/pinpoint_70_10_20_seed42.json) (`158.4 KB`)
- [manifests/pinpoint_multi_image_eval_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/pinpoint_multi_image_eval_ids.txt) (`10.5 KB`)
- [manifests/pinpoint_test_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/pinpoint_test_ids.txt) (`15.7 KB`)
- [manifests/pinpoint_train_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/pinpoint_train_ids.txt) (`55.4 KB`)
- [manifests/pinpoint_val_ids.txt](workbench/docs/reviews/20261123-edir-pinpoint-splits/manifests/pinpoint_val_ids.txt) (`8.0 KB`)

### Giai đoạn 2. Khảo sát sâu CIR Failure & Taxonomy (25/11/2026)

- **Thư mục:** `workbench/docs/reviews/20261125-cir-failure-research/` — **7 file** (7 `.md`)
- **Nội dung:** 7 báo cáo khảo sát định tính/định lượng lớn hình thành bộ taxonomy 29 failure modes `F01–F29`.

- [CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md) (`339.6 KB`)
- [CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md) (`42.0 KB`)
- [CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md) (`32.2 KB`)
- [CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md) (`27.6 KB`)
- [CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md) (`36.4 KB`)
- [CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md) (`44.6 KB`)
- [CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md](workbench/docs/reviews/20261125-cir-failure-research/CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md) (`31.5 KB`)

### Giai đoạn 3. Thí nghiệm Probe v1 (28/11/2026)

- **Thư mục:** `workbench/docs/reviews/20261128-cir-one-run-probes/` — **4 file** (2 `.json`, 2 `.md`)
- **Nội dung:** Chạy 18 bộ probe chẩn đoán (`E01–E18`) trên 16 model × 3 dataset (EDIR, FashionIQ, PinPoint).
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/probe_runs/20261128_one_run/` (**1,099 file**: 879 dữ liệu + 220 ảnh contact sheets `.jpg`), trong đó có tài liệu rubric riêng: [ANNOTATION_RUBRIC.md](workbench/artifacts/probe_runs/20261128_one_run/e18_blind_audit/ANNOTATION_RUBRIC.md) *(untracked/local)* và [annotator_template.csv](workbench/artifacts/probe_runs/20261128_one_run/e18_blind_audit/annotator_template.csv) *(untracked/local)*.

- [CIR_ONE_RUN_PROBE_EVIDENCE_DOSSIER.md](workbench/docs/reviews/20261128-cir-one-run-probes/CIR_ONE_RUN_PROBE_EVIDENCE_DOSSIER.md) (`178.0 KB`)
- [CIR_ONE_RUN_PROBE_REPORT.md](workbench/docs/reviews/20261128-cir-one-run-probes/CIR_ONE_RUN_PROBE_REPORT.md) (`92.3 KB`)
- [cohort_manifest.json](workbench/docs/reviews/20261128-cir-one-run-probes/cohort_manifest.json) (`54.8 KB`)
- [coverage_matrix.json](workbench/docs/reviews/20261128-cir-one-run-probes/coverage_matrix.json) (`12.7 KB`)

### Giai đoạn 4. Thí nghiệm Rerun v2 & Tổng hợp Roadmap (29/11–01/12/2026)

- **Thư mục:** `workbench/docs/reviews/20261129-cir-rerun-v2/` — **8 file** (5 `.json`, 3 `.md`)
- **Nội dung:** Rerun có kiểm soát v2 (bổ sung `V05`, `V06`, `V07 GME-2B`, `E04 reps`, `E18 v2`) và tổng hợp roadmap.
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/probe_runs/20261129_rerun_v2/` (**1,253 file**: 1,072 dữ liệu + 181 ảnh `.jpg`), trong đó có tài liệu rubric riêng: [README_ANNOTATOR.md](workbench/artifacts/probe_runs/20261129_rerun_v2/e18_v2_blind_audit/blind_release/README_ANNOTATOR.md) *(untracked/local)* và [rating_sheet_template.csv](workbench/artifacts/probe_runs/20261129_rerun_v2/e18_v2_blind_audit/blind_release/rating_sheet_template.csv) *(untracked/local)*.

- [CIR_RERUN_V2_EVIDENCE_DOSSIER.md](workbench/docs/reviews/20261129-cir-rerun-v2/CIR_RERUN_V2_EVIDENCE_DOSSIER.md) (`60.9 KB`)
- [CIR_RERUN_V2_REPORT.md](workbench/docs/reviews/20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md) (`63.8 KB`)
- [CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md](workbench/docs/reviews/20261129-cir-rerun-v2/CIR_RESEARCH_SYNTHESIS_AND_ROADMAP.md) (`38.6 KB`)
- [coverage_matrix_v2.json](workbench/docs/reviews/20261129-cir-rerun-v2/coverage_matrix_v2.json) (`20.3 KB`)
- [per_query_audit_sample.json](workbench/docs/reviews/20261129-cir-rerun-v2/per_query_audit_sample.json) (`73.4 KB`)
- [run_manifest_v2.json](workbench/docs/reviews/20261129-cir-rerun-v2/run_manifest_v2.json) (`37.0 KB`)
- [unit_test_results.json](workbench/docs/reviews/20261129-cir-rerun-v2/unit_test_results.json) (`12.5 KB`)
- [v1_to_v2_delta.json](workbench/docs/reviews/20261129-cir-rerun-v2/v1_to_v2_delta.json) (`27.1 KB`)

### Giai đoạn 5. Kiểm định & Sửa lỗi v3 + Chẩn đoán VLM-Proxy 4 tầng (01–04/12/2026)

- **Thư mục:** `workbench/docs/reviews/20261201-cir-failure-validation-v3/` — **19 file** (1 `.csv`, 6 `.json`, 12 `.md`)
- **Nội dung:** Tái tính & kiểm định toàn diện v3 (`F01–F29`), bổ sung full-gallery GME-2B PinPoint, locked banks, blind labeling pack và chẩn đoán VLM-Proxy 4 tầng cách ly.
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/probe_runs/20261201_repair_v3/` (**7,228 file**: 273 dữ liệu + 6,955 ảnh `.jpg` blind labeling & escalation). Các file tài liệu/HTML độc lập trong thư mục chạy thô này được liệt kê riêng ngay bên dưới.

- [AUDIT_VALIDATION_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md) (`51.5 KB`)
- [BLIND_LABELING_HANDOFF_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/BLIND_LABELING_HANDOFF_V3.md) (`8.6 KB`)
- [CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md) (`22.7 KB`)
- [CIR_FAILURE_STATUS_F01_F29_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md) (`100.4 KB`)
- [CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md) (`70.2 KB`)
- [CIR_FAILURE_VALIDATION_V3_REPORT.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md) (`37.7 KB`)
- [EXECUTION_LOG_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/EXECUTION_LOG_V3.md) (`11.8 KB`)
- [REPAIR_PLAN_V3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/REPAIR_PLAN_V3.md) (`25.2 KB`)
- [V2_TO_V3_DELTA.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/V2_TO_V3_DELTA.md) (`31.4 KB`)
- [V3_REVIEW_RESPONSE_20261202.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/V3_REVIEW_RESPONSE_20261202.md) (`36.2 KB`)
- [artifact_inventory_v3.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/artifact_inventory_v3.json) (`1.52 MB`)
- [artifact_inventory_v3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/artifact_inventory_v3.md) (`21.1 KB`)
- [audit_validation_v3.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/audit_validation_v3.json) (`97.3 KB`)
- [cir_failure_status_f01_f29_v3.csv](workbench/docs/reviews/20261201-cir-failure-validation-v3/cir_failure_status_f01_f29_v3.csv) (`64.8 KB`)
- [cir_failure_status_f01_f29_v3.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/cir_failure_status_f01_f29_v3.json) (`103.5 KB`)
- [coverage_matrix_v3.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/coverage_matrix_v3.json) (`38.5 KB`)
- [coverage_matrix_v3.md](workbench/docs/reviews/20261201-cir-failure-validation-v3/coverage_matrix_v3.md) (`22.0 KB`)
- [run_manifest_v3.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/run_manifest_v3.json) (`89.8 KB`)
- [v2_to_v3_delta.json](workbench/docs/reviews/20261201-cir-failure-validation-v3/v2_to_v3_delta.json) (`109.0 KB`)

#### Tài liệu & HTML chẩn đoán độc lập trong `workbench/artifacts/probe_runs/20261201_repair_v3/` (`7` file `.md`/`.html`, untracked/local)

- [workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/RUBRIC_V3.md](workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/RUBRIC_V3.md) (`2.7 KB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_post_tier3_v3.html](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_post_tier3_v3.html) (`807.7 KB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_post_tier4_v3.html](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_post_tier4_v3.html) (`92.1 KB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_v3.html](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/human_escalation_queue_v3.html) (`980.3 KB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/preview_post_tier4_residual_38_v3.html](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/preview_post_tier4_residual_38_v3.html) (`1.77 MB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/preview_residual_examples_v3.html](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/preview_residual_examples_v3.html) (`963.3 KB`) *(untracked/local)*
- [workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/vlm_proxy_diagnostic_report_v3.md](workbench/artifacts/probe_runs/20261201_repair_v3/vlm_proxy_judge/vlm_proxy_diagnostic_report_v3.md) (`7.6 KB`) *(untracked/local)*

### Giai đoạn 6. Xác nhận One-Run Verification v4 & Khắc phục v4.1 (06–09/12/2026) — MỚI

- **Thư mục:** `workbench/docs/reviews/20261206-cir-failure-confirmation-v4/` — **64 file** (13 `.csv`, 6 `.gz`, 39 `.json`, 6 `.md`)
- **Nội dung:** Chuỗi thí nghiệm xác nhận `J00–J16` (GME resolution 2×2, fusion decomposition, Q-Former multilayer, L-BFGS-B probes, V05/V06/E16 training, weak-data probes, E13/F16/F17) và khắc phục 7 phát hiện review (`v4.1`).
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/probe_runs/20261206_confirm_v4/` (**244 file**).

#### File ở gốc (`10` file)
- [CIR_FAILURE_CONFIRMATION_V4_COMPREHENSIVE_REPORT.vi.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/CIR_FAILURE_CONFIRMATION_V4_COMPREHENSIVE_REPORT.vi.md) (`89.8 KB`)
- [FINAL_REPORT_V4.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/FINAL_REPORT_V4.md) (`3.2 KB`)
- [FINAL_STATUS.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/FINAL_STATUS.json) (`3.5 KB`)
- [REVIEW_18735B7_REMEDIATION_REPORT.vi.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/REVIEW_18735B7_REMEDIATION_REPORT.vi.md) (`20.3 KB`)
- [artifact_manifest.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/artifact_manifest.json) (`18.9 KB`)
- [blocked_items.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/blocked_items.md) (`717 B`)
- [failure_status_F01_F29_v4.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/failure_status_F01_F29_v4.csv) (`3.9 KB`)
- [failure_status_F01_F29_v4.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/failure_status_F01_F29_v4.json) (`36.8 KB`)
- [failure_status_F01_F29_v4.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/failure_status_F01_F29_v4.md) (`4.4 KB`)
- [verify_v4_report.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/verify_v4_report.json) (`1.2 KB`)

#### Snapshot baseline trước khắc phục v4.1 — `baseline_18735b7/` (`9` file)
- [baseline_18735b7/FINAL_STATUS.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/FINAL_STATUS.json) (`3.3 KB`)
- [baseline_18735b7/failure_status_F01_F29_v4.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/failure_status_F01_F29_v4.json) (`35.4 KB`)
- [baseline_18735b7/j07_probes_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/j07_probes_summary.json) (`42.9 KB`)
- [baseline_18735b7/j07_probes_table.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/j07_probes_table.csv) (`10.0 KB`)
- [baseline_18735b7/j12_v06_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/j12_v06_aggregate_summary.json) (`49.9 KB`)
- [baseline_18735b7/j13_e16_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/j13_e16_aggregate_summary.json) (`131.6 KB`)
- [baseline_18735b7/j14_weak_data_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/j14_weak_data_summary.json) (`12.5 KB`)
- [baseline_18735b7/parity_summary_v4.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/parity_summary_v4.json) (`21.5 KB`)
- [baseline_18735b7/table_a_native_adapter.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/baseline_18735b7/table_a_native_adapter.csv) (`829 B`)

#### Dữ liệu bằng chứng xuất chính thức — `evidence_export/` (`45` file)
- [evidence_export/FINAL_STATUS.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/FINAL_STATUS.json) (`3.5 KB`)
- [evidence_export/e01_density_controlled.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/e01_density_controlled.json) (`3.2 KB`)
- [evidence_export/e03_rarity_nesting.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/e03_rarity_nesting.json) (`16.6 KB`)
- [evidence_export/e13_retention_all17.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/e13_retention_all17.csv) (`1.9 KB`)
- [evidence_export/e17_epoch_availability.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/e17_epoch_availability.json) (`242.6 KB`)
- [evidence_export/evidence_index.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/evidence_index.json) (`7.1 KB`)
- [evidence_export/f16_gme_csls.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/f16_gme_csls.json) (`3.4 KB`)
- [evidence_export/f17_dev_calibrated_detector.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/f17_dev_calibrated_detector.json) (`8.7 KB`)
- [evidence_export/failure_status_F01_F29_v4.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/failure_status_F01_F29_v4.csv) (`3.9 KB`)
- [evidence_export/failure_status_F01_F29_v4.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/failure_status_F01_F29_v4.json) (`36.8 KB`)
- [evidence_export/gme_runtime_audit.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/gme_runtime_audit.json) (`1.0 KB`)
- [evidence_export/j03_gme_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j03_gme_summary.json) (`3.1 KB`)
- [evidence_export/j04_resolution_2x2_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j04_resolution_2x2_summary.json) (`11.1 KB`)
- [evidence_export/j05_fusion_decomp_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j05_fusion_decomp_summary.json) (`471.1 KB`)
- [evidence_export/j06_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j06_aggregate_summary.json) (`67.0 KB`)
- [evidence_export/j07_probes_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j07_probes_summary.json) (`217.1 KB`)
- [evidence_export/j07_probes_table.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j07_probes_table.csv) (`19.9 KB`)
- [evidence_export/j08_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j08_aggregate_summary.json) (`15.6 KB`)
- [evidence_export/j09_banks_audit.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j09_banks_audit.json) (`17.8 KB`)
- [evidence_export/j10_label_status.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j10_label_status.json) (`556 B`)
- [evidence_export/j12_clip4cir_per_query_eval.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j12_clip4cir_per_query_eval.jsonl.gz) (`112.4 KB`)
- [evidence_export/j12_conesep_per_query_eval.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j12_conesep_per_query_eval.jsonl.gz) (`111.6 KB`)
- [evidence_export/j12_sprc_per_query_eval.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j12_sprc_per_query_eval.jsonl.gz) (`116.0 KB`)
- [evidence_export/j12_v06_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j12_v06_aggregate_summary.json) (`123.1 KB`)
- [evidence_export/j13_clip4cir_per_query.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j13_clip4cir_per_query.jsonl.gz) (`59.2 KB`)
- [evidence_export/j13_conesep_per_query.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j13_conesep_per_query.jsonl.gz) (`64.1 KB`)
- [evidence_export/j13_domain_lock.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j13_domain_lock.json) (`5.3 KB`)
- [evidence_export/j13_e16_aggregate_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j13_e16_aggregate_summary.json) (`201.0 KB`)
- [evidence_export/j13_sprc_per_query.jsonl.gz](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j13_sprc_per_query.jsonl.gz) (`57.1 KB`)
- [evidence_export/j14_missing_direct_labels.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j14_missing_direct_labels.csv) (`845 B`)
- [evidence_export/j14_pinpoint_f13_descriptive.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j14_pinpoint_f13_descriptive.csv) (`6.3 KB`)
- [evidence_export/j14_weak_data_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/j14_weak_data_summary.json) (`12.8 KB`)
- [evidence_export/missing_image_axis_labels.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/missing_image_axis_labels.csv) (`439.3 KB`)
- [evidence_export/missing_inputs.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/missing_inputs.csv) (`256 B`)
- [evidence_export/missing_labels_by_suite.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/missing_labels_by_suite.csv) (`189 B`)
- [evidence_export/parity_summary_v4.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/parity_summary_v4.json) (`27.2 KB`)
- [evidence_export/pp_overlap_sensitivity.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/pp_overlap_sensitivity.json) (`12.7 KB`)
- [evidence_export/preflight.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/preflight.json) (`4.1 KB`)
- [evidence_export/proxy_diagnostic_annex.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/proxy_diagnostic_annex.json) (`10.7 KB`)
- [evidence_export/resource_estimate.md](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/resource_estimate.md) (`1.3 KB`)
- [evidence_export/section_b_audit.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/section_b_audit.json) (`2.3 KB`)
- [evidence_export/table_a_native_adapter.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/table_a_native_adapter.csv) (`1.8 KB`)
- [evidence_export/table_b_publisher_v3.csv](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/table_b_publisher_v3.csv) (`1.5 KB`)
- [evidence_export/v05_feature_banks_manifest.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/v05_feature_banks_manifest.json) (`350 B`)
- [evidence_export/v06_edir_all_sibling_support_summary.json](workbench/docs/reviews/20261206-cir-failure-confirmation-v4/evidence_export/v06_edir_all_sibling_support_summary.json) (`9.2 KB`)

### Giai đoạn 7. Full-29 Failure Impact Ranking + Dense AI Annotation + Independent Scientific Audit R1–R6 & Overlap Analysis (09–15/12/2026) — MỚI NHẤT

- **Thư mục:** `workbench/docs/reviews/20261209-failure-impact-ranking/` — **60 file** (16 `.csv`, 1 `.html`, 7 `.json`, 32 `.md`, 4 `.svg`)
- **Nội dung:** Đo đạc và so sánh trung lập đầy đủ `F01–F29` trên 6 tiêu chí, tách riêng Track 1 / Track 2 (Dense AI `dense_v2` 683/683 lượt Codex 6.1-sol-high, 180 representative queries) / Track 3 / F19 annotation audit, phân tích overlap 19 model failure và hoàn tất audit khoa học R1–R6.
- **Dữ liệu chạy thô:** Nằm ở `workbench/artifacts/probe_runs/20261209_failure_impact_ranking/` (gồm raw judgments `codex_judge/`, `codex_judge_dense_v2/`, `codex_probe/`, và 3 snapshot `snapshots/{state1_published_20cb662,state2_logic_fixed_sparse,state3_dense_final}`; tổng **139 file**).

#### Báo cáo chính, dashboard & cấu hình ở gốc (`13` file)
- [BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md](workbench/docs/reviews/20261209-failure-impact-ranking/BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md) (`16.7 KB`)
- [REPORT_FULL29.vi.md](workbench/docs/reviews/20261209-failure-impact-ranking/REPORT_FULL29.vi.md) (`65.2 KB`)
- [codex_provenance.json](workbench/docs/reviews/20261209-failure-impact-ranking/codex_provenance.json) (`18.5 KB`)
- [definition_cards_F01_F29.json](workbench/docs/reviews/20261209-failure-impact-ranking/definition_cards_F01_F29.json) (`36.4 KB`)
- [failure_impact_ranking.csv](workbench/docs/reviews/20261209-failure-impact-ranking/failure_impact_ranking.csv) (`56.4 KB`)
- [failure_impact_ranking.json](workbench/docs/reviews/20261209-failure-impact-ranking/failure_impact_ranking.json) (`154.0 KB`)
- [index.html](workbench/docs/reviews/20261209-failure-impact-ranking/index.html) (`1.37 MB`)
- [related_work_matrix.csv](workbench/docs/reviews/20261209-failure-impact-ranking/related_work_matrix.csv) (`38.0 KB`)
- [related_work_matrix.json](workbench/docs/reviews/20261209-failure-impact-ranking/related_work_matrix.json) (`88.6 KB`)
- [related_work_matrix.md](workbench/docs/reviews/20261209-failure-impact-ranking/related_work_matrix.md) (`29.4 KB`)
- [sampling_manifest.json](workbench/docs/reviews/20261209-failure-impact-ranking/sampling_manifest.json) (`6.9 KB`)
- [strong_cohort_spec.json](workbench/docs/reviews/20261209-failure-impact-ranking/strong_cohort_spec.json) (`6.3 KB`)
- [verification_report.json](workbench/docs/reviews/20261209-failure-impact-ranking/verification_report.json) (`420 B`)

#### Biểu đồ SVG — `charts/` (`4` file)
- [charts/cooccurrence_jaccard_heatmap.svg](workbench/docs/reviews/20261209-failure-impact-ranking/charts/cooccurrence_jaccard_heatmap.svg) (`62.6 KB`)
- [charts/model_x_failure_heatmap.svg](workbench/docs/reviews/20261209-failure-impact-ranking/charts/model_x_failure_heatmap.svg) (`71.5 KB`)
- [charts/observed_burden_ci_ai_weighted.svg](workbench/docs/reviews/20261209-failure-impact-ranking/charts/observed_burden_ci_ai_weighted.svg) (`11.5 KB`)
- [charts/observed_burden_ci_deterministic.svg](workbench/docs/reviews/20261209-failure-impact-ranking/charts/observed_burden_ci_deterministic.svg) (`6.1 KB`)

#### Bảng số liệu phân rã — `tables/` (`14` file)
- [tables/cooccurrence_matrix.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/cooccurrence_matrix.csv) (`70.4 KB`)
- [tables/cooccurrence_query_pool.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/cooccurrence_query_pool.csv) (`56.2 KB`)
- [tables/dense_coverage_and_counts.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/dense_coverage_and_counts.csv) (`6.1 KB`)
- [tables/official_vs_ai_diagnostic.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/official_vs_ai_diagnostic.csv) (`671 B`)
- [tables/per_dataset_metrics.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/per_dataset_metrics.csv) (`9.7 KB`)
- [tables/per_failure_ab_agreement.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/per_failure_ab_agreement.csv) (`1.1 KB`)
- [tables/per_family_and_strong_cohort.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/per_family_and_strong_cohort.csv) (`38.4 KB`)
- [tables/per_model_metrics.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/per_model_metrics.csv) (`209.5 KB`)
- [tables/sensitivity_and_bounds.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/sensitivity_and_bounds.csv) (`2.0 KB`)
- [tables/three_state_comparison.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/three_state_comparison.csv) (`4.0 KB`)
- [tables/track2_19_model_failures.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_model_failures.csv) (`5.1 KB`)
- [tables/track2_19_overlap_analysis.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/track2_19_overlap_analysis.csv) (`2.4 KB`)
- [tables/track3_evidence_provenance.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/track3_evidence_provenance.csv) (`8.0 KB`)
- [tables/unique_observed_within_assessed.csv](workbench/docs/reviews/20261209-failure-impact-ranking/tables/unique_observed_within_assessed.csv) (`1.3 KB`)

#### 29 Evidence Cards — `evidence_cards/` (`29` file)
- [evidence_cards/F01.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F01.md) (`7.6 KB`)
- [evidence_cards/F02.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F02.md) (`6.8 KB`)
- [evidence_cards/F03.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F03.md) (`7.2 KB`)
- [evidence_cards/F04.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F04.md) (`7.6 KB`)
- [evidence_cards/F05.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F05.md) (`7.0 KB`)
- [evidence_cards/F06.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F06.md) (`6.2 KB`)
- [evidence_cards/F07.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F07.md) (`7.4 KB`)
- [evidence_cards/F08.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F08.md) (`7.1 KB`)
- [evidence_cards/F09.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F09.md) (`6.0 KB`)
- [evidence_cards/F10.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F10.md) (`7.1 KB`)
- [evidence_cards/F11.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F11.md) (`4.1 KB`)
- [evidence_cards/F12.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F12.md) (`6.6 KB`)
- [evidence_cards/F13.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F13.md) (`6.1 KB`)
- [evidence_cards/F14.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F14.md) (`4.3 KB`)
- [evidence_cards/F15.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F15.md) (`5.4 KB`)
- [evidence_cards/F16.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F16.md) (`5.1 KB`)
- [evidence_cards/F17.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F17.md) (`4.2 KB`)
- [evidence_cards/F18.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F18.md) (`4.4 KB`)
- [evidence_cards/F19.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F19.md) (`8.1 KB`)
- [evidence_cards/F20.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F20.md) (`6.6 KB`)
- [evidence_cards/F21.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F21.md) (`5.7 KB`)
- [evidence_cards/F22.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F22.md) (`4.5 KB`)
- [evidence_cards/F23.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F23.md) (`5.1 KB`)
- [evidence_cards/F24.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F24.md) (`5.7 KB`)
- [evidence_cards/F25.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F25.md) (`5.3 KB`)
- [evidence_cards/F26.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F26.md) (`6.0 KB`)
- [evidence_cards/F27.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F27.md) (`4.2 KB`)
- [evidence_cards/F28.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F28.md) (`4.3 KB`)
- [evidence_cards/F29.md](workbench/docs/reviews/20261209-failure-impact-ranking/evidence_cards/F29.md) (`4.5 KB`)

---

## Phần II. Dữ liệu chạy thô & Artifacts thí nghiệm (`10,282` file, untracked/local)

Các file dữ liệu thô, embedding, per-query logs, blind-labeling images và snapshots nằm trong `workbench/artifacts/` (được gitignore theo chính sách repo, lưu cục bộ trên máy):

| Thư mục | Tổng số file | File dữ liệu / log / JSON / CSV / NPZ | Ảnh `.jpg` (blind audit / escalation) | Mô tả |
|---|---:|---:|---:|---|
| `workbench/artifacts/probe_runs/20261128_one_run/` | **1,099** | 879 | 220 | Probe v1 (`E01–E18`, 16 model × 3 dataset, `e18_blind_audit` contact sheets) |
| `workbench/artifacts/probe_runs/20261129_rerun_v2/` | **1,253** | 1,072 | 181 | Rerun v2 (16 model × 3 dataset, `e04_reps`, `v05`, `v06`, `v07_gme`, `e18_v2`) |
| `workbench/artifacts/probe_runs/20261201_repair_v3/` | **7,228** | 273 | 6,955 | Repair v3 (`locked_banks`, `v03`, `e05`, `v07_gme_pinpoint_full`, `blind_labeling_pack_v3`, `vlm_proxy_judge`) |
| `workbench/artifacts/probe_runs/20261206_confirm_v4/` | **244** | 244 | 0 | Confirmation v4/v4.1 (`j01`–`j15`, `gme_cache`, `evidence_export`, `stamps`, `heartbeats`) |
| `workbench/artifacts/probe_runs/20261209_failure_impact_ranking/` | **139** | 139 | 0 | Full-29 Ranking (`codex_judge`, `codex_judge_dense_v2`, `codex_probe`, 3 snapshots `state1/state2/state3`) |
| **Tổng `probe_runs/`** | **9,963** | **2,607** | **7,356** | 5 đợt chạy probe/confirmation/ranking |
| `workbench/artifacts/benchmark_runs/` | **194** | 194 | 0 | 16 model × EDIR & PinPoint in-domain (`34 .pt`, `96 .json`, `32 .jsonl`, `30 .log`, `2 .pkl`) |
| `workbench/artifacts/transfer_evals/` | **125** | 125 | 0 | 38/38 transfer evals CIRR/FIQ → EDIR/PinPoint (`82 .json`, `41 .log`, `2 .pkl`) |
| **Tổng cộng dữ liệu thí nghiệm thô** | **10,282** | **2,926** | **7,356** | |

*(Ghi chú: các thư mục dữ liệu nền FashionIQ/parity khác của workbench nằm tại `workbench/artifacts/parity/` [509 file], `workbench/artifacts/composition/` [281 file], `workbench/artifacts/reports/` [64 file], `workbench/artifacts/results/` [18 file], và CSDL cục bộ `workbench/artifacts/workbench.duckdb` [untracked/local].)*

---

## Phần III. Mã nguồn nghiên cứu chuyên biệt (`105` file)

### `workbench/benchmarks/` — 23 file (Huấn luyện, đánh giá & transfer EDIR / PinPoint (16 model))

- [__init__.py](workbench/benchmarks/__init__.py)
- [datasets.py](workbench/benchmarks/datasets.py)
- [evaluators.py](workbench/benchmarks/evaluators.py)
- [schema.py](workbench/benchmarks/schema.py)
- [trainers/__init__.py](workbench/benchmarks/trainers/__init__.py)
- [trainers/common.py](workbench/benchmarks/trainers/common.py)
- [trainers/eval_transfer_worker.py](workbench/benchmarks/trainers/eval_transfer_worker.py)
- [trainers/generate_master_comparison_report.py](workbench/benchmarks/trainers/generate_master_comparison_report.py)
- [trainers/run_benchmark_suite.py](workbench/benchmarks/trainers/run_benchmark_suite.py)
- [trainers/run_transfer_suite.py](workbench/benchmarks/trainers/run_transfer_suite.py)
- [trainers/train_clip4cir.py](workbench/benchmarks/trainers/train_clip4cir.py)
- [trainers/train_clvcnet.py](workbench/benchmarks/trainers/train_clvcnet.py)
- [trainers/train_csmcir.py](workbench/benchmarks/trainers/train_csmcir.py)
- [trainers/train_dcnet.py](workbench/benchmarks/trainers/train_dcnet.py)
- [trainers/train_encoder.py](workbench/benchmarks/trainers/train_encoder.py)
- [trainers/train_ilearn.py](workbench/benchmarks/trainers/train_ilearn.py)
- [trainers/train_limn.py](workbench/benchmarks/trainers/train_limn.py)
- [trainers/train_mtst_ptha.py](workbench/benchmarks/trainers/train_mtst_ptha.py)
- [trainers/train_qure.py](workbench/benchmarks/trainers/train_qure.py)
- [trainers/train_qure_upstream_ckpt.py](workbench/benchmarks/trainers/train_qure_upstream_ckpt.py)
- [trainers/train_sprc.py](workbench/benchmarks/trainers/train_sprc.py)
- [trainers/train_tgcir.py](workbench/benchmarks/trainers/train_tgcir.py)
- [trainers/train_tme.py](workbench/benchmarks/trainers/train_tme.py)

### `workbench/probes/` — 12 file (Pipeline Probe v1 (`E01–E18`))

- [__init__.py](workbench/probes/__init__.py)
- [aggregate_report.py](workbench/probes/aggregate_report.py)
- [arbiter_clip.py](workbench/probes/arbiter_clip.py)
- [build_cohorts.py](workbench/probes/build_cohorts.py)
- [cohort.py](workbench/probes/cohort.py)
- [e18_audit_pack.py](workbench/probes/e18_audit_pack.py)
- [evidence_dossier.py](workbench/probes/evidence_dossier.py)
- [model_adapter.py](workbench/probes/model_adapter.py)
- [stats_utils.py](workbench/probes/stats_utils.py)
- [train_arms.py](workbench/probes/train_arms.py)
- [verify_all.py](workbench/probes/verify_all.py)
- [worker_eval.py](workbench/probes/worker_eval.py)

### `workbench/probes_v2/` — 16 file (Pipeline Rerun v2 (`V05`, `V06`, `V07 GME-2B`, `E04`, `E18 v2`))

- [__init__.py](workbench/probes_v2/__init__.py)
- [arbiter_enrich_v2.py](workbench/probes_v2/arbiter_enrich_v2.py)
- [cohorts_v2.py](workbench/probes_v2/cohorts_v2.py)
- [e04_probe_v2.py](workbench/probes_v2/e04_probe_v2.py)
- [e18_v2.py](workbench/probes_v2/e18_v2.py)
- [manifest_v2.py](workbench/probes_v2/manifest_v2.py)
- [report_v2.py](workbench/probes_v2/report_v2.py)
- [suites_core_v2.py](workbench/probes_v2/suites_core_v2.py)
- [suites_extra_v2.py](workbench/probes_v2/suites_extra_v2.py)
- [test_logic_v2.py](workbench/probes_v2/test_logic_v2.py)
- [train_v2.py](workbench/probes_v2/train_v2.py)
- [v05_compositional.py](workbench/probes_v2/v05_compositional.py)
- [v07_gme.py](workbench/probes_v2/v07_gme.py)
- [v1_reanalysis.py](workbench/probes_v2/v1_reanalysis.py)
- [verify_v2.py](workbench/probes_v2/verify_v2.py)
- [worker_v2.py](workbench/probes_v2/worker_v2.py)

### `workbench/probes_v3/` — 10 file (Pipeline Validation & Repair v3 + VLM-Proxy 4 tầng)

- [__init__.py](workbench/probes_v3/__init__.py)
- [recompute_v3.py](workbench/probes_v3/recompute_v3.py)
- [report_v3.py](workbench/probes_v3/report_v3.py)
- [semantic_labels_v3.py](workbench/probes_v3/semantic_labels_v3.py)
- [test_v3.py](workbench/probes_v3/test_v3.py)
- [v03_and_banks_v3.py](workbench/probes_v3/v03_and_banks_v3.py)
- [v05_repaired_v3.py](workbench/probes_v3/v05_repaired_v3.py)
- [v07_gme_full_v3.py](workbench/probes_v3/v07_gme_full_v3.py)
- [verify_v3.py](workbench/probes_v3/verify_v3.py)
- [vlm_proxy_judge_v3.py](workbench/probes_v3/vlm_proxy_judge_v3.py)

### `workbench/probes_v4/` — 24 file (Pipeline Confirmation v4 / v4.1 (`J00–J16`))

- [__init__.py](workbench/probes_v4/__init__.py)
- [cache_validator.py](workbench/probes_v4/cache_validator.py)
- [datasets.py](workbench/probes_v4/datasets.py)
- [evidence.py](workbench/probes_v4/evidence.py)
- [j00_preflight.py](workbench/probes_v4/j00_preflight.py)
- [j01_parity.py](workbench/probes_v4/j01_parity.py)
- [j02_recompute.py](workbench/probes_v4/j02_recompute.py)
- [j03_j04_gme.py](workbench/probes_v4/j03_j04_gme.py)
- [j05_fusion_decomp.py](workbench/probes_v4/j05_fusion_decomp.py)
- [j06_qformer_multilayer.py](workbench/probes_v4/j06_qformer_multilayer.py)
- [j07_probes.py](workbench/probes_v4/j07_probes.py)
- [j08_composition_controls.py](workbench/probes_v4/j08_composition_controls.py)
- [j09_j10_banks_labels.py](workbench/probes_v4/j09_j10_banks_labels.py)
- [j11_v05_train.py](workbench/probes_v4/j11_v05_train.py)
- [j12_v06_train.py](workbench/probes_v4/j12_v06_train.py)
- [j13_e16_train.py](workbench/probes_v4/j13_e16_train.py)
- [j14_weak_data_probes.py](workbench/probes_v4/j14_weak_data_probes.py)
- [j15_cheap_extensions.py](workbench/probes_v4/j15_cheap_extensions.py)
- [j16_finalize.py](workbench/probes_v4/j16_finalize.py)
- [queue_def.py](workbench/probes_v4/queue_def.py)
- [specs.py](workbench/probes_v4/specs.py)
- [supervisor.py](workbench/probes_v4/supervisor.py)
- [test_v4.py](workbench/probes_v4/test_v4.py)
- [verify_v4.py](workbench/probes_v4/verify_v4.py)

### `workbench/failure_impact_ranking/` — 14 file (Pipeline Full-29 Failure Impact Ranking, Dense AI & Scientific Audit R1–R6)

- [README.md](workbench/failure_impact_ranking/README.md)
- [__init__.py](workbench/failure_impact_ranking/__init__.py)
- [audit_inputs.py](workbench/failure_impact_ranking/audit_inputs.py)
- [canonical_table.py](workbench/failure_impact_ranking/canonical_table.py)
- [codex_judge.py](workbench/failure_impact_ranking/codex_judge.py)
- [dense_judge.py](workbench/failure_impact_ranking/dense_judge.py)
- [metrics_and_ranking.py](workbench/failure_impact_ranking/metrics_and_ranking.py)
- [recompute.py](workbench/failure_impact_ranking/recompute.py)
- [related_work.py](workbench/failure_impact_ranking/related_work.py)
- [render_outputs.py](workbench/failure_impact_ranking/render_outputs.py)
- [sampling.py](workbench/failure_impact_ranking/sampling.py)
- [taxonomy.py](workbench/failure_impact_ranking/taxonomy.py)
- [tests/test_ranking_pipeline.py](workbench/failure_impact_ranking/tests/test_ranking_pipeline.py)
- [verify.py](workbench/failure_impact_ranking/verify.py)

### Script chạy thí nghiệm trong `workbench/scripts/` — 6 file

- [workbench/scripts/build_edir_pinpoint_splits.py](workbench/scripts/build_edir_pinpoint_splits.py)
- [workbench/scripts/run_cir_probes.py](workbench/scripts/run_cir_probes.py)
- [workbench/scripts/run_cir_probes_v2.py](workbench/scripts/run_cir_probes_v2.py)
- [workbench/scripts/run_cir_repair_v3.py](workbench/scripts/run_cir_repair_v3.py)
- [workbench/scripts/run_cir_confirm_v4.py](workbench/scripts/run_cir_confirm_v4.py)
- [workbench/scripts/verify_all_13_trainers.py](workbench/scripts/verify_all_13_trainers.py)

---

## Phần IV. Toàn bộ tài liệu & dữ liệu khác trong repo (quét sạch để không bỏ sót)

### 1. Bài báo PDF gốc & Tài liệu gốc repo

- **Bài báo PDF gốc (untracked/local):** [edir.pdf](edir.pdf) (`2.44 MB`), [pinpoint.pdf](pinpoint.pdf) (`5.17 MB`)
- **Tài liệu gốc repo (tracked):** [README.md](README.md), [AGENTS.md](AGENTS.md), [CHECKPOINT_SELECTION_REPORT.md](CHECKPOINT_SELECTION_REPORT.md), [CLEANUP_REPORT.md](CLEANUP_REPORT.md)
- **Ghi chú kỹ thuật khác:** [workbench/README.md](workbench/README.md), [teacher/README.md](teacher/README.md), [workbench/patches/csmcir.md](workbench/patches/csmcir.md), [workbench/artifacts/checkpoint_selection/20261106T233409+0700/manifests/INVESTIGATION_PLAN.md](workbench/artifacts/checkpoint_selection/20261106T233409+0700/manifests/INVESTIGATION_PLAN.md) *(untracked/local)*

### 2. Thử nghiệm & chẩn đoán giai đoạn tiền-workbench (tháng 08–09/2026, untracked/local)

- **`outputs/` — 35 báo cáo chẩn đoán `.md`** (tháng 09/2026, về `candidate_selector_diagnostic`, `latent_geometry_report`, `slot_specialization_report`, `feature_sufficiency_report`, `score_target_predictability_report`, v.v.):

<details>
<summary>Xem đầy đủ 35 file .md trong outputs/</summary>

- [outputs/2026-09-20/21-18-39/diagnostic_report.md](outputs/2026-09-20/21-18-39/diagnostic_report.md)
- [outputs/2026-09-20/21-19-14/candidate_selector_diagnostic.md](outputs/2026-09-20/21-19-14/candidate_selector_diagnostic.md)
- [outputs/diag_awta_seed42/candidate_selector_diagnostic.md](outputs/diag_awta_seed42/candidate_selector_diagnostic.md)
- [outputs/diag_baseline_seed42/candidate_selector_diagnostic.md](outputs/diag_baseline_seed42/candidate_selector_diagnostic.md)
- [outputs/diag_hard_wta_seed42/candidate_selector_diagnostic.md](outputs/diag_hard_wta_seed42/candidate_selector_diagnostic.md)
- [outputs/diagnose_latent_geometry_old/latent_geometry_report.md](outputs/diagnose_latent_geometry_old/latent_geometry_report.md)
- [outputs/diagnose_latent_geometry_strong/latent_geometry_report.md](outputs/diagnose_latent_geometry_strong/latent_geometry_report.md)
- [outputs/diagnose_r0_ncls_text_new_loss/diagnostic_report.md](outputs/diagnose_r0_ncls_text_new_loss/diagnostic_report.md)
- [outputs/diagnose_r0_ncls_text_old_loss/diagnostic_report.md](outputs/diagnose_r0_ncls_text_old_loss/diagnostic_report.md)
- [outputs/diagnose_selector_new/candidate_selector_diagnostic.md](outputs/diagnose_selector_new/candidate_selector_diagnostic.md)
- [outputs/diagnose_selector_old/candidate_selector_diagnostic.md](outputs/diagnose_selector_old/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/attention_val160/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/attention_val160/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_gain_stream_val160_true/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_gain_stream_val160_true/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_gain_stream_val160_true_timestep/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_gain_stream_val160_true_timestep/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_train160/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_train160/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_val160_true/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_val160_true/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_val160_true_timestep/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_pair_gain_stream_val160_true_timestep/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_stream_val160/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_stream_val160/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_val160/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_val160/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_val160_true/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_val160_true/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/residual_ln_val160_true_timestep/candidate_selector_diagnostic.md](outputs/diagnostics/2026-09-21/residual_ln_val160_true_timestep/candidate_selector_diagnostic.md)
- [outputs/diagnostics/2026-09-21/score_feature_sufficiency_t0/feature_sufficiency_report.md](outputs/diagnostics/2026-09-21/score_feature_sufficiency_t0/feature_sufficiency_report.md)
- [outputs/diagnostics/2026-09-22/score_feature_overfit_256/legacy_independent_overfit_report.md](outputs/diagnostics/2026-09-22/score_feature_overfit_256/legacy_independent_overfit_report.md)
- [outputs/diagnostics/2026-09-22/score_target_predictability_fp16/score_target_predictability_report.md](outputs/diagnostics/2026-09-22/score_target_predictability_fp16/score_target_predictability_report.md)
- [outputs/diagnostics/v2-r0/old_geometry/latent_geometry_report.md](outputs/diagnostics/v2-r0/old_geometry/latent_geometry_report.md)
- [outputs/diagnostics/v2-r0/old_selector/candidate_selector_diagnostic.md](outputs/diagnostics/v2-r0/old_selector/candidate_selector_diagnostic.md)
- [outputs/diagnostics/v2-r0/old_vs_strong_matched/matched_geometry_comparison.md](outputs/diagnostics/v2-r0/old_vs_strong_matched/matched_geometry_comparison.md)
- [outputs/diagnostics/v2-r0/score_gain_stream_selector_val160/candidate_selector_diagnostic.md](outputs/diagnostics/v2-r0/score_gain_stream_selector_val160/candidate_selector_diagnostic.md)
- [outputs/diagnostics/v2-r0/slot_specialization_old/slot_specialization_report.md](outputs/diagnostics/v2-r0/slot_specialization_old/slot_specialization_report.md)
- [outputs/diagnostics/v2-r0/slot_specialization_strong/slot_specialization_report.md](outputs/diagnostics/v2-r0/slot_specialization_strong/slot_specialization_report.md)
- [outputs/diagnostics/v2-r0/strong_geometry/latent_geometry_report.md](outputs/diagnostics/v2-r0/strong_geometry/latent_geometry_report.md)
- [outputs/diagnostics/v2-r0/strong_selector/candidate_selector_diagnostic.md](outputs/diagnostics/v2-r0/strong_selector/candidate_selector_diagnostic.md)
- [outputs/diagnostics/v2-r0/strong_selector_val160/candidate_selector_diagnostic.md](outputs/diagnostics/v2-r0/strong_selector_val160/candidate_selector_diagnostic.md)
- [outputs/slot_specialization_lsafe01_best/slot_specialization_report.md](outputs/slot_specialization_lsafe01_best/slot_specialization_report.md)
- [outputs/slot_specialization_lsafe01_grad512/slot_specialization_report.md](outputs/slot_specialization_lsafe01_grad512/slot_specialization_report.md)

</details>

- **Audit teacher:** [teacher/outputs/full_audit/tournament_full.md](teacher/outputs/full_audit/tournament_full.md) *(untracked/local)*
- **Log chẩn đoán cũ:** `doc/diagnostics/` (**12 file `.log`**) và [reports/a5_0_forensic.log](reports/a5_0_forensic.log) *(untracked/local)*
- **Mã & run di sản:** `src/` (**11 file `.py`** gói `cir_research`), `runs/` (**17 file** `taper-mag-v4-*`), `submissions/cirr/` (**2 file `.json`**)

### 3. Tài liệu vận hành & kiểm định hạ tầng Workbench 16 model (trước 22/11/2026)

- **`workbench/docs/*.md` — 31 file** (kiến trúc, runbook, parity, workflow):

<details>
<summary>Xem đầy đủ 31 file trong workbench/docs/</summary>

- [AUTOMATED_DATA_PREPARATION.md](workbench/docs/AUTOMATED_DATA_PREPARATION.md)
- [AUTOMATION_RUNBOOK.md](workbench/docs/AUTOMATION_RUNBOOK.md)
- [AUTOPILOT_GUIDE.md](workbench/docs/AUTOPILOT_GUIDE.md)
- [AUXILIARY_ASSET_AUDIT.md](workbench/docs/AUXILIARY_ASSET_AUDIT.md)
- [CIRCUS_COMPOSITION_SPEC.md](workbench/docs/CIRCUS_COMPOSITION_SPEC.md)
- [COT_OURS2_AUDIT.md](workbench/docs/COT_OURS2_AUDIT.md)
- [ENGINEERING_FINAL_ACCEPTANCE.md](workbench/docs/ENGINEERING_FINAL_ACCEPTANCE.md)
- [FASHIONIQ_PROTOCOL_PARITY.md](workbench/docs/FASHIONIQ_PROTOCOL_PARITY.md)
- [FINAL_PC_READINESS.md](workbench/docs/FINAL_PC_READINESS.md)
- [FIRST_GPU_EXPERIMENT.md](workbench/docs/FIRST_GPU_EXPERIMENT.md)
- [LAPTOP_RELEASE_ACCEPTANCE.md](workbench/docs/LAPTOP_RELEASE_ACCEPTANCE.md)
- [LEGACY_CLEANUP_AUDIT.md](workbench/docs/LEGACY_CLEANUP_AUDIT.md)
- [LEGACY_REPRODUCTION_RUNBOOK.md](workbench/docs/LEGACY_REPRODUCTION_RUNBOOK.md)
- [LEGACY_SOURCE_AUDIT.md](workbench/docs/LEGACY_SOURCE_AUDIT.md)
- [MODEL_ENV_RECIPES.md](workbench/docs/MODEL_ENV_RECIPES.md)
- [MODEL_STATUS_SPEC.md](workbench/docs/MODEL_STATUS_SPEC.md)
- [PC_DOCKER_QUICKSTART.md](workbench/docs/PC_DOCKER_QUICKSTART.md)
- [PC_ONE_COMMAND_GUIDE.vi.md](workbench/docs/PC_ONE_COMMAND_GUIDE.vi.md)
- [PC_PILOT_HANDOFF.md](workbench/docs/PC_PILOT_HANDOFF.md)
- [PC_REPRODUCTION_HANDOFF.md](workbench/docs/PC_REPRODUCTION_HANDOFF.md)
- [PC_TRANSFER_CHECKLIST.md](workbench/docs/PC_TRANSFER_CHECKLIST.md)
- [PROTOCOL_AUDIT.md](workbench/docs/PROTOCOL_AUDIT.md)
- [READINESS_MATRIX.md](workbench/docs/READINESS_MATRIX.md)
- [RESEARCH_WORKFLOW.md](workbench/docs/RESEARCH_WORKFLOW.md)
- [RESULT_SCHEMA.md](workbench/docs/RESULT_SCHEMA.md)
- [SOURCE_COVERAGE_MANIFEST.md](workbench/docs/SOURCE_COVERAGE_MANIFEST.md)
- [SOURCE_TO_WORKBENCH_PARITY_MATRIX.md](workbench/docs/SOURCE_TO_WORKBENCH_PARITY_MATRIX.md)
- [SPRC_MANUAL_CHECKPOINTS.md](workbench/docs/SPRC_MANUAL_CHECKPOINTS.md)
- [UPSTREAM_AUDIT.md](workbench/docs/UPSTREAM_AUDIT.md)
- [UPSTREAM_DATA_PREPARATION_AUDIT.md](workbench/docs/UPSTREAM_DATA_PREPARATION_AUDIT.md)
- [UPSTREAM_SOURCE_AUDIT.md](workbench/docs/UPSTREAM_SOURCE_AUDIT.md)

</details>

- **`workbench/docs/audits/*.md` — 6 file**:
  - [PHASE2_CROSS_REVIEW.md](workbench/docs/audits/PHASE2_CROSS_REVIEW.md)
  - [PHASE2_DATA_CONTRACT.md](workbench/docs/audits/PHASE2_DATA_CONTRACT.md)
  - [PHASE2_SOURCES_A.md](workbench/docs/audits/PHASE2_SOURCES_A.md)
  - [PHASE2_SOURCES_B.md](workbench/docs/audits/PHASE2_SOURCES_B.md)
  - [PHASE2_SOURCES_C.md](workbench/docs/audits/PHASE2_SOURCES_C.md)
  - [PHASE2_SOURCES_D.md](workbench/docs/audits/PHASE2_SOURCES_D.md)

- **`workbench/docs/reviews/*.md` (ở gốc) — 26 file** (audit 16 model, comparability, release verdicts):

<details>
<summary>Xem đầy đủ 26 file ở gốc workbench/docs/reviews/</summary>

- [FINAL_16_MODEL_AUDIT_MATRIX.md](workbench/docs/reviews/FINAL_16_MODEL_AUDIT_MATRIX.md)
- [FINAL_16_MODEL_RECOVERY_PRIORITY.md](workbench/docs/reviews/FINAL_16_MODEL_RECOVERY_PRIORITY.md)
- [FINAL_16_MODEL_RECOVERY_STATUS.md](workbench/docs/reviews/FINAL_16_MODEL_RECOVERY_STATUS.md)
- [FINAL_16_MODEL_REPRODUCIBILITY_REASSESSMENT.md](workbench/docs/reviews/FINAL_16_MODEL_REPRODUCIBILITY_REASSESSMENT.md)
- [FINAL_ADVERSARIAL_REVIEW.md](workbench/docs/reviews/FINAL_ADVERSARIAL_REVIEW.md)
- [FINAL_CIR_SCIENTIFIC_COMPARABILITY.md](workbench/docs/reviews/FINAL_CIR_SCIENTIFIC_COMPARABILITY.md)
- [FINAL_DEFECT_LEDGER.md](workbench/docs/reviews/FINAL_DEFECT_LEDGER.md)
- [FINAL_DEPENDENCY_AND_ASSET_BLOCKERS.md](workbench/docs/reviews/FINAL_DEPENDENCY_AND_ASSET_BLOCKERS.md)
- [FINAL_FIRST_PARTY_SOURCE_COVERAGE.md](workbench/docs/reviews/FINAL_FIRST_PARTY_SOURCE_COVERAGE.md)
- [FINAL_PC_RELEASE_REPORT.vi.md](workbench/docs/reviews/FINAL_PC_RELEASE_REPORT.vi.md)
- [FINAL_PC_RELEASE_VERDICT.md](workbench/docs/reviews/FINAL_PC_RELEASE_VERDICT.md)
- [FINAL_RELEASE_REPORT.vi.md](workbench/docs/reviews/FINAL_RELEASE_REPORT.vi.md)
- [FINAL_REPRODUCIBILITY_AUDIT.md](workbench/docs/reviews/FINAL_REPRODUCIBILITY_AUDIT.md)
- [FINAL_RTX5070TI_COMPATIBILITY.md](workbench/docs/reviews/FINAL_RTX5070TI_COMPATIBILITY.md)
- [FINAL_STABILIZATION_REPORT.vi.md](workbench/docs/reviews/FINAL_STABILIZATION_REPORT.vi.md)
- [OPEN_BLOCKERS.md](workbench/docs/reviews/OPEN_BLOCKERS.md)
- [PAPER_REFERENCE_AUDIT.md](workbench/docs/reviews/PAPER_REFERENCE_AUDIT.md)
- [PC_RELEASE_READINESS.md](workbench/docs/reviews/PC_RELEASE_READINESS.md)
- [R16_ENCODER_KEY_COMPAT.md](workbench/docs/reviews/R16_ENCODER_KEY_COMPAT.md)
- [R18_COMPLETION_REPORT.vi.md](workbench/docs/reviews/R18_COMPLETION_REPORT.vi.md)
- [R19_COMPLETION_REPORT.vi.md](workbench/docs/reviews/R19_COMPLETION_REPORT.vi.md)
- [SHARED_CODE_AUDIT.md](workbench/docs/reviews/SHARED_CODE_AUDIT.md)
- [VENDORED_RECOVERY_16_MODEL_STATUS.md](workbench/docs/reviews/VENDORED_RECOVERY_16_MODEL_STATUS.md)
- [backend-gpu-requests.md](workbench/docs/reviews/backend-gpu-requests.md)
- [eval-runner-requests.md](workbench/docs/reviews/eval-runner-requests.md)
- [frontend-backend-requests.md](workbench/docs/reviews/frontend-backend-requests.md)

</details>

- **57 thư mục audit / parity / QA / throughput cũ hơn trong `workbench/docs/reviews/` (07–20/11/2026):** tổng **8,877 file** (**405 file `.md`**, cùng screenshot QA, log, JSON và `6,003` ảnh đen kiểm thử trong `20261108T-throughput/.encoder_work/`):

<details>
<summary>Xem danh sách đầy đủ cả 57 thư mục audit trước 22/11/2026</summary>

| Thư mục (`workbench/docs/reviews/...`) | Tổng số file | Số file `.md` | Git tracked |
|---|---:|---:|---:|
| `20261107T230700+0700/` | 6 | 0 | 6 |
| `20261107T234628+0700/` | 13 | 0 | 13 |
| `20261108T-DUMMY/` | 0 | 0 | 0 |
| `20261108T-throughput/` | 6,071 | 3 | 65 (6006 untracked) |
| `20261108T015603+0700/` | 214 | 5 | 214 |
| `20261108T042920Z-baseline/` | 39 | 1 | 39 |
| `20261108T042931Z/` | 37 | 3 | 37 |
| `20261108T082857-audit-pipeline/` | 40 | 6 | 40 |
| `20261108T113110-envs/` | 44 | 2 | 44 |
| `20261108T113348+0700-native-scope/` | 8 | 1 | 8 |
| `20261108T113610-eval/` | 10 | 5 | 10 |
| `20261108T114545+0700-limn/` | 4 | 3 | 4 |
| `20261108T114646+0700-ckpt-mapping/` | 45 | 1 | 45 |
| `20261108T115509+0700-backend/` | 39 | 1 | 39 |
| `20261108T115856-qa/` | 100 | 2 | 100 |
| `20261108T120100+0700-tests/` | 48 | 2 | 48 |
| `20261108T120416-runs/` | 17 | 1 | 17 |
| `20261108T140435+0700-native-runs/` | 1 | 1 | 1 |
| `20261108T152852-audit-inventory/` | 5 | 2 | 5 |
| `20261108T153045-audit-equivalence/` | 18 | 3 | 18 |
| `20261108T155252-protocol-audit/` | 14 | 3 | 14 |
| `20261108T155805-audit-fixes/` | 10 | 3 | 10 |
| `20261108T173736+0700/` | 3 | 3 | 3 |
| `20261108T180000+0700-limn-scope/` | 4 | 1 | 4 |
| `20261108T203358+0700-sweep/` | 0 | 0 | 0 |
| `20261108T212500+0700-sweep/` | 2 | 1 | 2 |
| `20261108T225338+0700-sweep/` | 1 | 0 | 1 |
| `20261108T231500+0700-harness/` | 1 | 1 | 1 |
| `20261109-clean-rerun/` | 63 | 8 | 63 |
| `20261109-facts/` | 15 | 1 | 15 |
| `20261109-lane-a-evaluator/` | 2 | 2 | 2 |
| `20261109-native15-composition-limn/` | 302 | 11 | 295 (7 untracked) |
| `20261109T003209+0700-final/` | 1 | 1 | 1 |
| `20261109T012857+0700-sweep-final/` | 13 | 2 | 13 |
| `20261110-e2e-repair/` | 191 | 16 | 191 |
| `20261111-master-audit/` | 436 | 61 | 435 (1 untracked) |
| `20261112-parity-repair/` | 184 | 16 | 178 (6 untracked) |
| `20261113-final-acceptance/` | 169 | 21 | 169 |
| `20261117-fix-all/` | 402 | 20 | 400 (2 untracked) |
| `20261120-tme-native-preflight/` | 15 | 0 | 0 (15 untracked) |
| `a37/` | 4 | 3 | 4 |
| `a38/` | 21 | 13 | 21 |
| `a39/` | 11 | 7 | 11 |
| `a40/` | 13 | 9 | 13 |
| `checkpoint_selection/` | 87 | 6 | 87 |
| `final_audit/` | 22 | 22 | 22 |
| `final_hardening/` | 9 | 9 | 9 |
| `final_model_audit/` | 24 | 24 | 24 |
| `final_pc_audit/` | 39 | 39 | 39 |
| `model_reassessment/` | 16 | 16 | 16 |
| `models/` | 16 | 16 | 16 |
| `r10/` | 6 | 6 | 6 |
| `r11/` | 1 | 1 | 1 |
| `r12/` | 1 | 1 | 1 |
| `r13/` | 1 | 1 | 1 |
| `r8/` | 9 | 9 | 9 |
| `r9/` | 10 | 10 | 10 |

</details>
