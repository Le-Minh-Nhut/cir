# Nhật Ký Thực Thi & Tách Kế Hoạch Khỏi Thực Tế (`EXECUTION_LOG_V3`)

> **Nguyên tắc Mục 15 #5:** Tách rạch ròi giữa **kế hoạch ([REPAIR_PLAN_V3.md](REPAIR_PLAN_V3.md))**, **thực thi thực tế** (đọc 100% từ `` `workbench/artifacts/probe_runs/20261201_repair_v3/execution_log_v3.jsonl` `` với chữ ký SHA-256 đầy đủ trong [run_manifest_v3.json](run_manifest_v3.json)), và **các nhánh hoãn (`deferred_out_of_scope`)** ở [V2_TO_V3_DELTA.md](V2_TO_V3_DELTA.md).
> - **`HEAD` thực thi:** `8623c2977d629c16280ba756d8d91a1de37d1212` trên nhánh `research/cir-failure-workbench` | **Tổng thời gian log các stage trong `execution_log_v3.jsonl`:** `16729.91s` (`278.83` phút).

## 1. Các Stage & Command Thực Chạy (Đọc Trực Tiếp Từ `execution_log_v3.jsonl`)

| # | Timestamp UTC | Stage | Thời lượng | Command thực tế (`run_cir_repair_v3.py`) | Exit | Số output có SHA-256 |
|---:|---|---|---:|---|---:|---:|
| 1 | `2026-12-01T18:47:26Z` | `run_tests` | 5.65s | `` `workbench/scripts/run_cir_repair_v3.py --stage run_tests,build_blind_pack` `` | 0 | 0 *(+2 superseded)* |
| 2 | `2026-12-01T18:47:33Z` | `build_blind_pack` | 7.05s | `` `workbench/scripts/run_cir_repair_v3.py --stage run_tests,build_blind_pack` `` | 0 | 4 |
| 3 | `2026-12-01T19:08:30Z` | `v03_mechanism_and_holdout` | 815.97s | `` `workbench/scripts/run_cir_repair_v3.py --stage v03_mechanism_and_holdout` `` | 0 | 12 |
| 4 | `2026-12-01T19:27:09Z` | `e05_minimal_shortlist` | 1107.33s | `` `workbench/scripts/run_cir_repair_v3.py --stage e05_minimal_shortlist` `` | 0 | 8 |
| 5 | `2026-12-01T21:11:19Z` | `locked_candidate_banks` | 6235.81s | `` `workbench/scripts/run_cir_repair_v3.py --stage locked_candidate_banks` `` | 0 | 147 |
| 6 | `2026-12-01T23:11:20Z` | `v07_gme_pinpoint_full` | 7188.70s | `` `workbench/scripts/run_cir_repair_v3.py --stage v07_gme_pinpoint_full` `` | 0 | 10 |
| 7 | `2026-12-01T23:32:42Z` | `e04_fdr_recompute` | 1272.02s | `` `workbench/scripts/run_cir_repair_v3.py --stage e04_fdr_recompute,recompute_core_v3` `` | 0 | 3 |
| 8 | `2026-12-01T23:32:52Z` | `recompute_core_v3` | 9.54s | `` `workbench/scripts/run_cir_repair_v3.py --stage e04_fdr_recompute,recompute_core_v3` `` | 0 | 0 *(+7 superseded)* |
| 9 | `2026-12-01T23:33:17Z` | `verify` | 7.20s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 2 |
| 10 | `2026-12-01T23:33:28Z` | `recompute_only` | 0.15s | `` `workbench/scripts/run_cir_repair_v3.py --stage recompute_only` `` | 0 | 2 |
| 11 | `2026-12-02T00:16:13Z` | `verify` | 6.91s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 12 | `2026-12-02T00:16:25Z` | `verify` | 6.89s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 13 | `2026-12-02T00:42:12Z` | `recompute_core_v3` | 9.46s | `` `workbench/scripts/run_cir_repair_v3.py --stage recompute_core_v3 --force` `` | 0 | 7 |
| 14 | `2026-12-02T00:42:23Z` | `build_report` | 0.72s | `` `workbench/scripts/run_cir_repair_v3.py --stage build_report` `` | 0 | 0 |
| 15 | `2026-12-02T00:42:36Z` | `verify` | 6.92s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 16 | `2026-12-02T00:42:53Z` | `verify` | 6.91s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 17 | `2026-12-02T00:45:52Z` | `run_tests` | 5.87s | `` `workbench/scripts/run_cir_repair_v3.py --stage run_tests --force` `` | 0 | 2 |
| 18 | `2026-12-02T00:45:52Z` | `build_report` | 0.72s | `` `workbench/scripts/run_cir_repair_v3.py --stage build_report` `` | 0 | 0 |
| 19 | `2026-12-02T00:46:00Z` | `verify` | 6.99s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 20 | `2026-12-02T04:53:48Z` | `build_report` | 0.80s | `` `workbench/scripts/run_cir_repair_v3.py --stage build_report` `` | 0 | 0 |
| 21 | `2026-12-02T04:54:01Z` | `verify` | 6.85s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 22 | `2026-12-02T04:54:08Z` | `verify` | 6.88s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 23 | `2026-12-02T04:54:53Z` | `build_report` | 0.80s | `` `workbench/scripts/run_cir_repair_v3.py --stage build_report` `` | 0 | 0 |
| 24 | `2026-12-02T04:55:00Z` | `verify` | 6.85s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |
| 25 | `2026-12-02T04:55:07Z` | `verify` | 6.93s | `` `workbench/scripts/run_cir_repair_v3.py --stage verify` `` | 0 | 1 |

*(Ghi chú trình tự tạo báo cáo: sau khi hoàn tất `11` stage chính (`25` lượt chạy log trong `execution_log_v3.jsonl`) và xác nhận `verify_v3_report.json` sạch 0 lỗi, `report_v3.py` được chạy qua `workbench/envs/ctl312h/bin/python -m workbench.probes_v3.report_v3` hoặc `run_cir_repair_v3.py --stage build_report`, rồi chạy lại `run_cir_repair_v3.py --stage verify` hai lần liên tiếp để lưu snapshot bất biến `verification/verify_v3_report_<UTC>.json` & xác minh toàn vẹn idempotent trên toàn bộ 14 file deliverable của `report_v3.py` [9 `.md` + 5 JSON/CSV] và tổng 12 tài liệu Markdown trong thư mục v3.)*

## 2. Phân Biệt Kế Hoạch vs Thực Tế vs Hoãn (`Plan vs Executed vs Deferred`)

- **Trong phạm vi thực thi & đã hoàn tất 100%:** `run_tests` (22/22 live), `build_blind_pack` (822 items, 0 leaks), `v03_mechanism_and_holdout` (3 models x 2 cohorts), `e05_minimal_shortlist` (K=50 trên 3 EDIR models), `locked_candidate_banks` (49 bank files), `v07_gme_pinpoint_full` (`corpus_full 109,598`), `e04_fdr_recompute` (`B=999` + `B=99`), `recompute_core_v3`, `verify`, `recompute_only` (`gpu_calls=0`). *(Tổng 25 lượt chạy log trong `execution_log_v3.jsonl`.)*
- **Chạy mã nguồn qua orchestrator:** [run_cir_repair_v3.py](../../../scripts/run_cir_repair_v3.py) gọi đúng môi trường `gme_v2` cho `v07_gme_pinpoint_full` (1 GPU tuần tự) và `ctl312h` cho toàn bộ các stage còn lại (`<=8` CPU workers, `OMP=1`).
- **Hoãn (`deferred_out_of_scope`, 0 GPU chạy mới):** 8 nhánh theo bảng tại [V2_TO_V3_DELTA.md](V2_TO_V3_DELTA.md).
- **Đang chờ người chấm (`awaiting_human`, chưa chạy V05 retrain):** `E08_V04 (248)`, `V05 (200)`, `E18_V08 (181)`, `E15 (120)`, `E09_F26 (88)` -> xem hướng dẫn chạy `import-labels -> recompute_only` ở [BLIND_LABELING_HANDOFF_V3.md](BLIND_LABELING_HANDOFF_V3.md).

## 3. Sổ Loại Trừ & Khuyết Dữ Liệu (`Exclusion Ledger`)

| Phạm vi | Đối tượng loại / gắn cờ | Lý do kỹ thuật & xử lý mẫu số |
|---|---|---|
| `registry_models` | `pair` | Không có checkpoint EDIR/PinPoint/FIQ hợp lệ trong workbench (kế thừa v2). |
| `registry_models` | `combiner_rn50x4_noft` | Ablation frozen-CLIP chỉ có trên FIQ, loại khỏi panel 16 models. |
| `fiq_e13_and_e06_f03` | `limn, clvcnet` | Per-category 3 checkpoints (không có unified space), unsupported cho cross-category E13 & dual-trap F03. |
| `v03_hooks_and_tok32` | `clip4cir` | Kiến trúc single-vector không có Q-Former (`unsupported`). |
| `e09_f26_pinpoint` | `8/88 Context Fit -> Home Decor (query_00626..659)` | Câu lệnh yêu cầu rõ đổi sang Home Decor/gối/đèn; gắn cờ loại khỏi claim lỗi bảo toàn thời trang. |
| `e09_f26_pinpoint` | `68/88 neg[0] l1_interest mismatches/unlabeled` | 55 unlabeled + 13 khác category; giữ ở proxy awaiting_human. |
| `e13_clip_gal_top1` | `424/1337 zero-positive pools` | Giữ đầy đủ trong mẫu số unconditional AP=0; báo song song conditional trên 913/1337 query giữ >=1 pos. |
| `e05_shortlist_k50` | `11/3/8 EDIR misses & 189 GME PP misses` | KHÔNG chèn positive vào shortlist và KHÔNG loại shortlist miss khỏi mẫu số. |
| `deferred_out_of_scope` | `8 deferred execution branches` | Xem bảng deferred trong V2_TO_V3_DELTA.md (`E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK`, v.v.). |
| `semantic_labels` | `822 blind pack items & V05 clean retrain` | Giữ `awaiting_human` tới khi nhập nhãn 2 người chấm + trọng tài. |

## 4. Danh Sách Full SHA-256 Digest Các Artifact Chính v3

| Artifact (`workbench/artifacts/...`) | Kích thước (bytes) | Full SHA-256 (`64 hex`) |
|---|---:|---|
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/manifest_blind.json` `` | 436 | `b37282a70e323d43e69432fdfc5f75ad96efcfd430c6f1326aa5ea8397570460` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/e04_fdr/e04_fdr_v3.json` `` | 438,364 | `bf80ab9a17e58d90da57064e0c8c8a1e247527808baf5ffa975b1867e889bc62` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json` `` | 88,349 | `ceb5c7e55bdfca68e94a4123390d37e3690c84b18c19da5372d7315bc66b5597` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/e08_fiq_4state_stratified_split.json` `` | 8,523 | `cbce6cf7bb66e7229f51b19a878a8a1391a9a2ed8a7426b2607aba525bb4ddbb` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/locked_candidate_banks_summary.json` `` | 35,115 | `a04acc581c92f6894088538f023f5903b3c959c7f7d89baa85be23d37b51f425` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/manifest/test_v3_results.json` `` | 17,754 | `d7f0d1d0c06bf87762f91249903f51c5ea420ce6fbc6b4ef8e26f8162cab0615` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json` `` | 1,330,513 | `ff62cb29b136f3d3b7b9f51bd8bf5be8b0b4eae2b343134ff89ad197d7f515e9` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e05_independent_recompute.json` `` | 465,857 | `302f51d22b3e92818853025235ef9734c233550652db4662e4eb77b862bd72ca` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json` `` | 302,982 | `c2e7a9a34ab2b536cb1657b4c3c4f1be3339f2dac3763c0395a066b2e3ea4334` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e13_reanalysis.json` `` | 24,432 | `e94a6bf4c9e81717c6eb242675d5ab863b4b6c836dc25f0b66d90fc3f0ae62f0` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e16_readonly_audit.json` `` | 49,878 | `6773d6a18b5060418856c77fa36529583132e034c3458b5f7ff7741efafa8e09` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/recompute_core_v3_summary.json` `` | 2,093 | `f61f55cf7b16ade46f66c50514f8559414103f7193ae93ffe7088c465423965f` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json` `` | 272,380 | `360180079be012f56d07a1decf2eb36d600ca4309ee8d6f9a970f054c0ab7c83` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute_only_v3.json` `` | 12,357 | `ca3cbfdcbbbc3fdd51a8f26cf2c2e6a2baa67ce080b81064ec280319cadd28be` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/edir_v03_holdout_manifest.json` `` | 126,502 | `3df9ec501d78f06e9976cb220464fd10319e5b00aaaf1ad92bad28a4adbdd5ff` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_mechanism_and_holdout_summary.json` `` | 719,073 | `dda4b0bc65b4186c17a93cfb891f4f34848bcb69f2b4e4d0fbb7f41cd9390c6d` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/embedding_cache_manifest.json` `` | 2,223 | `3c6eadea441127505cfda437a54e35f6dc82749b6fdee213aa29a2cf530bcc11` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/pinpoint_corpus_test_parity.json` `` | 5,109 | `ef40b028d1ad311f1e5d393939a3d9418f7d3c781d8b23741c8bd4a836d2123f` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50.json` `` | 37,946 | `dbac04afb2d7268eb620ce35f0a6164cbd6b01210dad8a36948a83c8b4e8e328` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json` `` | 87,948 | `d097996c26d241264e27544f7b1ec576e0e26469ccf85b6a9c311b24d2611eea` |
| `` `workbench/artifacts/probe_runs/20261201_repair_v3/verification/import_recompute_selftest_v3.json` `` | 353 | `8bd100209daf0ad1c7b7707b37105e14ac1f2e6b107749a61922a9ac360674f8` |