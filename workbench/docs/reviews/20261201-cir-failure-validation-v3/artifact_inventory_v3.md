# Kiểm Kê Artifact Thực Tế & Ma Trận Hành Động Tối Thiểu (`artifact_inventory_v3`)

> [!IMPORTANT]
> **Phạm vi & phiên bản:**
> - **`run_id`:** `20261201_repair_v3` | **`protocol_version`:** `v3.0` | **Nhánh:** `research/cir-failure-workbench` | **HEAD:** `41394d8f96431fac84a7f9814826fbec254196d8`
> - **Bản máy đọc được đầy đủ (`790` ô):** [artifact_inventory_v3.json](artifact_inventory_v3.json)
> - **Tổng hợp trực tiếp trên disk tại `` `workbench/artifacts/probe_runs/20261129_rerun_v2/` ``:** **`1,253` tệp**, **`1,100,341,267` bytes** (`1,100.34 MB` thập phân / `1,049.37 MiB` nhị phân), **`0` tệp `.pt` / `.pth` / `.ckpt`** dưới `workbench/artifacts/probe_runs/`.
> - **Checkpoint nền & Generalist:** **`58/58` checkpoint nền** dưới `` `workbench/artifacts/benchmark_runs/` `` & `` `workbench/artifacts/checkpoint_selection/` `` tồn tại đầy đủ trên disk và đã xác minh cả `fast_fingerprint_2mib_sha256` khớp [run_manifest_v2.json](../20261129-cir-rerun-v2/run_manifest_v2.json) lẫn **`full_sha256`**. Snapshot local `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct @ 9cfa6413f704a7c1cf5064d240748e10c876b286` (`16` tệp, `8.85 GB`) sẵn sàng dưới HF cache, nhưng **chưa** có embedding cache `.npy`/`.npz` trên disk.

---

## 1. Phân Bố Thư Mục Trên Disk (`20261129_rerun_v2/`)

| Thư mục con | Số tệp | Dung lượng (`MB` thập phân / `MiB`) | Định dạng & Nội dung chính | Mức chi tiết lưu trữ |
|---|---:|---:|---|---|
| `` `models/` `` | 840 | `784.36 MB` (`748.02 MiB`) | `.json` (`636`), `.jsonl` (`48` E05 per-query), `.npz` (`156` E04 reps) across `edir` (`336`), `fashioniq` (`312`), `pinpoint` (`192`) | E05 có JSONL per-query (`1003`/`450`/`1337`); E08 có `records` boolean/pick (`139`/`88`); E04 lưu `.npz` train/dev/test; **còn lại là summary JSON** |
| `` `arbiter_clip/` `` | 26 | `277.07 MB` (`264.24 MiB`) | `.json` (`15`), `.npy` (`11`): `edir/corpus_emb.npy` `(28645,768)`, `fiq/corpus_emb.npy` `(15415,768)`, `pp/corpus_emb.npy` `(109598,768)` (`fp16`) | Embeddings & ID map CLIP phục vụ caliper matching / proxy kiểm định |
| `` `e18_v2_blind_audit/` `` | 186 | `19.54 MB` (`18.63 MiB`) | `blind_release/` (`181` `AUD-*.jpg`, `README_ANNOTATOR.md`, `rating_sheet_template.csv`) + `sealed_admin/` (`unblind_key.json`, `v08_status.json`, `self_test_audit.json`) | `0/184` rò rỉ nhãn; `status = awaiting_human` (`0` phiếu người chấm thật) |
| `` `manifest/` `` | 4 | `15.28 MB` (`14.58 MiB`) | `cohorts_v2.json` (`14.96 MB`), `reuse_manifest_v2.json`, `run_manifest_v2.json`, `unit_test_results.json` (`15/15` pre-saved) | Cohort, manifest & pre-saved test JSON |
| `` `v06_training/` `` | 121 | `1.82 MB` (`1.74 MiB`) | `edir/` (`63` JSON: `3×7×3`), `pinpoint_e02/` (`36` JSON: `3×4×3`), `e16/` (`18` run JSON + `3` `e16_multibatch_grad_ci.json`), `v06_edir_caliper_match.json` | **`0` tệp `.pt`** (`63` `best_dev_ckpt` đều không tồn tại); E16 thiếu batch query IDs & chỉ có `corpus_test` |
| `` `aggregated/` `` | 2 | `0.92 MB` (`0.88 MiB`) | `e04_probes_v2.json` (`916.7 KB`, `212` tests + `bh_fdr_table`), `verify_v2_report.json` | Bảng tổng hợp E04 (không lưu per-query probe preds) & report kiểm tra v2 |
| `` `v1_reanalysis/` `` | 4 | `0.54 MB` (`0.51 MiB`) | `v1_e05_reanalysis.json`, `v1_e08_reanalysis.json`, `v1_e16_fairness_reanalysis.json`, `v1_e17_history_reanalysis.json` | Tái phân tích artifact v1 (E05, E08 ANY/ALL, E16 fairness, E17 16-model history) |
| `` `v05_compositional/` `` | 2 | `0.31 MB` (`0.30 MiB`) | `v05_clip4cir.json`, `v05_conesep.json` | Summary & `by_seed`; **`per_episode_exact_11` đã bị `.pop()`**; `0` head weights / `init_hash` |
| `` `v07_gme_generalist/` `` | 6 | `0.31 MB` (`0.29 MiB`) | `DONE.json`, `smoke_check.json`, `v07_gme_edir.json`, `v07_gme_edir_e05_per_query.jsonl`, `v07_gme_fashioniq.json`, `v07_gme_pinpoint.json` | PinPoint mới chạy `corpus_test (8,609)`; **chưa** chạy `corpus_full (109,598)`; `0` gallery `.npy` cache |
| `` `logs/` `` | 62 | `0.19 MB` (`0.18 MiB`) | `61` `.log` + `invocations.jsonl` (`17` CLI invocations) | Nhật ký thực thi pipeline v2 |
| **Tổng cộng** | **1,253** | **`1,100.34 MB` (`1,049.37 MiB`)** | **`0` `.pt/.pth/.ckpt`** | Toàn bộ artifact v2 chỉ đọc được dưới cấp summary ở phần lớn suite ngoài E05/E08/E04 |

### Full SHA-256 Digest của các Artifact v2 Trọng Yếu
- `` `manifest/run_manifest_v2.json` `` (`32,368 B`): `39e322b73b912883f3ea503d5c704fe61c42f07aeab60afd24967395aec3ba14`
- `` `manifest/cohorts_v2.json` `` (`14,960,547 B`): `c35c151caeb370d58470c756d36edd18fa6df5c2f52e23ae576fce3b3bc71e0`
- `` `manifest/reuse_manifest_v2.json` `` (`280,331 B`): `a87bbb4d77e8d0abe20c4003a7ca7d6b1033acba5b11a19cc4f22eeb7e575207`
- `` `manifest/unit_test_results.json` `` (`10,587 B`): `5e3c2b605d921082f63047f5c7d44da7ad752fd4a8545ff2be6affebccbc09a9`
- `` `aggregated/e04_probes_v2.json` `` (`916,678 B`): `30d8d6d0d46ce0bde1d20669a178836b40edc57793601a2b1c6d01b3e7229456`
- `` `v07_gme_generalist/DONE.json` `` (`628 B`): `a194566aa8ec7f62c9cb2491f20d9a9654fead4c29bef0ae9c94d82836db45dc`
- `` `v07_gme_generalist/v07_gme_edir.json` `` (`12,495 B`): `43873492ec75185510f84d3dda994613854daddfd94253c91468c71cf27f50ed`
- `` `v07_gme_generalist/v07_gme_edir_e05_per_query.jsonl` `` (`282,019 B`): `8e5e5dd47cd67d126e61efeee07bbf0697196ba2b303484923884017bbc0a19f`
- `` `v07_gme_generalist/v07_gme_fashioniq.json` `` (`8,243 B`): `3dc18f376b95f1824460176abaf11e3d46e6cab213a927b0751e0c7db0a80529`
- `` `v07_gme_generalist/v07_gme_pinpoint.json` `` (`4,019 B`): `cd75cf4b30482f4eb3f9ad7687e4ac7e73c1e37dec9f8e79b3a31567e6ca165b`
- `` `v05_compositional/v05_clip4cir.json` `` (`156,059 B`): `b57fd333de38a3fb4d317dcdfe3ca61e892a1a0e5e2e7ecbd64ac60c3f1c1a12`
- `` `v05_compositional/v05_conesep.json` `` (`156,407 B`): `3fd6c97216d23e684712d08cdc0e108a7bcf3779a5b71cfb9c9acc9be08563e7`
- `` `v06_training/v06_edir_caliper_match.json` `` (`1,376,028 B`): `946f105e8f0cac6fec631c01410de4483abb218b234c4bc2af88b4441f82ce85`
- `` `e18_v2_blind_audit/sealed_admin/v08_status.json` `` (`1,231 B`): `41b33cfe1f1bc1f96a633d3d25afff78d68a69b8d8aac89c0268ba3ca678de37`
- `` `e18_v2_blind_audit/sealed_admin/unblind_key.json` `` (`152,093 B`): `2054372e7a8acac529ad1815e2f906f20560283143f95858cffd5325d3c3bbd3`
- `` `e18_v2_blind_audit/blind_release/rating_sheet_template.csv` `` (`9,628 B`): `5ff6ec133a472c7cedeac1b7f8968be3f08d02ab71453faa608d4ffef9847513`

---

## 2. Phân Bố `790` Ô Kiểm Kê Theo `minimum_action` & Suite (`E01–E18`, `V01–V08`)

### 2.1. Tổng hợp `minimum_action` trên `790` ô

| `minimum_action` | Số ô | Ý nghĩa & Job v3 phụ trách |
|---|---:|---|
| `reuse` | **418** | Giữ trực tiếp kết quả hợp lệ từ v2 (`E01` `47`, `E03` `144`, `E06` `16`, `E07` `48`, `E09 FIQ` `16`, `E10 EDIR` `16`, `E11` `16`, `E12` `48`, `E14` `48`, `E15 PP` `16`, `V07 GME FIQ` `1`, `V07 GME PP corpus_test` `1`, `E16 Fairness` `1`) |
| `reaggregate` | **255** | Tái tính / sửa thống kê / sửa định nghĩa trên raw records hoặc JSON sẵn có không cần GPU: `E04` `32` (**Job 4**), `E05` `45` (**Job 5**), `E13` `30` (**Job 5**), `V03` v2 `16` (**Job 5**), `V07 GME EDIR` `1` (**Job 5**), `V05` cũ `10` (**Job 5**), `V06 EDIR` `63` (**Job 5**), `V06 PP E02` `36` (**Job 5**), `E16` đọc-chỉ `21` (**Job 5**), `E17` history `1` (**Job 5**) |
| `forward_missing` | **55** | Chạy GPU tối thiểu trong phạm vi chốt: `V07 GME PP corpus_full` `1` (**Job 1**), `V03` `3` đại diện × 2 tập (**Job 2**), `E05` `3` đại diện EDIR K=50 (**Job 3a**), `E08 EDIR/FIQ` float scores `32` (**Job 3b**), `E09/F26 PP` float scores `16` (**Job 3b**) |
| `relabel_then_reaggregate` | **32** | `E15 EDIR` `16` + `E15 FIQ` `16`: negative CLIP `hard_other` / caption-regex đưa vào gói chấm người thống nhất (**Job 6**) và re-scope 2 heuristic detectors (**Job 5**) |
| `awaiting_human` | **19** | `E10 FIQ` (`F21` SKU verify `16`), `V05` retrain split/loss sạch (`2`), `E18/V08` gói chấm mù thống nhất (`1`) |
| `deferred_out_of_scope` | **8** | **ZERO thực thi trong đợt v3:** `E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK` (kể cả `48.4%` / K-sweep / latency / khôi phục V06 ckpt), `E13_ROUTER_TRAINING`, `E14_NEW_SWEEPS`, `E10_E11_SWEEPS`, `V04_LEARNED_HEAD_RACE`, `V07_MODEL_PROMPT_ZOO`, `V06_HISTORICAL_MATRIX_COMPLETION` |
| `unsupported` | **3** | `E01 dcnet EDIR` (`7-expert log-softmax` không có hình học tangent cosine), `E13 FIQ limn/clvcnet` (checkpoint tách 3 category không chạy routing thống nhất) |
| `retrain_affected` | **0** | Không có job retrain nào chạy tự động trong đợt này (`V05` giữ `awaiting_human` per Mục 3.2 L142; `E16`/`V06` không mở retrain mới) |
| `blocked_missing_artifact` | **0** | Lưu ý ở cấp **sub-endpoint**: `f26_preservation_audit` trên 36 file `V06 PP E02` bị chặn tái chấm trực tiếp do `0` `.pt` và `0` candidate scores (nhưng phần retrieval/RefCopy của 36 ô này hợp lệ ở `reaggregate`, và không retrain V06 PP) |

### 2.2. Đối chiếu theo từng Suite (`E01–E18`, `V01–V08`, `V06`, `E16`, `V05`, `V07`)

| Suite | Tập dữ liệu × Phạm vi cấu hình | Protocol & Lưu ý đặc thù | Trạng thái artifact thực tế | `minimum_action` chính |
|---|---|---|---|---|
| **E01** | `edir, fiq, pp` × 16 | `100%` positives (`pos_ids[:10]` đã sửa); `dcnet` EDIR `proxy_ranks_only` | `48` `e01_v2.json` | `reuse` (`47`), `unsupported` (`1`) |
| **E02/V06/E17** | `edir` (`3×7×3=63`), `pp` (`3×4×3=36`) | EDIR trên caliper `N=322/3500`; PP tách `corpus_test (8,609)` & `corpus_full (109,598)`; **tất cả `V06` dùng fixed base init** | `99` JSON + `v06_edir_caliper_match.json`; **`0` `.pt`**, `0` F26 candidate scores | `reaggregate` (`99`) · mở rộng ma trận: `deferred_out_of_scope` |
| **E03** | `edir, fiq, pp` × 16 × 3 seeds | Prefix nesting `48/48` verified + Null A + OOS Null B | `48` `e03_v2.json` (`144` ô) | `reuse` (`144`) |
| **E04 / V01** | `edir` (7 tasks+F09) & `fiq` (5 attrs) × 16 | `limn/clvcnet` FIQ dùng `3` split `.npz` theo category | `156` `.npz` (`751.5 MB`) + `e04_probes_v2.json` (`212` tests) | `reaggregate` (`32`, **Job 4**) |
| **E05** | `edir, fiq, pp` × 16 (+ `V07 GME`) | FIQ `ref_excl` (`600` + `450` verified neg); PP `109,598`; `mtst_ptha` FIQ = `CIRR-transfer` | `48` `e05_v2.json` + `48` `e05_v2_per_query.jsonl`; thiếu top-50 shortlist IDs/parity | `reaggregate` (`45`, **Job 5**), `forward_missing` (`3` EDIR reps K=50, **Job 3a**) |
| **E06** | `fiq` × 16 | Disjoint 1-step ladder + F20 + F03 (`limn/clvcnet` skip F03) | `16` `e06_v2.json` | `reuse` (`16`) |
| **E07 / V01** | `edir, fiq, pp` × 16 | EDIR `n=97`, FIQ `n=272` (collar fixed), PP `n=53` neg queries | `48` `e07_v01_v2.json` | `reuse` (`48`) |
| **E08 / V04** | `edir` (`75+139`), `fiq` (`88+3`) × 16 | `limn/clvcnet` FIQ theo category; cần `atomic_scores`/`joint_scores` | `32` `e08_v04_v2.json` (`records` chỉ lưu boolean/pick, **`0` floats**) | `forward_missing` (`32`, **Job 3b**); truth tables: `awaiting_human` (**Job 6**) |
| **E09 / V02** | `fiq` (`32`), `pp F26` (`88`) × 16 | FIQ shared neutral ref; PP `e09_f26_v2` thiếu nhãn preserve & float scores | `32` `e09_v02_v2.json` | `reuse` (`16` FIQ), `forward_missing` (`16` PP F26 scores, **Job 3b**) |
| **E10** | `edir F24` (`45`), `fiq F21/F22` (`75/120`) × 16 | `F21` dùng CLIP proxy chờ E18 xác minh SKU | `32` `e10_v2.json` | `reuse` (`16` EDIR), `awaiting_human` (`16` FIQ F21) |
| **E11** | `edir` (`157` 5 tags) × 16 | `13/16` verify `[3,336,336]`; `clip4cir/encoder/dcnet` fixed-grid | `16` `e11_v2.json` | `reuse` (`16`) |
| **E12** | `edir, fiq, pp` × 16 | PP `266` official paraphrase + `120` rewrites + v1 F13 reuse | `48` `e12_v2.json` + v1 `e12_language_pinpoint.json` | `reuse` (`48`) |
| **E13** | `fiq` (`14` unified), `pp` (`16`) | `limn/clvcnet` FIQ `unsupported`; tách 3 contrasts | `30` `e13_v2.json` (scalar only) | `reaggregate` (`30`, **Job 5**), `unsupported` (`2`) |
| **E14** | `edir, fiq, pp` × 16 | Non-transductive (`fiq` tagged `transductive_val_gallery`) | `48` `e14_v2.json` | `reuse` (`48`) · sweep mới: `deferred_out_of_scope` |
| **E15** | `edir (6), fiq (12), pp (16)` × 16 | **PP 100% official GT qrels**; EDIR `hard_other` & FIQ regex chưa chấm | `48` `e15_v2.json` | `reuse` (`16` PP), `relabel_then_reaggregate` (`32` EDIR/FIQ) |
| **E16** | `pp` (`3×2×3` + `3` grad CI + `16` fairness) | **READ-ONLY AUDIT ONLY** trên `corpus_test (8,609)`; `Vehicles`/`Animals` wraparound | `21` JSON + `v1_e16_fairness_reanalysis.json` (`0` `.pt`, `0` batch IDs) | `reaggregate` (`21`), `reuse` (`1`) · **mọi job E16 mới: `deferred_out_of_scope`** |
| **E17** | `edir, pp` × 16 history logs | Proxy `R@10>=0.90` đổi tên thành `epoch_1_val_r10_ge_090_proxy` | `v1_e17_history_reanalysis.json` (`0` ep1 `benchmark_runs` ckpts) | `reaggregate` (`1`, **Job 5**) |
| **E18 / V08** | `edir, fiq, pp` (181 → gói mù thống nhất) | `0/184` rò rỉ; mở rộng thêm `E08, E09/F26, V05, E15` | `181` JPG + `unblind_key.json` (`0` ratings) | `awaiting_human` (`1`, **Job 6** tạo pack & CLI) |
| **V03** | `edir test_v03 (120)` + `holdout (120)` | v2 `16` model = `diagnostic_enriched_reanalysis`; v3 `3` reps = mechanism + holdout | `16` `v03_causal_v2.json` (summary only) | `reaggregate` (`16`, **Job 5**), `forward_missing` (`3` reps, **Job 2**) |
| **V05** | `fiq` (`clip4cir, conesep` × ZS + 3 seeds) | Latin square cũ gộp trục & `38` synonym leaks; retrain sạch chờ nhãn người | `2` JSON (`per_episode_exact_11` bị pop, `0` weights) | `reaggregate` (`10`, **Job 5**), `awaiting_human` (`2` retrain, **Job 6**) |
| **V07** | `GME-Qwen2-VL-2B` (`9cfa6413f704`) | EDIR `28,645`, FIQ `15,415`, PP `corpus_test (8,609)` vs **`corpus_full (109,598)`** | `4` JSON + `v07_gme_edir_e05_per_query.jsonl`; `0` `.npy` cache | `reaggregate` (`1` EDIR), `reuse` (`2` FIQ & PP_test), `forward_missing` (`1` PP `corpus_full`, **Job 1**) |

---

## 3. Kiểm Chứng `58/58` Checkpoint Nền Trên Disk (Cấu Hình 16 Model × 3 Tập)

> Tất cả `58/58` file checkpoint được `run_manifest_v2.json` tham chiếu đều tồn tại nguyên vẹn (`all_verified = True`), tổng dung lượng `61.92 GiB`. Dưới đây là danh sách chuẩn có cả `fast_fingerprint` (`2 MiB` đầu+cuối+size) lẫn `full_sha256` vừa kiểm toán:
> - **Cờ giao thức FashionIQ bắt buộc:** `mtst_ptha` = `cirr_to_fiq_transfer_only` (`cirr_transfer`); `limn` & `clvcnet` = `in_domain` (`fiq_3head_per_cat` — `3` checkpoint rời `dress/shirt/toptee`); `habit`, `intent`, `conesep` = `in_domain_noisy_20pct` (`fiq_n02`); `airknow` = `in_domain_noisy_50pct` (`fiq_n05`); `qure` = `fiq_vitl_repro`; `sprc` = `fiq_vitl_clean`.

| Model | Họ (`family`) | Dataset | Giao thức (`variant`) | Đường dẫn thực tế (gitignored) | Bytes | `fast_fp` (`12` hex) | `full_sha256` (`16` đầu hex) |
|---|---|---|---|---|---:|---|---|
| `airknow` | `blip2_evag` | `edir` | `in_domain (edir_id_best)` | `` `workbench/artifacts/benchmark_runs/edir/70_10_20_seed42/airknow_blip2/best_airknow.pt` `` | 843,557,117 | `54e93e405d70` | `a47a43f2b5fd294f` |
| `airknow` | `blip2_evag` | `fashioniq` | `in_domain_noisy_50pct (fiq_n05)` | `` `workbench/artifacts/checkpoint_selection/20261106T002617+0700/checkpoints/airknow/airknow_fiq_0.5.pt` `` | 2,724,056,638 | `e0f20b5f10bc` | `f4d25ed9e532f2ee` |
| `airknow` | `blip2_evag` | `pinpoint` | `in_domain (pinpoint_id_best)` | `` `workbench/artifacts/benchmark_runs/pinpoint/70_10_20_seed42/airknow_blip2/best_airknow.pt` `` | 843,557,117 | `69f55ad328ce` | `64912920123b722f` |
| `clip4cir` | `clip` | `edir` | `in_domain (edir_id_best)` | `` `.../clip4cir_rn50x4/best_stage1_clip.pt` + `best_stage2_combiner.pt` `` | 713,882,240 + 236,019,561 | `6a3f734c`/`6417ab6a` | `1885ed0b...` / `b3d4c876...` |
| `clip4cir` | `clip` | `fashioniq` | `in_domain (fiq_clean)` | `` `.../clip4cir/FashionIQ/RN50x4_fullft/fiq_clip_RN50x4_fullft.pt` + `fiq_comb_RN50x4_fullft.pt` `` | 713,874,695 + 236,017,921 | `d8bc716d`/`bb5e537e` | `4111ac13...` / `7c7c0a10...` |
| `clip4cir` | `clip` | `pinpoint` | `in_domain (pinpoint_id_best)` | `` `.../clip4cir_rn50x4/best_stage1_clip.pt` + `best_stage2_combiner.pt` `` | 713,882,240 + 236,019,561 | `f3d64961`/`2f50518a` | `458da3e2...` / `5687fcf4...` |
| `clvcnet` | `classic` | `edir` | `in_domain (edir_id_best)` | `` `.../clvcnet_resnet50/best_clvcnet.pt` `` | 402,160,023 | `0e2692027018` | `5e917b3060d043c2` |
| `clvcnet` | `classic` | `fashioniq` | `in_domain (fiq_3head_per_cat)` | `6` tệp `` `.../clvc/{dress,shirt,toptee}_{local,global}_model.pt` `` | 1,185,968,194 (tổng 6) | `489c3d..`..`388ba3..` | `33d44186..`..`c78a58c4..` |
| `clvcnet` | `classic` | `pinpoint` | `in_domain (pinpoint_id_best)` | `` `.../clvcnet_resnet50/best_clvcnet.pt` `` | 399,869,399 | `be018ef699b4` | `167cc92b1db9fb10` |
| `conesep` | `blip2_evag` | `edir` | `in_domain (edir_id_best)` | `` `.../conesep_blip2/best_conesep.pt` `` | 840,929,835 | `ffd9e750911f` | `7ce71c06d1c8ad6b` |
| `conesep` | `blip2_evag` | `fashioniq` | `in_domain_noisy_20pct (fiq_n02)` | `` `.../conesep/ConeSep-FIQ-N0.2.pt` `` | 2,721,428,966 | `31c6ab1547e2` | `5a864ee5a78c1d24` |
| `conesep` | `blip2_evag` | `pinpoint` | `in_domain (pinpoint_id_best)` | `` `.../conesep_blip2/best_conesep.pt` `` | 840,929,835 | `c88f2f94c0f5` | `3410298a4d8050f8` |
| `csmcir` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_csmcir.pt` `` / `` `fashioniq_tuned_clip_best.pt` `` | 841M / 2.72G / 841M | `dfbd47`/`e53911`/`842065` | `d26851b5` / `c8812071` / `ec9e7d02` |
| `dcnet` | `classic` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_dcnet.pt` `` / `` `dcnet/trained_model.pth` `` | 720M / 2.88G / 720M | `f19ed4`/`ea2afe`/`0d24ea` | `3e398398` / `130f031e` / `cccab460` |
| `encoder` | `clip` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_encoder.pt` `` / `` `encoder/fashioniq.pt` `` | 631M / 632M / 631M | `71974d`/`b9da8d`/`9617ed` | `3b2277da` / `0f31c501` / `8b8f66b8` |
| `habit` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` / `fiq_n02` / `in_domain` | `` `best_habit.pt` `` / `` `HABIT-FIQ_N0.2.pt` `` | 841M / 2.73G / 841M | `63a7a1`/`c661c7`/`bd41e5` | `10c8d1cf` / `814d2d0c` / `4d40c953` |
| `hint` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_hint.pt` `` / `` `hint/fashioniq.pt` `` | 844M / 2.72G / 844M | `026ebe`/`020a06`/`72d624` | `25154de4` / `bf9c72d4` / `ccffef83` |
| `intent` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` / `fiq_n02` / `in_domain` | `` `best_intent.pt` `` / `` `intent_fiq_0.2.pt` `` | 842M / 2.72G / 842M | `e64773`/`b397b8`/`ecd671` | `4771c59a` / `2a504cad` / `54f577da` |
| `limn` | `clip` | `edir` / `fiq` (`3head`) / `pp` | `in_domain` | `` `best_limn.pt` `` / `3` tệp `` `0_{dress,shirt,toptee}_best_model.pt` `` | 3.01G / 3×1.79G / 3.01G | `bb6f73`/`2b7a..`/`233e5f` | `b35c2e12` / `96a335d4..` / `3af93510` |
| `mtst_ptha` | `blip2_evag` | `edir` / `fiq` (`CIRR-xfer`) / `pp` | `in_domain` / **`cirr_to_fiq_transfer_only`** / `in_domain` | `` `best_mtst_ptha.pt` `` / `` `tuned_mtst_cirr.pt` `` | 841M / 2.72G / 841M | `e84e17`/`1f58c8`/`4bc354` | `702da439` / `1c4dab86` / `1a72b104` |
| `qure` | `blip2_vitl` | `edir` / `fiq` / `pp` | `in_domain` (`fiq_vitl_repro`) | `` `best_qure.pt` `` / `` `qure_checkpoints/fashioniq/best_model.pth` `` | 827M / 1.46G / 827M | `95415e`/`d981d1`/`020b97` | `3f97189f` / `902fb472` / `5353ea6f` |
| `sprc` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` (`fiq_vitl_clean`) | `` `best_sprc.pt` `` / `` `sprc_fiq_vitl.pt` `` | 841M / 1.46G / 841M | `840b7a`/`34b2c5`/`7ec6da` | `e2fc50fa` / `19386104` / `e8577909` |
| `tgcir` | `clip` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_tgcir.pt` `` / `` `tgcir/.../Fashioniq.pt` `` | 952M / 608M / 952M | `e9c3c4`/`c51e95`/`dab3cc` | `9b60393e` / `c37768f3` / `a8ba7559` |
| `tme` | `blip2_evag` | `edir` / `fiq` / `pp` | `in_domain` | `` `best_tme.pt` `` / `` `tme/fashioniq_0_best_model.pth` `` | 849M / 2.73G / 849M | `8f00f7`/`860cee`/`0d5241` | `067342b2` / `fea7fc08` / `2cb9da68` |

*(Toàn bộ 64-hex `full_sha256` của từng tệp nằm trong [artifact_inventory_v3.json](artifact_inventory_v3.json) ở trường `base_checkpoints_58_of_58.by_model`.)*

---

## 4. Xác Nhận Các Nhánh Bị Loại Khỏi Phạm Vi (`deferred_out_of_scope` — ZERO Execution)

Kiểm kê xác nhận **không có** bất kỳ job GPU hoặc CPU nào được lên lịch cho các nhánh sau:
1. **`E16_NEW_JOBS`:** `ZERO` job train PCGrad/balanced/single-domain, `ZERO` batch gradient mới, `ZERO` seed mới, `ZERO` eval `corpus_full`. (Chỉ giữ audit đọc-only các file cũ trong CPU Job 5.)
2. **`STANDALONE_RETRIEVE_RERANK`:** `ZERO` pipeline retrieve→rerank riêng, `ZERO` K-sweep, `ZERO` đo latency, `ZERO` retrain V06 để khôi phục checkpoint nhằm thử mốc `48.4%`. (Chỉ giữ E05 minimal `K=50` diagnostic trong GPU Job 3a.)
3. **`E13_ROUTER_TRAINING`**, **`E14_NEW_SWEEPS`**, **`E10_E11_SWEEPS`**, **`V04_LEARNED_HEAD_RACE`**, **`V07_MODEL_PROMPT_ZOO`**, **`V06_HISTORICAL_MATRIX_COMPLETION`** (`63+36+18` ô lịch sử): đều có bản ghi `minimum_action = deferred_out_of_scope` trong [artifact_inventory_v3.json](artifact_inventory_v3.json).
