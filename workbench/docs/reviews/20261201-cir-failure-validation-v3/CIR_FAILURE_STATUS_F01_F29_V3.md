# Bảng Trạng Thái Trọn Bộ 29 Failure (`F01–F29`) & Đối Chiếu 6 Báo Cáo Gốc (`v3`)

> **Phạm vi & tính toàn vẹn:** Đối chiếu trọn bộ `29` failure (`FAILURES_29` trong [cohort.py](../../../probes/cohort.py#L370-L400)) ngược về **6 báo cáo điều tra gốc (`20261125`)** và **12 nhóm phổ quát (`#1–#12` / `F1–F12`)**, tách rạch ròi hai chiều đánh giá bắt buộc theo Mục 15.1: **`evidence_status`** và **`research_decision`**. File máy đọc tương ứng: [cir_failure_status_f01_f29_v3.json](cir_failure_status_f01_f29_v3.json) & [cir_failure_status_f01_f29_v3.csv](cir_failure_status_f01_f29_v3.csv). Xem thêm [CIR_FAILURE_VALIDATION_V3_REPORT.md](CIR_FAILURE_VALIDATION_V3_REPORT.md), [AUDIT_VALIDATION_V3.md](AUDIT_VALIDATION_V3.md), [coverage_matrix_v3.md](coverage_matrix_v3.md).

## 1. Thống Kê Hai Chiều Tách Rời (`evidence_status` vs `research_decision`)

| Chiều đánh giá | Giá trị | Số lượng | Danh sách `F-ID` |
|---|---|---:|---|
| `evidence_status` | `confirmed_in_scope` | 15 | F01, F02, F03, F05, F07, F08, F10, F11, F12, F15, F16, F20, F25, F27, F29 |
| `evidence_status` | `qualified` | 8 | F04, F06, F09, F14, F17, F18, F26, F28 |
| `evidence_status` | `weakened` | 3 | F21, F22, F23 |
| `evidence_status` | `refuted_in_scope` | 0 | *(không có)* |
| `evidence_status` | `undetermined` | 3 | F13, F19, F24 |
| `research_decision` | `pursue_now` | 15 | F01, F02, F03, F05, F07, F08, F10, F11, F12, F15, F16, F20, F27, F28, F29 |
| `research_decision` | `needs_more_labels_or_evidence` | 10 | F04, F06, F09, F13, F17, F19, F21, F23, F24, F26 |
| `research_decision` | `keep_as_context_control` | 3 | F14, F22, F25 |
| `research_decision` | `deferred` | 1 | F18 |

## 2. Phả Hệ 6 Báo Cáo Điều Tra Gốc (`20261125`) ↔ 12 Nhóm Phổ Quát ↔ `F01–F29`

| Tài liệu gốc | Đường dẫn git-tracked | Commit | Số dòng | Nội dung chính kiểm chứng trên đĩa |
|---|---|---|---:|---|
| `report_1` | [CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md](../20261125-cir-failure-research/CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md) | `865c16e` | 335 | Phân Tích Toàn Diện Các Điểm Gãy Phổ Quát Của Mô Hình CIR Hiện Tại & Đề Xuất Hướng Đi Nghiên Cứu |
| `report_2` | [CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md](../20261125-cir-failure-research/CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md) | `865c16e` | 292 | Deep Research CIR (Đợt 2): Kiểm Định Nhân Quả, Can Thiệp Phản Thực, Bản Đồ SOTA 2024–2026 & Thiết Kế Đề Tài Bài Báo Top-Tier |
| `report_3` | [CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md](../20261125-cir-failure-research/CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md) | `865c16e, e82fb17` | 195 | Báo Cáo Đợt 3: Kiểm Toán Hình Ảnh Trực Tiếp (66 Truy Vấn) & Bản Đồ Các Lỗi Composition Của Mô Hình CIR Hiện Tại |
| `report_4` | [CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md](../20261125-cir-failure-research/CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md) | `e82fb17, 4079669` | 203 | Báo Cáo Đợt 4 (Frontier Research Perspective): Bản Đồ Toàn Diện Mọi Trục Thất Bại Hệ Thống Của CIR — Vượt Ra Ngoài Composition |
| `report_5` | [CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md](../20261125-cir-failure-research/CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md) | `4079669` | 186 | Báo Cáo Đợt 5 (Tổng Hợp Chuyên Sâu): Phân Rã 4 Góc Phần Tư `(ΔV, ΔT)`, Vực Thẳm Khoảng Cách Chỉnh Sửa, Điểm Mù Kiến Trúc BLIP-2 & Hệ Thống Phân Loại 12 Lỗi Chung Của CIR Hiện Đại |
| `report_6` | [CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md](../20261125-cir-failure-research/CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md) | `4079669` | 241 | Báo Cáo Tổng Hợp Kiểm Chứng Tối Hậu (Master Verified Synthesis): Toàn Cảnh 12 Điểm Gãy Phổ Quát Của Các Mô Hình CIR Hiện Đại & Bản Đồ Hướng Đi Nghiên Cứu |
| `companion_dossier` | [CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md](../20261125-cir-failure-research/CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md) | `e1638a9` | 914 | Hồ Sơ Chứng Cứ Toàn Diện Cho 12 Điểm Gãy Phổ Quát Của CIR (Complete Failure Evidence & Audit Dossier) |

### Ánh xạ 12 Nhóm Lớn (`#1–#12` / `F1–F12`) sang `F01–F29` (không đếm nhóm thành failure mới)

| Nhóm gốc | Dossier | Tên nhóm phổ quát (Reports 5–6) | `F01–F29` tương ứng | Nguồn 6 báo cáo | Cơ chế bị gộp/thiếu `F-ID` |
|---:|---|---|---|---|---|
| `#1` | `F1` | I.1 Đảo Ngược Phủ Định, Xóa & Loại Trừ (Pink Elephant Inversion) | F01 | R1 §2.1, R2 §3.1-3.2, R3 §2 #1, R4 §2.1-2.2, R5 §1.2/4.4, R6 §4.1 | *(đủ nhánh)* |
| `#2` | `F2` | I.2 Sụp Đổ 'Khác Đi Không Nêu Đích' & Tương Đối Giả | F07, F20 | R1 §2.4, R2 §4.2, R3 §2 #7, R5 §4.1/§5 #2, R6 §4.2 | *(đủ nhánh)* |
| `#3` | `F3` | I.3 Giòn Paraphrase, Deixis, Nghĩa Đen & Đồng Âm | F11, F25 | R2 §4, R3 §2 #8, R4 §3 Trục F (Deixis), R5 §4.3 L118 / §5 #3, R6 §4.3 | Deixis (-5.38% EDIR, 65% PinPoint); World Knowledge ('snake chain') |
| `#4` | `F4` | II.4 Vực Thẳm Khoảng Cách Chỉnh Sửa, Same-Scene Lock & Ref-Copy Gravity | F02, F14, F27 | R1 §2.2, R2 §2 (Epoch-1 Scene-Lock), R4 §3, R5 §2/§5 #4, R6 §4.4 | *(đủ nhánh)* |
| `#5` | `F5` | II.5 Định Dạng Ảnh, Đồ Phụ, Bản Sắc Bảo Toàn & Lệch Cân Bằng 2 Chiều | F03, F21, F22, F26 | R1 §2.4, R3 §2 #4/#6, R5 §4.2/§4.3 L119 (`query_00470` Gender-Identity Drop), R6 §4.5 | *(đủ nhánh)* |
| `#6` | `F6` | II.6 Đa Thuộc Tính, Tráo Buộc, Thiên Vị Vế Đầu & Điểm Mù Fusion/Q-Former | F04, F05, F06, F28, F29 | R3 §2 #2/#3/#5 (`Caption Primacy Bias`), R5 §1.2/§3 (`Q4`, `BLIP-2 Blind Spot`), R6 §4.6 L153 | *(đủ nhánh)* |
| `#7` | `F7` | III.7 Mù Hình Học 3D, Hình Dạng, Đếm Số Lượng, Hướng Nhìn & Tư Thế | F08, F09, F23, F24 | R1 §2.3B, R3 §2 #2, R4 §2.1, R5 §4.3 L116-117, R6 §4.7 | *(đủ nhánh)* |
| `#8` | `F8` | III.8 Mù Chữ Trong Ảnh (`OCR / Scene-Text`) & Chi Tiết Độ Phân Giải Cao | F10 | R4 §3 Trục B, R5 §5 #8, R6 §4.8 | *(đủ nhánh)* |
| `#9` | `F9` | III.9 Bẫy Chủng Loại & Ý Định Thực Dụng (`Cross-Category & Pragmatic`) | F12, F13 | R1 §2.3A, R2 §3, R5 §5 #9, R6 §4.9 L165 (`Explore`/`Complement`/`Context Fit`) | *(đủ nhánh)* |
| `#10` | `F10` | IV.10 Vực Thẳm Hiếm Đích (`1–2` Pos), Sập Quy Mô `24×` & Hubness Gallery Đặc | F15, F16 | R2 §2.2, R4 §3 Trục C, R5 §5 #10, R6 §4.10 | Target Rarity `1–2 pos` (`P@1=8.57%, ZeroPos@10=60.3%` PP) bị gộp vào `F15` |
| `#11` | `F11` | IV.11 Mù Bất Định, Hiệu Chuẩn & Tự Tin Thái Quá | F17 | R4 §3 Trục A, R5 §5 #11, R6 §4.11 | *(đủ nhánh)* |
| `#12` | `F12` | IV.12 Công Bằng Nhân Khẩu, Chuyển Giao Âm Đa Miền, Nhiễu GT & Đơn Ảnh | F18, F19 | R3 §1, R4 §3 Trục D/E/G (`Multi-Image CIR`), R5 §4.4/§5 #12, R6 §4.12 | Multi-Image CIR (`16/16` khóa 1-ref, `-40..70%`, không có `F-ID`); Long-Tail Abstract Domains (Trục E) gộp vào `F18` |

## 3. Sai Lệch Truy Nguyên (`Provenance Discrepancies`: 6 Báo Cáo Gốc ↔ v1 ↔ v2)

Kiểm toán đối chiếu trực tiếp từ [AUDIT_VALIDATION_V3.md](AUDIT_VALIDATION_V3.md) và [coverage_matrix_v2.json](../20261129-cir-rerun-v2/coverage_matrix_v2.json) ghi nhận các sai lệch lịch sử sau đây (không ép khớp số lượng một cách giả tạo):

1. F26 silently renamed from 'Gender-Identity Drop' (Report 5 §4.3 L119 PP query_00470, v1 FAILURES_29) to 'Gender/Category Preservation Drop' in v2 coverage_matrix_v2.json and narrowed to l1_interest metadata.
2. F06 narrowed from asymmetric Caption Primacy Bias ('Only C1 has color' vs 'Only C2 has color' = 56.27% vs 53.06%, p=0.0233 in Report 6 L153) to symmetric commutative swap C1+C2 vs C2+C1 (+0.28 pp) and marked FALSIFIED_OR_NOT_SUPPORTED.
3. F13 (Pragmatic Intent Blindness, split from #9/F9 alongside F12) marked FALSIFIED_OR_NOT_SUPPORTED in v2 solely from E13 category pool-shrink, ignoring original Explore/Complement/Context Fit pragmatic intent (Report 6 L165).
4. Original mechanisms lacking dedicated F-IDs or collapsed: Multi-Image CIR (16/16 single-ref locked, Trục G L150 / #12) has no F-ID; Deixis (-5.38% EDIR, Trục F / #3) & World Knowledge lack dedicated IDs; Target Rarity (1-2 pos P@1=8.57%, ZeroPos@10=60.3%, Trục C / #10) collapsed into F15; Long-Tail Abstract Domains (Trục E) merged into F18.
5. 11 suite-list edits between v1 coverage_matrix.json and v2 coverage_matrix_v2.json: F01 (dropped E05, +V01), F02 (+V06), F03 (+V07), F04 (dropped E05, +V04,+V05), F05 (+V02), F14 (+V06), F18 (+V06), F19 (+V08), F26 (+E02,+V02 + rename), F28 (+V03), F29 (+V03,+V07).

## 4. Bảng Tổng Hợp 29 Failure (`F01–F29`)

| ID | Tên gốc (v1 spec) | Nhóm 12 | Tác động (`E/V`) | `evidence_status` | `research_decision` | Thay đổi chính & điều còn thiếu |
|---|---|---|---|---|---|---|
| **F01** | Negation Inversion | #1 | E07, V01, E04 (B=999/99), V07 GME | `confirmed_in_scope` | `pursue_now` | Củng cố rõ hơn với cặp `has_X / absent_X` sạch ở V01 (cả trên 16 specialist lẫn đối chứng hệ thống GME-2B) và FDR chuẩn xác `16/16` (B=999 & B=99). *(Thiếu: Cần thiết kế toán tử có dấu/phi tuyến để triệt tiêu khái niệm bị cấm và kiểm chứng can thiệp trên kiến trúc mới.)* |
| **F02** | Reference-Copy | #4 | E02/V06, E17, E01, V07 GME PP corpus_full | `confirmed_in_scope` | `pursue_now` | Rõ hơn cơ chế trade-off bảo toàn vs neo ảnh gốc trên cả 16 specialist lẫn generalist MLLM 2B ở 109.6k. *(Thiếu: Cần đo F26 semantic preservation sau khi có nhãn người (`88` tập F26) để phân tích rạch ròi điểm cân bằng bảo toàn.)* |
| **F03** | Modality Imbalance | #5 | E05, E06 (f03_dual_trap), V03 (`vis_zero`), V07 GME | `confirmed_in_scope` | `pursue_now` | Được định lượng bằng pool đối chứng 2 chiều sạch (`f03_dual_trap`) và can thiệp `vis_zero` trên holdout độc lập. *(Thiếu: Chưa phân tách được liệu mất cân bằng do loss contrastive hay cấu trúc hợp nhất token.)* |
| **F04** | Multi-Constraint Interference | #6 | E08, V04, V05, E04 (B=999/99), Blind Pack (`E08_V04: 248`, `V05: 200`) | `qualified` | `needs_more_labels_or_evidence` | Thu hẹp đáng kể từ 'xác nhận nhân quả toàn diện' về 'xác nhận ở mức proxy + LOO cũ + arithmetic 3 mệnh đề (0.99,0.99,0.20) (`mean=0.7267`), đang chờ nhãn người cho chân trị hợp lệ `A_ij` & V05 mới'. *(Thiếu: Nhãn người cho `E08_V04 (248)` & `V05 (200)`, chạy `import-labels -> recompute_only`, và mở train V05 v3 sau khi nhãn sẵn sàng.)* |
| **F05** | Attribute Misbinding | #6 | E09, V02, E04 (`collar/sleeves`) | `confirmed_in_scope` | `pursue_now` | Tăng độ chặt bằng thiết kế `same_neutral_shared_ref` loại confound khác ảnh tham chiếu (từ 50.0% tụt xuống 46.88%, GME cũng chỉ 46.88%). *(Thiếu: Bổ sung đánh giá binding có kiểm soát nhãn người (`entity_binding` trong blind pack).)* |
| **F06** | Caption Primacy Bias | #6 | E08 (`f06_directional_primacy`), E12 | `qualified` | `needs_more_labels_or_evidence` | Bị v2 thu hẹp và bác bỏ ở định nghĩa hoán vị đối xứng C1+C2/C2+C1, trong khi phát biểu bất đối xứng gốc chưa được E08 chạy lại có kiểm soát độ dài. *(Thiếu: Thực nghiệm đối chứng vị trí C1/C2 khớp độ dài & độ nổi bật thuộc tính trên bộ câu bất đối xứng.)* |
| **F07** | Pseudo-Relative Reasoning | #2 | E06 (`disjoint_1step_ladder`), E01 | `confirmed_in_scope` | `pursue_now` | Nhọn hơn nhiều so với v1 (rơi từ ~30% trùng valid set xuống 7.50% sát mức may rủi 6.25% ngay cả ở GME-2B 9.17%). *(Thiếu: Mở rộng thiết kế bậc thang cho chiều tương đối không phải độ sáng (chiều dài tay áo, họa tiết).)* |
| **F08** | Geometric Blindness | #7 | E04 (`B=999/99`), E11 | `confirmed_in_scope` | `pursue_now` | Giữ nguyên thất bại hành vi mạnh ở WithinScene R@1 (`22.50%`) qua 16 specialist đã kiểm tra (từ CLIP sang BLIP-2), bỏ suy diễn bất biến quy mô phổ quát. *(Thiếu: Probe thị giác thuần (image-to-edit-geometry) ngoài nhãn text category của E04 và đo E11 trên MLLM 2B/đa tỷ lệ.)* |
| **F09** | Cardinality Blindness | #7 | E04 (`B=999/99`, F09 pre/post pooling), E11 | `qualified` | `needs_more_labels_or_evidence` | Thu hẹp mạnh: hành vi WithinScene R@1 yếu (`24.29%`) còn nguyên, nhưng giả thuyết nguyên nhân riêng từ Q-Former pooling bị phủ nhận ở đa số model và tín hiệu E04 yếu/nhạy phép thử perm. *(Thiếu: Tập dữ liệu kiểm định cardinality cân bằng có kiểm soát distractors ngoài số lượng.)* |
| **F10** | Fine-Grained Blindness | #8 | E11 (336px tensor verified + ROI crop), E04 (`B=999`), V07 GME note (`A12_navit`) | `confirmed_in_scope` | `pursue_now` | Xác nhận hành vi mù chữ/chi tiết tinh (`28.18%`), đồng thời bác bỏ hai giải pháp suy luận đơn giản (336px & crop); rút tuyên bố NaViT giải quyết F10. *(Thiếu: Đo benchmark E11/OCR trực tiếp với MLLM bật dynamic resolution + thước đo OCR/count chuyên biệt.)* |
| **F11** | Paraphrase Brittleness | #3 | E12 (`266` PP official paraphrase groups + `120` non-identity rewrites) | `confirmed_in_scope` | `pursue_now` | Củng cố chính xác hơn nhờ thay nhóm đồng nhất bằng 266 official paraphrase groups + 120 non-identity rewrites. *(Thiếu: Tách phần đóng góp riêng của `Deixis` và `World Knowledge` vốn chưa có mã F-ID độc lập.)* |
| **F12** | Cross-Category Lock | #9 | E13 (`oracle_pos_preserving` vs `full` vs `sz_rand` vs `clip_gal_top1`), V07 GME corpus_full | `confirmed_in_scope` | `pursue_now` | Cải chính kết luận sai của v2; làm rõ cùng lúc hai vế: category oracle luôn tăng điểm rất mạnh nhưng router CLIP ngây thơ sai làm mất 31.71% positive pools. *(Thiếu: Không có E13 per-query JSONL cho 16 model v2 (chỉ có cho GME corpus_full); chưa tách được nhãn danh mục ở 99,081 ảnh PP unlabeled.)* |
| **F13** | Pragmatic Intent Blindness | #9 | E13 (`A01c`, bị gộp sai với pool-shrink), E12 (`v1_f13_reuse`) | `undetermined` | `needs_more_labels_or_evidence` | Rút bỏ kết luận `FALSIFIED` sai trái của v2; chuyển `F13` về trạng thái `undetermined` trong phạm vi đối chứng causal v2/v3 (bằng chứng mô tả v1 vẫn giữ nguyên giá trị). *(Thiếu: Thiết kế benchmark/probe chuyên biệt cho `Explore / Complement / Context Fit` có đối chứng non-isomorphic & knowledge retrieval.)* |
| **F14** | Same-Scene Lock | #4 | V06/E02 (3-seed EDIR caliper + PP 36 runs), E17 (`v06_e17_reanalysis`) | `qualified` | `keep_as_context_control` | Thu hẹp & sửa sai 2 cấp độ: rút bỏ tuyên bố '90.8% tập train tự thân không thể định danh' (phân biệt rõ tập con train thực tế `322/3,500` vs giới hạn ghép all-sibling CPU còn `69.54%` unmatched) và rút khẳng định ConeSep thắng lớn vượt ngưỡng `2.00 pp`. *(Thiếu: Chưa có lượt train V06 nào chạy trên tập all-sibling `1,066`/`741` hay ngoài 3 model (`deferred_out_of_scope`).)* |
| **F15** | Large-Scale Retrieval Degradation | #10 | E03 (`strict_prefix_nesting` + Null A / Null B), V07 GME PP `corpus_full (109,598)` | `confirmed_in_scope` | `pursue_now` | Vững chắc hoàn toàn và vừa có xác nhận mới cực giá trị trên generalist GME-2B ở quy mô 109.6k. *(Thiếu: Nên tách `Target Rarity (1-2 pos)` thành tiểu mục riêng khi thiết kế benchmark v4.)* |
| **F16** | Embedding Hubness | #10 | E14 (`strict_nontransductive` CSLS / centering / ZCA) | `confirmed_in_scope` | `pursue_now` | Khẳng định rạch ròi phạm vi: hubness nghiêm trọng trên gallery đặc kiểu FIQ và CSLS non-transductive cải thiện đều mà không lộ test. *(Thiếu: Đã đủ kết luận ở E14 v2; mở rộng sweep mới được hoãn (`deferred_out_of_scope`).)* |
| **F17** | Uncertainty Blindness | #11 | E15 (`Part A` full-gallery hit/miss + `Part B` finite pools @ frozen dev-90%TPR), Blind Pack (`E15: 120`) | `qualified` | `needs_more_labels_or_evidence` | Thu hẹp tuyên bố 'mù toàn diện' thành mô tả phân tầng chính xác: mù ở `hit/miss` full gallery & same-scene `EDIR`, tách biệt tốt ở `FIQ contradicting` nhưng mới thử 2 heuristic và chờ nhãn EDIR/FIQ. *(Thiếu: Nhãn người cho `120` item E15 (`blind_labeling_pack_v3`) và về lâu dài kiểm tra detector ngoài `top1`/`margin`.)* |
| **F18** | Negative Transfer & Domain Disparity | #12 | E16 (`3-seed PCGrad` read-only audit + `v1_e16_fairness_reanalysis`), Deferred (`E16_NEW_JOBS`) | `qualified` | `deferred` | Hạ từ suy luận nhân quả PCGrad/OLS xuống `qualified` và giữ nguyên trạng thái hoãn cho các lượt E16 mới (`deferred_out_of_scope`). *(Thiếu: Đo lại gradient trên các batch không wraparound ở miền ít mẫu (`Vehicles/Animals`), eval trên `corpus_full`, và thu thập thêm mẫu skin-tone.)* |
| **F19** | Annotation Noise & False Negative | #12 | E18, V08, Unified Blind Pack v3 (`822` items) | `undetermined` | `needs_more_labels_or_evidence` | Hạ tầng đo lường mù hoàn thiện 100%, nhưng kết quả định lượng không thiên lệch vẫn đang ở `awaiting_human`. *(Thiếu: Chấm 2-người + trọng tài cho gói mù v3 (`blind_labeling_pack_v3`), rồi chạy `import-labels -> recompute_only` (`0` GPU).)* |
| **F20** | Open-Ended Difference | #2 | E06 (`f20_open_diff` với đối chứng chuẩn `1/4` vs `3/4`), E07 | `confirmed_in_scope` | `pursue_now` | Đo chuẩn hóa với đối chứng random `3/4 = 75%`, lật tẩy rằng kết quả thực ra thua đoán mò (-10.71 pp) vì kẹt ở chính màu đỏ tham chiếu. *(Thiếu: Mở rộng E06 sang khái niệm ngoài màu (kiểu dáng/hoa văn) khi phát triển loss chống dính tham chiếu.)* |
| **F21** | Photo-Presentation Gravity | #5 | E10 (`f21_format`), Blind Pack (`E18_V08` SKU verification) | `weakened` | `needs_more_labels_or_evidence` | Bị hạ từ 'cơ chế nổi bật trên Near-Miss' xuống mức `LOW_POWER_EXPLORATORY` / `weakened` chờ xác minh SKU. *(Thiếu: Nhãn xác minh same-SKU trong đợt chấm người mù v3.)* |
| **F22** | Co-Occurring Object Leakage | #5 | E10 (`f22_cooccur`), E05 | `weakened` | `keep_as_context_control` | Giảm sức nặng: tồn tại dưới dạng nhiễu cục bộ nhỏ nhưng không phải nguyên nhân diện rộng mang lại hiệu ứng lớn khi can thiệp mask. *(Thiếu: Không cần chạy thêm trong đợt này (`deferred_out_of_scope` cho E10 mới).)* |
| **F23** | Gaze Direction Blindness | #7 | E11 (`F23_genuine_gaze`), E04 (`F23_is_genuine_subject_gaze` B=999 & B=99 refit) | `weakened` | `needs_more_labels_or_evidence` | Suy giảm sức nặng chứng cứ do lọc sạch chỉ còn `n=5` và bất ổn định thống kê dưới refit-permutation. *(Thiếu: Xây dựng tập kiểm định `gaze` với cỡ mẫu `n >= 50` ngoài EDIR.)* |
| **F24** | Limb Pose Blindness | #7 | E10 (EDIR F24 `I_ref` diff-ROI mask vs 3-sham), E04 (`F24_is_pose_text`), E05 (16-model raw `F24 n=45 vs Non-F24 n=958` behavioral retrieval) | `undetermined` | `needs_more_labels_or_evidence` | Rút kết luận phủ định v2 (`FALSIFIED`) và trạng thái bác bỏ cục bộ ban đầu: chuyển **`F24` sang `undetermined`** — không bác bỏ hành vi Limb Pose Blindness bằng null `I_ref` ROI-masking hay phép so sánh mô tả không đối chứng trên EDIR `n=45`, nhưng cũng chưa có chứng cứ hành vi đa truy vấn sạch xác nhận failure này. *(Thiếu: Xây dựng benchmark tư thế chi sạch (`n >= 50` verified pose-edit pairs không nhiễu regex) đo trực tiếp paired behavioral accuracy thay vì E10 `I_ref` diff-box masking hay E04 text tag.)* |
| **F25** | Homophone Hijack | #3 | E12 (`f25_homophone_audited`: `true_homophone` vs `typo` & `synonym` + BPE hijack pull), E04 | `confirmed_in_scope` | `keep_as_context_control` | Được kiểm chứng nhân quả sạch hơn v1 nhờ tách `true_homophone` khỏi `near_homophone`, đối chiếu trực tiếp với `typo` và đo lực kéo BPE. *(Thiếu: Đã đo đủ ở E12 v2.)* |
| **F26** | Gender-Identity Drop | #5 | E09/F26, V02, V06 PP (`36` runs), Blind Pack (`E09_F26: 88`) | `qualified` | `needs_more_labels_or_evidence` | Thu hẹp cực mạnh về scope proxy metadata + rút overclaim `2-3×`, chuyển phần ngữ nghĩa bảo toàn danh tính/category sang `awaiting_human` (`88` items trong gói mù). *(Thiếu: Nhãn người cho `E09_F26 (88)` tách `preservation_status` khỏi `category_field`, rồi chạy `import-labels -> recompute_only` trên bank đã khóa (`0` GPU).)* |
| **F27** | Visual Edit-Distance Cliff | #4 | E01 (`100% positives`, `2D angle x mag_ratio`, `macro-by-query`), E03 | `confirmed_in_scope` | `pursue_now` | Chính xác hơn hẳn v1 sau khi bỏ cắt `pos_ids[:10]` (`macro tangent cos` EDIR tăng lên `0.2372` nhưng vẫn gần trực giao). *(Thiếu: Đã đo đủ cho E01 v2.)* |
| **F28** | BLIP-2 Blind Spot | #6 | V03 (`test_v03` + untouched `edir_v03_holdout` với native `Qformer.bert.encoder.layer[5]` hook & `seed=42` CIs), E04, E11, E05 | `qualified` | `pursue_now` | Tách sạch các thành phần: (i) Xung đột neo ảnh `I_ref` (`vis_zero` tăng `FWS_R@1` nhưng sập `R@1` và `R@10` `-64.17 pp..-93.33 pp` trên **cả BLIP-2 lẫn CLIP `clip4cir`**) xác nhận độc lập trên `edir_v03_holdout`; (ii) Tác động cục bộ 1 tầng `layer[5] K=4` trước sham là underpowered/inconclusive (không tuyên bố đồng nhất, không dùng để bác bỏ toàn bộ giả thuyết Q-Former). *(Thiếu: Can thiệp đa tầng (`layer[5..11]` hoặc cross-attention routing toàn dải) có kiểm định TOST/FDR nếu muốn phân định cơ chế riêng của Q-Former so với CLIP.)* |
| **F29** | Pure Fusion Failure | #6 | E05 (recompute 48 JSONLs + minimal K=50 shortlist), V03, V07 GME `corpus_full (109,598)`, E04 | `confirmed_in_scope` | `pursue_now` | Đo chính xác nhất từ trước đến nay: xác nhận `F29` là lỗi thuần scoring nội bộ trong cùng cảnh EDIR bằng `K=50` trực tiếp (0 ép positive, 0 bỏ miss) và đưa V07 GME về đúng protocol `109,598` trên PinPoint. *(Thiếu: Không dựng pipeline retrieve->rerank riêng ở đợt này (`deferred_out_of_scope`); mở hướng kiến trúc mới khắc phục early-fusion drift và late-scoring bias.)* |

## 5. Hồ Sơ Đầy Đủ 11 Trường Bắt Buộc Từng Failure (`F01 → F29`)

### F01 — Negation Inversion
- **Phát biểu chính xác:** Mô hình phân cực dương kéo truy vấn chứa phủ định/xóa/loại trừ về đúng đối tượng bị cấm ('Pink Elephant Inversion').
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #1 / F1 (Group I: Logic & Semantics) | Nguồn: R1 §2.1, R2 §3.1-3.2, R3 §2 #1, R4 §2.1-2.2, R5 §1.2/4.4, R6 §4.1 (Dossier F1 L116-170)
- **Evidence ban đầu:** EDIR remove 17.58% ID / hidden excl Rk 3.596 (p=8.32e-7); PP Negation Pos@1=4.34%, NegRec@10=0.3504; FIQ neg_without_color 34.88% (p=7.45e-26).
- **E/V tác động:** E07, V01, E04 (B=999/99), V07 GME
- **Evidence hiện tại (v3):** V01 EDIR verified bidir med=1.03% (GME-2B 16.49%); FIQ Design A with/without med=47.98% (GME-2B ww 37.50% / ar 36.40%); PP Negation mAP@10 med=0.0902 vs Non-Neg 0.1704; E04 F01_is_negation_text passes FDR 16/16 (fixed B=999) & 5/5 (refit B=99).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 16 models (n=97 pairs, n=1003 E04) + GME-2B; FIQ 16 models (n=272 pairs) + GME-2B; PP 16 models corpus_full (n=53 Negation vs n=1284). E04 text_tag_only lex bal_acc=95.43%.
- **Phản chứng & giải thích cạnh tranh:** E04 F01 là `text_tag_only` (từ khóa văn bản) nên không đồng nghĩa biểu diễn logic phủ định; trên FIQ `collar` có thành phần đứt gãy hình học/chú thích ngoài phủ định thuần; đồng thời sự tồn tại trên 16 specialist + GME-2B không suy ra định luật bất biến quy mô phổ quát nếu thiếu thực nghiệm scaling có kiểm soát.
- **Thay đổi so với ban đầu:** Củng cố rõ hơn với cặp `has_X / absent_X` sạch ở V01 (cả trên 16 specialist lẫn đối chứng hệ thống GME-2B) và FDR chuẩn xác `16/16` (B=999 & B=99).
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Bằng chứng hành vi trên các cặp xác minh EDIR/FIQ/PP lặp lại ổn định qua 16 specialist CIR, đối chứng GME-2B V01 và BH-FDR B=999/B=99.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Thất bại lõi sạch và nhất quán nhất trên các cấu hình đã kiểm tra để thiết kế toán tử ức chế/bù trừ logic cho backbone CIR.
- **Điều còn thiếu:** Cần thiết kế toán tử có dấu/phi tuyến để triệt tiêu khái niệm bị cấm và kiểm chứng can thiệp trên kiến trúc mới.

### F02 — Reference-Copy
- **Phát biểu chính xác:** Mô hình gán điểm cao nhất cho chính ảnh tham chiếu I_ref hoặc bản sao cận trùng thay vì ảnh đã chỉnh sửa.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #4 / F4 (Group II: Anchoring & Fusion) | Nguồn: R1 §2.2, R2 §2, R4 §3, R5 §2/§5 #4, R6 §4.4 L145-148
- **Evidence ban đầu:** PP RefCopy@1=29.66% (BLIP-2) / 68.42% (CLIP); FIQ original_split RefInTop10=22.3%–49.5%.
- **E/V tác động:** E02/V06, E17, E01, V07 GME PP corpus_full
- **Evidence hiện tại (v3):** V06 EDIR baseline ep1 Scene@1 (95.45% clip4cir, 79.33% conesep); V06 PP RefCopy@1 giảm mạnh dưới `pp_ref_negative` (trung bình 3 seed conesep 49.74% -> 0.42%) nhưng đánh đổi sập NoRef mAP@10 (0.1981 -> 0.0867); GME corpus_full (109,598) RefCopy@1=43.90% vs corpus_test 48.99%.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 3 models x 3 seeds (paired stochastic repeats); PP 3 models x 4 arms x 3 seeds (corpus_full 109,598, n=1,337); GME PP corpus_full (109,598, n=1,337, n_groups=224).
- **Phản chứng & giải thích cạnh tranh:** Trade-off trực tiếp trên PP cho thấy phạt cứng RefCopy (`pp_ref_negative`) làm mất đồng thời tính bảo toàn nội dung (drop NoRef mAP@10); 11 query PP test có `pos == ref`.
- **Thay đổi so với ban đầu:** Rõ hơn cơ chế trade-off bảo toàn vs neo ảnh gốc trên cả 16 specialist lẫn generalist MLLM 2B ở 109.6k.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Hiện tượng RefCopy và đánh đổi bảo toàn được đo lặp lại trên corpus_full cho cả specialist (EDIR/PP) và V07 GME-2B (43.90% RefCopy@1).
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Hiện tượng trung tâm chi phối cả F14, F28 và đánh đổi bảo toàn khi huấn luyện contrastive.
- **Điều còn thiếu:** Cần đo F26 semantic preservation sau khi có nhãn người (`88` tập F26) để phân tích rạch ròi điểm cân bằng bảo toàn.

### F03 — Modality Imbalance
- **Phát biểu chính xác:** Mất cân bằng giữa tín hiệu thị giác I_ref và văn bản chỉnh sửa T khiến mô hình rơi về truy hồi đơn phương thức (Q1 ảnh hoặc Q2 chữ).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #5 / F5 (Group II: Balancing) | Nguồn: R1 §2.4, R3 §2 #4/#6, R5 §4.2, R6 §4.5 L149-151
- **Evidence ban đầu:** EDIR Q1=51.6%, Q2=13.4%; PP Q1=37.9%, Q2=18.4%; FIQ Q2=15.8%.
- **E/V tác động:** E05, E06 (f03_dual_trap), V03 (`vis_zero`), V07 GME
- **Evidence hiện tại (v3):** FIQ E06 dual_trap both_dir med=47.50% (14 unified models, n=40; limn/clvcnet skipped); V03 `vis_zero` trên untouched holdout tăng FWS_R@1 trên cả 3 model (conesep +16.67 pp, sprc +11.67 pp, clip4cir +10.83 pp) nhưng đánh sập Scene@1/R@1.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 14 unified models (n=40); EDIR 16 models E05 unimodal baselines + V03 holdout (n=120, n_groups=120); GME corpus_full img_only=0.0733 / txt_only=0.0874.
- **Phản chứng & giải thích cạnh tranh:** Cân bằng tuyến tính `score_add_dev` không tự giải quyết ở mọi nơi nhưng phân tầng chặt theo protocol (Prompt §11.1 L370/L374): trên EDIR (`28,645`), fusion thua `score_add_dev` cả full-gallery `R@1` (`14/16` thua) lẫn pairwise (`14/16` thua); trên FIQ (`15,415`), fusion thắng cả full `ref_excluded R@10` (`15/16` thắng) lẫn pairwise (`10W+3T/3L`); trên PinPoint (`109,598`), fusion thắng pairwise `13/16` (`n=1,337`) **NHƯNG thua `score_add_dev` `10/16` trên full-gallery `NoRef mAP@10` (`0.1837` vs `0.1936`)**; còn GME thắng `score_add_dev` 3/3 benchmark. Sự cố thuộc vùng trộn điều kiện chứ không đơn thuần chỉnh một hệ số alpha.
- **Thay đổi so với ban đầu:** Được định lượng bằng pool đối chứng 2 chiều sạch (`f03_dual_trap`) và can thiệp `vis_zero` trên holdout độc lập.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Hiện tượng mất cân bằng 2 chiều và phản ứng đối lập giữa Scene@1 và FWS_R@1 lặp lại vững chắc trên tập đối chứng sạch.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Gắn trực tiếp với thiết kế cơ chế điều chế (gating/cross-attention) cân bằng giữa giữ nền ảnh và thực thi edit văn bản.
- **Điều còn thiếu:** Chưa phân tách được liệu mất cân bằng do loss contrastive hay cấu trúc hợp nhất token.

### F04 — Multi-Constraint Interference
- **Phát biểu chính xác:** Khi câu truy vấn chứa ≥2 ràng buộc độc lập, điểm thành phần yếu bị khỏa lấp (mean aggregation) khiến kết quả rơi một hoặc nhiều ràng buộc.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #6 / F6 (Group II: Multi-Attribute) | Nguồn: R3 §2 #2/#3, R5 §1.2, R6 §4.6 L152-154
- **Evidence ban đầu:** v1 EDIR ANY_drop=29.34%; PinPoint câu dài giảm -22.4% (p=2.70e-3); FIQ đa ràng buộc.
- **E/V tác động:** E08, V04, V05, E04 (B=999/99), Blind Pack (`E08_V04: 248`, `V05: 200`)
- **Evidence hiện tại (v3):** EDIR v2 `designated_target_ALL_drop` med=0.00% (ANY_drop=34.28%); FIQ 4-state caption-proxy `drop_any` med=38.03%; V04 heldout EDIR `min > mean` đạt 11/16 (raw) và 9/16 (z-cal); FIQ raw `min >= mean` đạt 10/10 BLIP-2; V05 4-combo LOO macro unseen joint=71.25% (LOO 68.89%..73.33%) vs atomic_min 65.83%; E04 F04_is_complex_text=16/16.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR E08 dev=75/test=139; FIQ E08 proxy n=88 (4-state); V05 legacy n=80 episodes across 4 combos (3 seeds, zero-GPU recompute); E04 text_tag_only (n=1003, lex bal_acc=93.53%).
- **Phản chứng & giải thích cạnh tranh:** Phản chứng kiểm toán nặng: (1) EDIR `ALL_drop=0%` là do đòi `top1==designated_target` (`n_all=4..23`) trên sibling chia sẻ 59.58% (`227/381`) mệnh đề; (2) `f29_f04_overlap=0` do sụp mẫu số giả; (3) arbiter calib dev `bal_acc=0.5581` (test `pos_all1=28.06%`, distractor false_all1 `14.45%`); (4) V05 cũ gộp `sleeve+pattern` (`1,225/10,817` = `11.32%` mục có style; `5.16%` trong `23,742` target có caption), rò `38` slots, `fn_mask` đơn ID và CI `n_groups=80`; (5) cả E08/V04 truth tables và V05 retrain sạch đang **`awaiting_human`**; (6) z-cal EDIR `min > mean` chỉ là 9/16.
- **Thay đổi so với ban đầu:** Thu hẹp đáng kể từ 'xác nhận nhân quả toàn diện' về 'xác nhận ở mức proxy + LOO cũ + arithmetic 3 mệnh đề (0.99,0.99,0.20) (`mean=0.7267`), đang chờ nhãn người cho chân trị hợp lệ `A_ij` & V05 mới'.
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Hiện tượng rơi ràng buộc FIQ/V05 và định luật bù trừ V04 raw có tín hiệu, nhưng mất EDIR ALL-drop (`A02b`), E08/FIQ vẫn dùng proxy (`A02a/A02c`), V05 lỗi ontology/masking (`A04/A05`) và z-cal không vượt đều.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Cần nhập nhãn người cho 248 item E08_V04 + 200 item V05 (đã khóa float score banks) trước khi khẳng định gain từ atomic combiners hay train V05 mới.
- **Điều còn thiếu:** Nhãn người cho `E08_V04 (248)` & `V05 (200)`, chạy `import-labels -> recompute_only`, và mở train V05 v3 sau khi nhãn sẵn sàng.

### F05 — Attribute Misbinding
- **Phát biểu chính xác:** Thuộc tính bị tráo sang sai vật thể trong ảnh hoặc không phân biệt cặp thuộc tính tráo vai dưới cùng ảnh tham chiếu.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #6 / F6 (Group II: Binding) | Nguồn: R3 §2 #3 (`black writing` -> áo đen chữ trắng), R5 §5 #6, R6 §4.6
- **Evidence ban đầu:** FIQ shirt:1811; v1 E09 `dual_ref` med=50.00%.
- **E/V tác động:** E09, V02, E04 (`collar/sleeves`)
- **Evidence hiện tại (v3):** FIQ V02 `same_neutral_shared_ref` (n=32 pairs): 16-model strict_both med=46.88% (GME-2B 46.88%), `dual_ref_swapped` med=31.25%; `cand_attr_mask - sham_mask` delta margin med=-0.02484.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`n=32` same-neutral-ref pairs); GME-2B same pairs; E04 FIQ `collar` passes 17/20, `sleeves` 20/20.
- **Phản chứng & giải thích cạnh tranh:** `cand_attr_mask_margin` trừ `sham` gần 0 (không chứng minh định vị token cục bộ qua masking thô); cặp shared_ref FIQ có cỡ mẫu khiêm tốn `n=32`.
- **Thay đổi so với ban đầu:** Tăng độ chặt bằng thiết kế `same_neutral_shared_ref` loại confound khác ảnh tham chiếu (từ 50.0% tụt xuống 46.88%, GME cũng chỉ 46.88%).
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Thất bại tráo buộc thuộc tính dưới thiết kế `same_neutral_shared_ref` xác nhận lặp lại trên cả 16 specialist (46.88%) lẫn GME-2B (46.88%).
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Thất bại nhận thức quan hệ cú pháp cốt lõi (object-attribute binding) không tự hết ở generalist MLLM 2B.
- **Điều còn thiếu:** Bổ sung đánh giá binding có kiểm soát nhãn người (`entity_binding` trong blind pack).

### F06 — Caption Primacy Bias
- **Phát biểu chính xác:** Trong mô tả nhiều vế bất đối xứng, mô hình ưu tiên vế đầu (C1) hơn vế sau (C2).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #6 / F6 (Group II: Asymmetric Text Order) | Nguồn: R3 §2 #5 (`#5 Caption Primacy Bias` L131), R6 §4.6 L153 (`Only C1 has color` 56.27% vs `Only C2 has color` 53.06%, p=0.0233)
- **Evidence ban đầu:** FIQ asymmetric query comparison: Only C1 color = 56.27% vs Only C2 color = 53.06% (Delta=+3.21%, MW p=0.0233).
- **E/V tác động:** E08 (`f06_directional_primacy`), E12
- **Evidence hiện tại (v3):** v2 E08 kiểm tra hoán vị đối xứng C1+C2 vs C2+C1 trên 88 query FIQ cho `delta(first-second)` med=+0.28 pp (xung quanh 0).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models E08 (`n=88` episodes); đối chứng với câu bất đối xứng gốc R6 L153 (`n=1,383` vs `n=1,314`).
- **Phản chứng & giải thích cạnh tranh:** v2 bác bỏ thiên vị *hoán vị đối xứng* trên tập nhỏ 88 câu (`+0.28 pp`), NHƯNG kiểm toán chứng minh v2 định nghĩa hẹp khác với thiên vị *bất đối xứng lệch thuộc tính* gốc (`Only C1` vs `Only C2` `+3.21 pp, p=0.0233` trên 2,697 queries).
- **Thay đổi so với ban đầu:** Bị v2 thu hẹp và bác bỏ ở định nghĩa hoán vị đối xứng C1+C2/C2+C1, trong khi phát biểu bất đối xứng gốc chưa được E08 chạy lại có kiểm soát độ dài.
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Định nghĩa hoán vị đối xứng bị phản chứng (+0.28 pp), còn thiên vị bất đối xứng C1 vs C2 gốc vẫn giữ số đo hành vi nhưng chưa kiểm chứng nhân quả có đối chứng.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Không phải lỗi hoán vị vị trí phổ quát; cần tách rõ xem C1>C2 gốc do độ dài hay vị trí token thực.
- **Điều còn thiếu:** Thực nghiệm đối chứng vị trí C1/C2 khớp độ dài & độ nổi bật thuộc tính trên bộ câu bất đối xứng.

### F07 — Pseudo-Relative Reasoning
- **Phát biểu chính xác:** Mô hình khớp đường tắt từ khóa màu/thuộc tính tuyệt đối thay vì đo độ lệch tương đối so với trạng thái hiện tại của I_ref.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #2 / F2 (Group I: Relative Difference) | Nguồn: R1 §2.4, R2 §4.2, R3 §2 #7, R5 §4.1, R6 §4.2 L135-138
- **Evidence ban đầu:** FIQ `comparative_WITHOUT_color` 38.09% vs `abs_color` 64.30% (p=2.32e-70); v1 darker_both_flip 30.0%.
- **E/V tác động:** E06 (`disjoint_1step_ladder`), E01
- **Evidence hiện tại (v3):** FIQ E06 `disjoint_1step_ladder` (n=120): `valid_forced_flip_80_vs_40` 16-model med=7.50% (sát mức đoán ngẫu nhiên 4 mức 6.25%!), GME-2B đạt 9.17%.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`n=120` disjoint brightness episodes) + V07 GME-2B.
- **Phản chứng & giải thích cạnh tranh:** Ánh sáng/độ tối là một chiều tương đối hẹp; các thang so sánh khác (kích thước, độ ôm, độ trang trọng) khó tạo valid-set rời rạc sạch bằng luminance nên chưa đo ở thang E06 này.
- **Thay đổi so với ban đầu:** Nhọn hơn nhiều so với v1 (rơi từ ~30% trùng valid set xuống 7.50% sát mức may rủi 6.25% ngay cả ở GME-2B 9.17%).
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Thí nghiệm bậc thang 1-bước không chồng lấn valid sets chứng minh nhân quả gần như toàn bộ 16 model + GME-2B đoán gần sàn 6.25%.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Là một trong các thất bại sạch nhất phơi bày việc backbone không so sánh trạng thái ảnh tham chiếu với mục tiêu.
- **Điều còn thiếu:** Mở rộng thiết kế bậc thang cho chiều tương đối không phải độ sáng (chiều dài tay áo, họa tiết).

### F08 — Geometric Blindness
- **Phát biểu chính xác:** Mù các biến đổi hình học 3D, hình dạng (`shape`), góc nhìn (`viewpoint`), phối cảnh do ViT tiền huấn luyện bất biến hình học.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #7 / F7 (Group III: Visual Perception) | Nguồn: R1 §2.3B, R3 §2 #2, R4 §2.1, R5 §5 #7, R6 §4.7 L158-160
- **Evidence ban đầu:** EDIR `shape` gần như không đổi từ CLIP 24.18% sang BLIP-2 24.41% (+0.23 pp), `viewpoint` 25.37%.
- **E/V tác động:** E04 (`B=999/99`), E11
- **Evidence hiện tại (v3):** EDIR E11 `F08_geom` (n=40): WithinScene R@1 16-model med=22.50%; E04 `F08_geom_vs_color` passes FDR 16/16 (B=999) & 5/5 (B=99), med nat bal_acc=92.13%. Lưu ý: `V07 GME-2B` CHƯA từng chạy E11/F08.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 16 models: E11 `F08_geom` (n=40 within-scene), E04 (`n_train=1,051`, `n_test=301`, edit_category_label lex=95.16%). Unmeasured trên GME-2B.
- **Phản chứng & giải thích cạnh tranh:** E04 `F08_geom_vs_color` chủ yếu phân tách từ khóa edit category (`lex=95.16%`) chứ chưa đo trực tiếp bảo toàn thông tin hình học ảnh qua linear probe thị giác; đồng thời chưa có thực nghiệm scaling có kiểm soát hay phép đo trên GME-2B để suy ra định luật bất biến quy mô phổ quát.
- **Thay đổi so với ban đầu:** Giữ nguyên thất bại hành vi mạnh ở WithinScene R@1 (`22.50%`) qua 16 specialist đã kiểm tra (từ CLIP sang BLIP-2), bỏ suy diễn bất biến quy mô phổ quát.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Thất bại hành vi trên hình dạng/góc nhìn lặp lại ổn định trên 16 specialist CIR (từ CLIP sang BLIP-2) trong phạm vi E11 đã kiểm tra; chưa đo trên GME-2B.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Hạn chế cố hữu của biểu diễn ViT nén ngữ nghĩa trong các cấu hình đã đo; cần kiến trúc bảo toàn đặc trưng không gian/hình học.
- **Điều còn thiếu:** Probe thị giác thuần (image-to-edit-geometry) ngoài nhãn text category của E04 và đo E11 trên MLLM 2B/đa tỷ lệ.

### F09 — Cardinality Blindness
- **Phát biểu chính xác:** Mù đếm số lượng cá thể; v1 từng suy đoán bước nén Q-Former làm mất khả năng đếm.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #7 / F7 (Group III: Counting) | Nguồn: R1 §2.3B, R4 §2.1, R5 §5 #7, R6 §4.7 L158-160
- **Evidence ban đầu:** EDIR `cardinality` 25.34% ID (số ít phép sửa tệ nhất), EDIR `#2135` / `#2164`.
- **E/V tác động:** E04 (`B=999/99`, F09 pre/post pooling), E11
- **Evidence hiện tại (v3):** EDIR E11 `F09_cardinality` (n=35): WithinScene R@1 med=24.29%. Tuy nhiên, E04 F09_cardinality_1to4 chỉ pass FDR 8/16 (fixed B=999; 4 model rớt khi chuyển từ buggy bootstrap sang perm: encoder, csmcir, hint, habit), pass 4/5 (refit B=99; `qure` q=0.5900!), và chỉ 3/16 model có `post_pool MAE > pre_pool MAE` (med Δ=-0.1660).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 16 models (`n=35` E11 queries; E04 F09 `count_label_1to4` n_test nhỏ `~19`–`~60`, lexical MAE=0.5086).
- **Phản chứng & giải thích cạnh tranh:** Bác bỏ giả thuyết v1 rằng nén Q-Former luôn làm hỏng đếm ở mọi model (chỉ 3/16 tệ đi sau pool; hồi quy số đếm E04 nhiều model không vượt baseline/FDR).
- **Thay đổi so với ban đầu:** Thu hẹp mạnh: hành vi WithinScene R@1 yếu (`24.29%`) còn nguyên, nhưng giả thuyết nguyên nhân riêng từ Q-Former pooling bị phủ nhận ở đa số model và tín hiệu E04 yếu/nhạy phép thử perm.
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Mù số lượng ở mức hành vi (24.29%) là thật, nhưng phạm vi E04 nhỏ và giả thuyết 'pooling Q-Former làm mất đếm' không lặp lại trên 13/16 kiến trúc.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Cần tách dataset đếm sạch cỡ lớn hơn (`n > 200`) mới đánh giá cơ chế đếm của backbone.
- **Điều còn thiếu:** Tập dữ liệu kiểm định cardinality cân bằng có kiểm soát distractors ngoài số lượng.

### F10 — Fine-Grained Blindness
- **Phát biểu chính xác:** Mù chữ trong ảnh (`OCR / Scene-Text`), watermark, font và chi tiết tinh vi dưới đầu vào nén 224x224.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #8 / F8 (Group III: OCR & High-Res Detail) | Nguồn: R4 §3 Trục B, R5 §5 #8, R6 §4.8 L161-163
- **Evidence ban đầu:** EDIR lát cắt OCR/Text (n=66) tụt -11.67% CIRR (25.97% vs 37.64%), 2/2 spatial fail là dịch chữ.
- **E/V tác động:** E11 (336px tensor verified + ROI crop), E04 (`B=999`), V07 GME note (`A12_navit`)
- **Evidence hiện tại (v3):** EDIR E11 `F10_ocr` (n=55): WithinScene R@1 med=28.18%. Thử nghiệm khắc phục trực tiếp: nâng input tensor lên `[3,336,336]` trên 13 model hỗ trợ cho `delta R@1 med = +0.00 pp` (range [-5.45 pp, +5.45 pp]); ROI crop trừ sham cho `delta pair acc med = -9.09 pp`. E04 F10_has_ocr_text 16/16 (text_tag_only). Lưu ý: V07 GME chạy 224x224 cố định (`max_image_tokens=64`), chưa từng đo NaViT hay E11.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 16 models (`n=55` E11 `F10_ocr`), 13 models xác minh tensor `[3,336,336]`, 3 models fixed-grid.
- **Phản chứng & giải thích cạnh tranh:** Chiến lược ngây thơ tăng phân giải suy luận (`336px` không fine-tune lại) hay `ROI crop` KHÔNG cứu được OCR (`+0.00 pp` và `-9.09 pp`). V07 GME chưa hề kiểm tra giải pháp NaViT (`A12_navit`).
- **Thay đổi so với ban đầu:** Xác nhận hành vi mù chữ/chi tiết tinh (`28.18%`), đồng thời bác bỏ hai giải pháp suy luận đơn giản (336px & crop); rút tuyên bố NaViT giải quyết F10.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Hành vi khó trên tác vụ OCR/chi tiết nhỏ ổn định (`28.18%` WS R@1), đồng thời đã loại trừ hai biện pháp can thiệp hậu-huấn luyện (336px không fine-tune & crop).
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Nén patch độ phân giải thấp + thiếu pretraining đọc chữ là điểm nghẽn thật; kiểm chứng MLLM độ phân giải động (NaViT) vẫn là hướng mở.
- **Điều còn thiếu:** Đo benchmark E11/OCR trực tiếp với MLLM bật dynamic resolution + thước đo OCR/count chuyên biệt.

### F11 — Paraphrase Brittleness
- **Phát biểu chính xác:** Hiệu năng dao động cực mạnh trước các diễn đạt tương đương ngữ nghĩa (paraphrase), tham chiếu ngầm (`Deixis`) và từ trừu tượng.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #3 / F3 (Group I: Linguistic Sensitivity) | Nguồn: R2 §4, R3 §2 #8, R4 §3 Trục F (`Deixis`), R5 §5 #3, R6 §4.3 L139-141
- **Evidence ban đầu:** PP 258 nhóm paraphrase dao động 71%-92% tổng mAP, 20%-29% lật 0<->hit; EDIR Deixis -5.38%.
- **E/V tác động:** E12 (`266` PP official paraphrase groups + `120` non-identity rewrites)
- **Evidence hiện tại (v3):** PP E12 (266 official paraphrase groups): 16-model `top1_flip_rate_within_group` med=63.53% (range [32.33%, 92.11%]); controlled non-identity length-matched rewrites xác nhận độ giòn giữ nguyên sau khi lọc trùng lặp.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** PP 16 models (`n=266` official groups, `n=120` controlled non-identity rewrites).
- **Phản chứng & giải thích cạnh tranh:** Một phần dao động thứ hạng do tập ứng viên gần nhau điểm số (ties/margins rất nhỏ ở corpus 109k), không chỉ do hiểu sai câu hoàn toàn.
- **Thay đổi so với ban đầu:** Củng cố chính xác hơn nhờ thay nhóm đồng nhất bằng 266 official paraphrase groups + 120 non-identity rewrites.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Độ giòn cực đại (63.53% flip Top-1 trong cùng nhóm paraphrase chính thức) được tái xác nhận trên bộ sạch không trùng lặp.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Ảnh hưởng trực tiếp tính tin cậy của encoder văn bản và khả năng hiểu lệnh trừu tượng/đồng nghĩa.
- **Điều còn thiếu:** Tách phần đóng góp riêng của `Deixis` và `World Knowledge` vốn chưa có mã F-ID độc lập.

### F12 — Cross-Category Lock
- **Phát biểu chính xác:** Khó vượt biên danh mục sản phẩm/ngữ cảnh khi truy vấn đòi nhảy khỏi chủng loại ảnh gốc (`Explore/Complement`), bị bẫy trong cùng category.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #9 / F9 (Group III: Non-Isomorphic Category) | Nguồn: R1 §2.3A, R2 §3, R5 §5 #9, R6 §4.9 L164-166
- **Evidence ban đầu:** PP Complement 0.0718, Explore 0.0784; FIQ tập trung nặng theo category.
- **E/V tác động:** E13 (`oracle_pos_preserving` vs `full` vs `sz_rand` vs `clip_gal_top1`), V07 GME corpus_full
- **Evidence hiện tại (v3):** FIQ top10_same_cat med=87.60% (tính từ 14 unified `e13_v2.json`); trên E13 PP (16 specialist) & FIQ (14 unified), **30/30 ô** thỏa `oracle_pos_preserving >= full` (`PP +0.0739..+0.2861 mAP@10`; `FIQ +1.53 pp..+5.02 pp`), và GME PP corpus_full đạt `oracle=0.5131` vs `full=0.2249` (`contrast_1 = +0.2882`, 100% query `>=0`). Ngược lại `clip_gal_top1` chỉ giữ >=1 pos trên `913/1337` (68.29%), tạo `424` zero-pos pools làm mAP@10 unconditional tụt dưới `full` (GME `0.1269` vs `0.2249`).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 14 unified (`n=6,016`); PP 16 models (`n=1,337`) + GME PP `corpus_full (109,598, n=1,337, n_groups=224)`.
- **Phản chứng & giải thích cạnh tranh:** Audit v3 (`A01b/A01c`) phản bác sai lầm của v2 khi dùng `oracle - random_same_size` âm (`-0.2349` ở GME) để kết luận routing hại; hiệu ứng âm đó chỉ phản ánh distractor cùng category khó hơn distractor ngẫu nhiên 97% khác category.
- **Thay đổi so với ban đầu:** Cải chính kết luận sai của v2; làm rõ cùng lúc hai vế: category oracle luôn tăng điểm rất mạnh nhưng router CLIP ngây thơ sai làm mất 31.71% positive pools.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Hiện tượng ưu tiên/khó thoát danh mục được chứng minh qua cả phân bố Top-10 lẫn mức độ tăng khi loại nhiễu ngoại danh mục (`contrast_1` dương 100% ô & GME).
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Thiết kế cơ chế soft routing / cross-category awareness mà không cắt cứng zero-positive pools như `clip_gal_top1`.
- **Điều còn thiếu:** Không có E13 per-query JSONL cho 16 model v2 (chỉ có cho GME corpus_full); chưa tách được nhãn danh mục ở 99,081 ảnh PP unlabeled.

### F13 — Pragmatic Intent Blindness
- **Phát biểu chính xác:** Mất khả năng suy luận ý định thực dụng phi đẳng cấu (`Complement`, `Explore`, `Context Fit`) đòi hỏi tri thức phối hợp/ngữ cảnh chứ không biến đổi pixel.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #9 / F9 (Group III: Pragmatic Intent) | Nguồn: R1 §2.3A, R5 §5 #9, R6 §4.9 L165 (`Complement 0.0718`, `Explore 0.0784` dù NoRef+NoAllNeg)
- **Evidence ban đầu:** PP Complement 0.0718, Explore 0.0784; các model đều kẹt <0.096 kể cả sau phản thực NoAllNeg.
- **E/V tác động:** E13 (`A01c`, bị gộp sai với pool-shrink), E12 (`v1_f13_reuse`)
- **Evidence hiện tại (v3):** v2 gán nhãn `F13` sai lầm là `FALSIFIED_OR_NOT_SUPPORTED` chỉ dựa trên `oracle - random_same_size < 0` của E13 category pool-shrink (`A01c`), hoàn toàn KHÔNG kiểm định ý định thực dụng `Explore / Complement / Context Fit` trong E12 hay E13 v2/v3.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** PP `Complement`/`Explore`/`Context Fit` ở v1 (R6 L165); trong v2/v3 không có thí nghiệm thực chứng mới cho ý định thực dụng.
- **Phản chứng & giải thích cạnh tranh:** Không tồn tại phản chứng bác bỏ khó khăn trên `Explore`/`Complement`; sự bác bỏ trong v2 là lỗi suy diễn `A01c` đã rút bỏ hoàn toàn ở v3.
- **Thay đổi so với ban đầu:** Rút bỏ kết luận `FALSIFIED` sai trái của v2; chuyển `F13` về trạng thái `undetermined` trong phạm vi đối chứng causal v2/v3 (bằng chứng mô tả v1 vẫn giữ nguyên giá trị).
- **Trạng thái bằng chứng (`evidence_status`):** **`undetermined`** — Audit `A01c` chứng minh E13 không đo cấu trúc `Pragmatic Intent`; câu hỏi cơ chế/can thiệp cho `Explore/Complement` chưa được thực nghiệm phân định trong v2/v3.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Vấn đề phi đẳng cấu thực dụng rất đáng nghiên cứu (xem PP Complement `0.072`), nhưng cần bộ thí nghiệm đúng định nghĩa pragmatic thay vì pool shrink.
- **Điều còn thiếu:** Thiết kế benchmark/probe chuyên biệt cho `Explore / Complement / Context Fit` có đối chứng non-isomorphic & knowledge retrieval.

### F14 — Same-Scene Lock
- **Phát biểu chính xác:** Huấn luyện với in-batch negative ngẫu nhiên làm mô hình khóa nhận diện cảnh ngay Epoch 1 và đánh đổi khả năng xếp hạng đúng trong cùng cảnh (`FWS_R@1`).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #4 / F4 (Group II: Contrastive Collapse) | Nguồn: R2 §2 (`Epoch-1 Scene-Lock`, `5.51/6` siblings), R5 §5 #4, R6 §4.4 L145-148
- **Evidence ban đầu:** v1 E02 1-seed: bổ sung 25% same-scene neg tăng mạnh R@1 (clip4cir +14.4 pp, conesep +16.6 pp, sprc +9.4 pp) nhưng chưa khớp độ khó/caliper.
- **E/V tác động:** V06/E02 (3-seed EDIR caliper + PP 36 runs), E17 (`v06_e17_reanalysis`)
- **Evidence hiện tại (v3):** Tách rạch ròi 2 phép đo: **(a) Hiệu ứng huấn luyện V06 thực tế (`63/63` runs trong `v06_training/edir`, 100% `caliper_schema=v2.1`):** toàn bộ `clip4cir`, `conesep`, `sprc` (7 arms × 3 paired seeds) được **huấn luyện strictly trên tập con `n=322/3,500` (`9.20%`)** chọn bởi thuật toán median-sibling caliper `0.06` cũ và eval trên full EDIR test (`1,003` / `958` scenes). Contrast `hard_samescene_25% - hard_other_25%` cho `conesep` `+1.50 pp` (std `+1.15 pp`, dưới ngưỡng thực tiễn `2.00 pp`, chỉ seed 43 đạt), `clip4cir` `+0.13 pp`, và **`sprc` đảo chiều âm `-1.73 pp`** (`FWS_R@1` `43.80% -> 46.16%`, nhưng `Scene@1` tụt `85.31% -> 77.77%`). Direct E17 ep1 `Scene@1`: `clip4cir 95.45%`, `conesep 79.33%`, `sprc 24.69%`. **(b) Kiểm toán CPU hậu kiểm về khả năng ghép caliper (`recompute_v3.py`, không train/eval lại model nào):** mở rộng sang tìm mọi sibling ở caliper `0.06` tìm được **`1,066/3,500` (`30.46%`)** query có thể ghép (`741/3,500 = 21.17%` sau cắt tỉa greedy đạt `SMD<=0.05`, vẫn còn `2,434/3,500 = 69.54%` không ghép được). **`0` model được train hay đánh giá trên tập `1,066` hay `741`.**
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** V06 training thực tế: EDIR `70_10_20_seed42` train subset `n=322/3,500` (9.20%, `caliper_schema=v2.1`), 3 models x 7 arms x 3 seeds (`paired_stochastic_repeats` từ shared `base_state`), eval n=1,003 (958 scenes). Audit CPU caliper all-sibling: `1,066/3,500` (30.46%), post-prune `n=741`. E17 proxy `epoch_1_val_r10_ge_090_proxy` = 12/16 EDIR.
- **Phản chứng & giải thích cạnh tranh:** Tín hiệu trên dữ liệu train `n=322` (`9.20%`) không đạt ngưỡng `2.00 pp` trên bất kỳ model nào trong 3 model; `SPRC` đảo chiều âm ở full-gallery R@1; ngay cả khi sửa thuật toán ghép hậu kiểm lên all-sibling (`1,066/3,500 = 30.46%`), vẫn còn `69.54%` ngoài caliper-0.06, và **không có mô hình nào được huấn luyện lại trên `1,066` hay `741`**; các model còn lại & ma trận V06 bổ sung đang `deferred_out_of_scope`.
- **Thay đổi so với ban đầu:** Thu hẹp & sửa sai 2 cấp độ: rút bỏ tuyên bố '90.8% tập train tự thân không thể định danh' (phân biệt rõ tập con train thực tế `322/3,500` vs giới hạn ghép all-sibling CPU còn `69.54%` unmatched) và rút khẳng định ConeSep thắng lớn vượt ngưỡng `2.00 pp`.
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Hiện tượng Epoch-1 scene-lock và đường biên đánh đổi Scene@1 vs FWS_R@1 là có thật, nhưng toàn bộ 63 lượt train V06 đo hiệu ứng đều chạy strictly trên tập con median-sibling `n=322/3,500` (9.20%, dưới `2 pp` ở ConeSep và âm ở SPRC); phép kiểm all-sibling `1,066/3,500 (30.46%, 741 post-prune)` chỉ là audit khả năng ghép trên CPU với 0 lượt train lại.
- **Quyết định nghiên cứu (`research_decision`):** **`keep_as_context_control`** — Giá trị chính là đường biên Pareto chẩn đoán cho thiết kế hàm mất mát, hơn là kỳ vọng chọn cứng hard-negative sẽ giải quyết F14.
- **Điều còn thiếu:** Chưa có lượt train V06 nào chạy trên tập all-sibling `1,066`/`741` hay ngoài 3 model (`deferred_out_of_scope`).

### F15 — Large-Scale Retrieval Degradation
- **Phát biểu chính xác:** Sụp đổ truy hồi khi mở rộng kích thước kho ảnh (`24×` trên PinPoint 4.5k -> 109.6k) và sụp đặc biệt nặng ở truy vấn hiếm đích (`1–2` positives).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #10 / F10 (Group IV: Scale & Rarity) | Nguồn: R2 §2.2, R4 §3 Trục C, R5 §5 #10, R6 §4.10 L170-171
- **Evidence ban đầu:** PP 4.5k -> 109.6k giữ ~42%-55% mAP; `1–2 pos` P@1=8.57%, ZeroPos@10=60.3%; EDIR 28.6k ZeroPos@10 ~3.29%.
- **E/V tác động:** E03 (`strict_prefix_nesting` + Null A / Null B), V07 GME PP `corpus_full (109,598)`
- **Evidence hiện tại (v3):** E03 prefix-nested: EDIR 28,645 `ZeroPos@10` med=3.29%, `Null A` exact gap=0.0000 (0.0000), `Null B` OOS cross-fit abs err med=0.0145; PP 109,598 `ZeroPos@10` med=29.78%. Đặc biệt, **V07 GME-2B** khi chuyển từ `corpus_test (8,609)` lên đồng chuẩn `corpus_full (109,598)` bị sụt mạnh từ `0.3497` xuống **`0.2249` NoRef mAP@10** (`raw 0.2833 -> 0.1856`)!
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** 16 models x 3 datasets x 3 seeds (`E03_v2`, verified strict nesting 48/48) + V07 GME-2B `corpus_full (109,598, n=1,337)`.
- **Phản chứng & giải thích cạnh tranh:** Phân rã `Random` vs `Hard` vs `Null B` cho thấy mức tụt theo N tuân theo phân bố biên độ nhiễu distractor (Null A/B dự đoán rất sát) chứ không phải biến dạng cấu trúc bất thường riêng của 1 model; `Target Rarity 1-2 pos` chưa có F-ID riêng.
- **Thay đổi so với ban đầu:** Vững chắc hoàn toàn và vừa có xác nhận mới cực giá trị trên generalist GME-2B ở quy mô 109.6k.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Hiện tượng sập theo quy mô kho được kiểm chứng bit-exact bằng prefix nesting, Null A/B OOS và bằng thực nghiệm mới trên GME-2B 109,598 ảnh.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Chi phối trực tiếp khả năng triển khai thực tế của mọi backbone CIR trên kho >100k ảnh.
- **Điều còn thiếu:** Nên tách `Target Rarity (1-2 pos)` thành tiểu mục riêng khi thiết kế benchmark v4.

### F16 — Embedding Hubness
- **Phát biểu chính xác:** Một số ảnh trở thành 'siêu tâm' (hub) hút sai hàng loạt truy vấn trong không gian embedding mật độ cao (`FashionIQ`), làm tăng tỷ lệ dương tính giả.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #10 / F10 (Group IV: Gallery Geometry) | Nguồn: R4 §3 Trục C, R5 §5 #10, R6 §4.10 L170-171 (bác bỏ trên PP thưa, xác nhận trên FIQ đặc)
- **Evidence ban đầu:** FIQ hub>=20 chiếm 4.3%-5.4% slot với 97.8%-99.3% FP; PP 109k hầu như không có super-hub (Gini 0.050-0.067).
- **E/V tác động:** E14 (`strict_nontransductive` CSLS / centering / ZCA)
- **Evidence hiện tại (v3):** Non-transductive CSLS (disjoint cal/dev) giảm `fixed_dev_hub_share` trên PP (med -1.82 pp) và tăng điểm ở FIQ `R@10` med=+0.34 pp, PP `mAP@10` med=+0.0026 (EDIR `R@1` +0.05 pp), trong khi centering/ZCA phản tác dụng.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** 16 models x 3 datasets (`E14_v2`); lưu ý trên FIQ gallery trùng val nên E14 FIQ gắn thẻ `transductive_val_gallery` minh bạch.
- **Phản chứng & giải thích cạnh tranh:** Tác động ròng CSLS lên điểm chính chỉ mức khiêm tốn (`+0.26`–`+0.34 pp`), và trên PinPoint 109k thưa hubness không phải nguyên nhân chính của cú sập 24× (giữ nguyên bác bỏ giả thuyết cũ ở R4 §4 #3).
- **Thay đổi so với ban đầu:** Khẳng định rạch ròi phạm vi: hubness nghiêm trọng trên gallery đặc kiểu FIQ và CSLS non-transductive cải thiện đều mà không lộ test.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Giảm tải hubness bằng CSLS phi xuyên nạp lặp lại nhất quán trên đa số kiến trúc trong đúng phạm vi gallery mật độ cao.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Kỹ thuật chuẩn hóa phân phối khoảng cách tương đối hữu ích trực tiếp cho bước scoring / inference đầu ra.
- **Điều còn thiếu:** Đã đủ kết luận ở E14 v2; mở rộng sweep mới được hoãn (`deferred_out_of_scope`).

### F17 — Uncertainty Blindness
- **Phát biểu chính xác:** Điểm similarity / margin không phân biệt được ca trả lời đúng với ca đoán sai hoặc ca không có target hợp lệ trong kho (`absent target`).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #11 / F11 (Group IV: Calibration & Abstention) | Nguồn: R4 §3 Trục A, R5 §5 #11, R6 §4.11 L172-173
- **Evidence ban đầu:** FIQ AUROC(Top-1) 0.513–0.581 (gần đoán mò); EDIR oracle FAR@90TPR ~87.2%.
- **E/V tác động:** E15 (`Part A` full-gallery hit/miss + `Part B` finite pools @ frozen dev-90%TPR), Blind Pack (`E15: 120`)
- **Evidence hiện tại (v3):** Part A full-gallery hit/miss `AUROC(top1_score)` med: EDIR `0.5164`, FIQ `0.6154`, PP `0.5864`. Part B finite pools (tách đủ 2 detector `top1_score` & `margin`): **PP (`n=16`, `100pct_official_explicit_qrels`, `0` leaks trong 250 dev/400 test)** `top1 AUROC 0.7170 / FAR@90 64.50%` vs `margin AUROC 0.5108 / FAR@90 90.50%`; **EDIR (`n=16`, same-scene `pool=6`, proxy)** `top1 AUROC 0.5143 / FAR@90 90.25%` vs `margin AUROC 0.5227 / FAR@90 89.25%`; **FIQ (`n=14` unified, contradicting-caption `pool=12`, proxy)** `top1 AUROC 0.9251 / FAR@90 25.62%` vs `margin AUROC 0.8768 / FAR@90 39.79%`.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** 16 models EDIR/PP, 14 unified (+2 per-cat skipped for unified Part B pool) FIQ; dev calibration strictly separate; PP Part B `100% official qrels`, EDIR/FIQ Part B `proxy_awaiting_human` (`120` item trong blind pack).
- **Phản chứng & giải thích cạnh tranh:** Kết quả tách đôi rõ theo ngữ cảnh & detector: mô hình tách khá tốt trường hợp phủ định mâu thuẫn ngữ nghĩa rõ trên FIQ (`top1 AUROC 0.9251 / FAR@90 25.62%`, `margin 0.8768 / 39.79%`), phân tách vừa bằng `top1` ở PP (`0.7170 / FAR@90 64.50%`) trong khi `margin` ở PP gần đoán mò (`0.5108 / FAR@90 90.50%`), và mù hoàn toàn ở EDIR cùng cảnh (`top1 0.5143 / 90.25%`, `margin 0.5227 / 89.25%`). Ngoài ra E15 Part B chỉ mới đo 2 detector heuristic đơn và EDIR/FIQ cần nhãn người xác nhận `absent` (`A11c`).
- **Thay đổi so với ban đầu:** Thu hẹp tuyên bố 'mù toàn diện' thành mô tả phân tầng chính xác: mù ở `hit/miss` full gallery & same-scene `EDIR`, tách biệt tốt ở `FIQ contradicting` nhưng mới thử 2 heuristic và chờ nhãn EDIR/FIQ.
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — PP Part B và Part A full-gallery xác nhận vững bằng official qrels; EDIR/FIQ Part B dùng proxy chưa chấm người và bộ detector chưa bao quát phương pháp học uncertainty.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Abstention / selective prediction vẫn rất giá trị (đặc biệt ở EDIR same-scene & full-gallery Hit/Miss), cần hoàn tất nhãn E15 (`120` items) trước khi chốt con số finite pool EDIR/FIQ.
- **Điều còn thiếu:** Nhãn người cho `120` item E15 (`blind_labeling_pack_v3`) và về lâu dài kiểm tra detector ngoài `top1`/`margin`.

### F18 — Negative Transfer & Domain Disparity
- **Phát biểu chính xác:** Chuyển giao âm khi train gộp đa miền (PinPoint Animals/Entertainment) cùng bất bình đẳng hiệu năng giữa nhóm nhân khẩu (`skin_tone_bucket`) và nhóm miền trừu tượng dài đuôi.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #12 / F12 (Group IV: Multi-Domain & Fairness) | Nguồn: R4 §3 Trục D (`skin_tone` fairness) & Trục E (`20` domains / Negative Transfer), R5 §5 #12, R6 §4.12 L174-175
- **Evidence ban đầu:** PP `Animals -0.054`, `Entertainment -0.050`, `Health/Education < 0.04`; OLS v1 skin_tone `DARKEST` beta=-0.096 (không kiểm soát missing/confound).
- **E/V tác động:** E16 (`3-seed PCGrad` read-only audit + `v1_e16_fairness_reanalysis`), Deferred (`E16_NEW_JOBS`)
- **Evidence hiện tại (v3):** Audit read-only v3 trên E16: 3-seed paired `PCGrad - Balanced` trên `corpus_test (8,609)` xấp xỉ 0: clip4cir `-0.0041`, conesep `+0.0011`, sprc `-0.0030`. Hai arm khớp 100% steps/exposures/params (`A11b_arm_match REFUTED`), NHƯNG gradient cosine CI 12-batch bị **wraparound** ở `Vehicles (n=24 -> 192 draws)` & `Animals (n=71 -> 192 draws)`. Fairness: `missing_skin_tone = 61.41%`; trên common support 3 ô, `DARKEST` (n=18, 3 refs) mAP10=0.0146 vs `LIGHTEST` (n=52, 11 refs) 0.1012.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** E16: 3 models x 2 arms x 3 seeds (`corpus_test 8,609` only; không có `corpus_full` & không `.pt`); Fairness: PinPoint 16 models (`n=1,337`, 3 common-support cells).
- **Phản chứng & giải thích cạnh tranh:** PCGrad thất bại không chứng minh 'không có xung đột domain' vì mới test trên `corpus_test`, bị wraparound ở gradient audit và chỉ thử 1 thuật toán grad surgery; còn phân tích fairness thuần là quan sát phi nhân quả (61.41% khuyết nhãn skin_tone, n=18 ở 3 refs).
- **Thay đổi so với ban đầu:** Hạ từ suy luận nhân quả PCGrad/OLS xuống `qualified` và giữ nguyên trạng thái hoãn cho các lượt E16 mới (`deferred_out_of_scope`).
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Chênh lệch quan sát đa miền/fairness và kết quả null của PCGrad trên `corpus_test` là có thật trong phạm vi hạn chế (`wraparound`, thiếu `corpus_full`, `missing=61.4%`), nhưng KHÔNG bác bỏ xung đột đa miền.
- **Quyết định nghiên cứu (`research_decision`):** **`deferred`** — Mọi chạy train/eval mới cho E16 đã bị loại khỏi phạm vi đợt v3 (`deferred_out_of_scope`), nên tạm hoãn kiểm định cơ chế chuyển giao âm.
- **Điều còn thiếu:** Đo lại gradient trên các batch không wraparound ở miền ít mẫu (`Vehicles/Animals`), eval trên `corpus_full`, và thu thập thêm mẫu skin-tone.

### F19 — Annotation Noise & False Negative
- **Phát biểu chính xác:** Nhiễu nhãn GT và false negatives ẩn trong các tập chuẩn (đặc biệt đuôi cực đại PinPoint và FashionIQ) làm sai lệch đánh giá lỗi mô hình.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #12 / F12 (Group IV: Benchmark Hygiene) | Nguồn: R3 §1 (66-query audit), R5 §4.4-4.5 (135-case visual audit: ~39-53% noise/FN ở cực đuôi)
- **Evidence ban đầu:** Đánh giá bằng mắt 135 truy vấn: FIQ tail ~52.8% GT noise + 30.6% FN; PP tail 0/31 & 0/16@50 ~39% noise + 17% FN; EDIR ~4.8% noise.
- **E/V tác động:** E18, V08, Unified Blind Pack v3 (`822` items)
- **Evidence hiện tại (v3):** v2 E18 pack (`181` items) từng không có đánh giá người thật (`0` ratings). v3 xây dựng gói chấm mù thống nhất hoàn toàn không rò rỉ (`822` items unique, `4688` slots, `181` mục thuộc E18 với 130 mẫu xác suất Horvitz-Thompson + 51 case studies, `0` leaks qua quét kiểm toán) và xác minh CLI `import-labels` + `recompute-only` (`kappa=0.8182`, 0 GPU calls). Hiện **`0` nhãn người thật được nhập** (`awaiting_human`).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** Unified Blind Pack v3 (`822` items, `5,510` stripped-EXIF JPEGs, `0` leaks); E18 coverage `181` items.
- **Phản chứng & giải thích cạnh tranh:** Tuyệt đối không dùng đánh giá mắt của tác giả (unblinded) hoặc LLM/agent làm ground truth thay người chấm độc lập mù thông tin.
- **Thay đổi so với ban đầu:** Hạ tầng đo lường mù hoàn thiện 100%, nhưng kết quả định lượng không thiên lệch vẫn đang ở `awaiting_human`.
- **Trạng thái bằng chứng (`evidence_status`):** **`undetermined`** — Không thể kết luận tỷ lệ GT noise / FN chính xác toàn benchmark khi 2 người chấm mù độc lập chưa trả nhãn (`0` human labels).
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Điều kiện tiên quyết để giải khóa độ tin cậy cho `F04`, `F17`, `F21`, `F26` và báo cáo tỷ lệ lỗi sạch benchmark.
- **Điều còn thiếu:** Chấm 2-người + trọng tài cho gói mù v3 (`blind_labeling_pack_v3`), rồi chạy `import-labels -> recompute_only` (`0` GPU).

### F20 — Open-Ended Difference
- **Phát biểu chính xác:** Khi lệnh chỉ yêu cầu 'khác đi' (`another color`, `different X`, `not red`) mà không gọi tên đích cụ thể, mô hình vẫn giữ màu/trạng thái cũ thay vì khám phá các đáp án hợp lệ khác.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #2 / F2 (Group I: Relative / Unspecified Target) | Nguồn: R5 §4.1 (`vague_different` 17.50% ID vs `explicit_target` 36.49%), R6 §4.2
- **Evidence ban đầu:** EDIR `vague_different` (`n=96`): 17.50% ID (`-13.72%`), ngang sàn ngẫu nhiên `remove`.
- **E/V tác động:** E06 (`f20_open_diff` với đối chứng chuẩn `1/4` vs `3/4`), E07
- **Evidence hiện tại (v3):** FIQ E06 `f20_open_diff` (`n=105`): lệnh mở `'another color'` (`random_baseline = 75.00%`) đạt `gain_over_random` med=`-10.71 pp` (tệ hơn đoán bừa!), ngược hoàn toàn với lệnh đích rõ `'explicit_blue'` (`gain_over_random` med=`+47.38 pp`).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`n=105` F20 episodes); EDIR 16 models R5 observational (`n=96`).
- **Phản chứng & giải thích cạnh tranh:** Cũng phụ thuộc giả định 4-mức màu tách bạch trên catalog FIQ; chưa kiểm chứng rộng trên nhiều thuộc tính ngoài màu sắc trong E06.
- **Thay đổi so với ban đầu:** Đo chuẩn hóa với đối chứng random `3/4 = 75%`, lật tẩy rằng kết quả thực ra thua đoán mò (-10.71 pp) vì kẹt ở chính màu đỏ tham chiếu.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Kiểm chứng đối chứng đúng chuẩn `75%` xác nhận lỗi nghiêm trọng và nhất quán qua cả 16 model.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Cơ chế không có 'lực đẩy khỏi trạng thái gốc' (`repulsion from I_ref`) làm đóng băng mọi câu truy vấn mở.
- **Điều còn thiếu:** Mở rộng E06 sang khái niệm ngoài màu (kiểu dáng/hoa văn) khi phát triển loss chống dính tham chiếu.

### F21 — Photo-Presentation Gravity
- **Phát biểu chính xác:** Ưu tiên kiểu trình bày ảnh (`folded`, `mannequin`, `flat-lay`) giống ảnh gốc thay vì đáp án đúng mặc trên người mẫu.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #5 / F5 (Group II: Presentation Shortcut) | Nguồn: R5 §4.2 (`shirt:1114`, `toptee:1621`, `toptee:198`), R6 §4.5
- **Evidence ban đầu:** Case study Near-Miss FIQ (3 ví dụ điển hình 7/8–8/8 BLIP-2 kẹt kiểu chụp).
- **E/V tác động:** E10 (`f21_format`), Blind Pack (`E18_V08` SKU verification)
- **Evidence hiện tại (v3):** FIQ E10 `f21_format` (`n=75` cặp proxy CLIP similarity cao giữa cross-format): win rate ảnh cùng format thô med=`78.00%`, nhưng `matched_area_center_sham` cũng đạt med=`74.00%`, trong khi danh tính `same_SKU` chưa được người chấm E18 xác nhận.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`n=75` `high_clip_sim_cross_format_proxy` episodes).
- **Phản chứng & giải thích cạnh tranh:** Thiếu nhãn xác nhận hai ảnh thực sự là cùng 1 SKU sản phẩm; vùng sham trung tâm cũng tạo sai lệch tương tự (`74.00%`), nên mức đặc hiệu thấp.
- **Thay đổi so với ban đầu:** Bị hạ từ 'cơ chế nổi bật trên Near-Miss' xuống mức `LOW_POWER_EXPLORATORY` / `weakened` chờ xác minh SKU.
- **Trạng thái bằng chứng (`evidence_status`):** **`weakened`** — Số đo quy mô rộng dựa trên proxy `high CLIP similarity` không có chứng nhận same-SKU và gần với ngưỡng sham.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Không ưu tiên hàng đầu trước khi người chấm xác nhận mẫu E18 cross-format.
- **Điều còn thiếu:** Nhãn xác minh same-SKU trong đợt chấm người mù v3.

### F22 — Co-Occurring Object Leakage
- **Phát biểu chính xác:** Các vật thể hoặc trang phục phụ đi kèm trong ảnh gốc (váy phối cùng áo cần tìm) hút sai kết quả truy hồi.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #5 / F5 (Group II: Secondary Distractor) | Nguồn: R5 §4.2 (`toptee:392` áo croptop + váy da báo), R6 §4.5
- **Evidence ban đầu:** Case study `toptee:392` (7/8 BLIP-2 bám váy da báo vi phạm 'less revealing').
- **E/V tác động:** E10 (`f22_cooccur`), E05
- **Evidence hiện tại (v3):** FIQ E10 `f22_cooccur` (`n=120`): can thiệp che vùng trang phục phụ trừ `3-rand sham` tạo `delta margin` med=`-0.00231` (ảnh hưởng rất nhỏ so với vùng chỉnh sửa chính).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`n=120` episodes).
- **Phản chứng & giải thích cạnh tranh:** Can thiệp che vùng phụ bằng mask gần như triệt tiêu khác biệt so với sham ngẫu nhiên (`-0.00231`), cho thấy hiệu ứng nhân quả trung bình trên tập phổ quát yếu hơn nhiều so với một số case study kịch tính.
- **Thay đổi so với ban đầu:** Giảm sức nặng: tồn tại dưới dạng nhiễu cục bộ nhỏ nhưng không phải nguyên nhân diện rộng mang lại hiệu ứng lớn khi can thiệp mask.
- **Trạng thái bằng chứng (`evidence_status`):** **`weakened`** — Hiệu ứng nhân quả đo qua masking vùng phụ trừ 3-sham nhỏ (`-0.00231`), làm giảm tầm quan trọng hệ thống so với cảm quan ban đầu.
- **Quyết định nghiên cứu (`research_decision`):** **`keep_as_context_control`** — Giữ như một nguồn nhiễu bối cảnh nhỏ trong phân tích lỗi, không chọn làm trụ cột thiết kế backbone chính.
- **Điều còn thiếu:** Không cần chạy thêm trong đợt này (`deferred_out_of_scope` cho E10 mới).

### F23 — Gaze Direction Blindness
- **Phát biểu chính xác:** Mù hướng nhìn mắt / xoay đầu của chủ thể (`look left`, `look toward camera`).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #7 / F7 (Group III: Fine Spatial Orientation) | Nguồn: R5 §4.3 L116 (`EDIR #2750, #2820`), R6 §4.7
- **Evidence ban đầu:** 2/2 ca All-42-Failed của nhóm `action` trên EDIR đều là hướng nhìn (#2750, #2820).
- **E/V tác động:** E11 (`F23_genuine_gaze`), E04 (`F23_is_genuine_subject_gaze` B=999 & B=99 refit)
- **Evidence hiện tại (v3):** Sau khi lọc sạch các query góc camera bị gắn nhầm ở v1, EDIR E11 chỉ còn **`n=5` truy vấn hướng nhìn chủ thể thực thụ** (`WithinScene R@1` med=`20.00%`). Ở E04: `fixed_predictor (B=999)` pass FDR `16/16` (vs `11/16` ở buggy bootstrap v2!), NHƯNG dưới `full_pipeline_refit_perm (B=99)` cả `qure` (`q=0.0712`) & `conesep` (`q=0.0517`) **THẤT BẠI** ở B=99, chỉ đạt `3/5`!
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR: E11 `n=5` strict queries; E04 `n_test` rất nhỏ nên phép thử `refit99` dao động mạnh và nhạy với selection.
- **Phản chứng & giải thích cạnh tranh:** Cỡ mẫu `n=5` cực thấp khiến cả đánh giá hành vi lẫn probe representation nhạy mạnh với post-selection (`full_pipeline_refit_perm` làm rớt conesep q=0.0517, qure q=0.0712).
- **Thay đổi so với ban đầu:** Suy giảm sức nặng chứng cứ do lọc sạch chỉ còn `n=5` và bất ổn định thống kê dưới refit-permutation.
- **Trạng thái bằng chứng (`evidence_status`):** **`weakened`** — Chứng cứ hành vi có ví dụ thật nhưng quy mô kiểm định `n=5` quá nhỏ và bị phản chứng độ ổn định dưới full-pipeline refit FDR.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Chưa đủ cỡ mẫu để xếp ngang hàng các failure phổ quát; cần gom bộ gaze hướng nhìn lớn hơn nếu muốn nghiên cứu riêng.
- **Điều còn thiếu:** Xây dựng tập kiểm định `gaze` với cỡ mẫu `n >= 50` ngoài EDIR.

### F24 — Limb Pose Blindness
- **Phát biểu chính xác:** Mù tư thế chi / cử động tay chân của người hoặc động vật.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #7 / F7 (Group III: Pose & Limb Geometry) | Nguồn: R5 §4.3 L117 (`PP query_07835` hồng hạc 1 chân vs 2 chân), R6 §4.7
- **Evidence ban đầu:** Ví dụ đơn lẻ PinPoint `query_07835` (`flamingo standing on both legs`) trượt 10/10 BLIP-2; EDIR các câu pose regex.
- **E/V tác động:** E10 (EDIR F24 `I_ref` diff-ROI mask vs 3-sham), E04 (`F24_is_pose_text`), E05 (16-model raw `F24 n=45 vs Non-F24 n=958` behavioral retrieval)
- **Evidence hiện tại (v3):** Tách rạch ròi 3 phép đo độc lập: **(1) E10 `I_ref` diff-ROI masking (`n=45` EDIR regex episodes, hộp `0.38×0.38` từ sai khác pixel Gaussian):** `mean_delta_roi_mask` med=+0.000816, `mean_delta_3rand_sham` med=+0.004062, `roi_minus_3sham` med=-0.001346 (11/16 < 0, 5/16 > 0), trên tập regex có tới 11/45 ca nhiễu phi-tư-thế chi rõ rệt (`running socks`, `stream running`, `toaster's arms`, `hand-drawn`, `running app`, `handbag`, `flags ... waving`, `raised texture`, `pencil ... pointing`, `seated perspective`). **(2) E04 `F24_is_pose_text` (`n=1,003`):** thuần `text_tag_only` (16/16 fixed999, 5/5 refit99; text/fused bal_acc 0.7273–0.8713, med=0.8326 vs lexical 0.7906; `image_only_control` yếu 0.5801–0.6838, med=0.5887) — KHÔNG đo nhận thức tư thế chi thị giác. **(3) Kiểm tra mô tả E05 trên EDIR `F24 (n=45)` vs `Non-F24 (n=958)` (tính từ 16 raw `e05_v2_per_query.jsonl`):** `14/16` model đạt full-gallery `R@1` cao hơn trên `F24` (med 36.67% vs 26.36%, per-model diff med +9.74 pp; `score_add_dev R@1` 61.11% vs 39.09%; pairwise 63.33% vs 57.25%) — đây **chỉ là kiểm tra mô tả không đối chứng trên tập nhiễu regex (`11/45` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor**.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 16 models (`n=45` E10 episodes vs `n=958` EDIR test còn lại; E04 `n=1,003`, `text_tag_only`); PinPoint mới chỉ có ca đơn lẻ `query_07835`.
- **Phản chứng & giải thích cạnh tranh:** Không thể bác bỏ lẫn xác nhận `F24` từ dữ liệu hiện có: **(a) Hiệu ứng null của E10 `I_ref` diff-ROI masking KHÔNG phải bằng chứng bác bỏ giả thuyết hành vi 'Limb Pose Blindness'** — vì một mô hình vốn đã bỏ qua/mù vùng tư thế chi trong `I_ref` tất nhiên cũng sẽ không bị tụt điểm khi vùng đó bị che (và E04 `F24_is_pose_text` chỉ là `text_tag_only`). **(b) Phép so sánh raw `R@1` E05 giữa `F24 (n=45)` và `Non-F24 (n=958)` (`14/16` model cao hơn, med `36.67%` vs `26.36%`) CHỈ LÀ một kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`11/45` ca phi-pose rõ rệt), không kiểm soát độ khó truy vấn, cơ cấu loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — do đó phép so sánh này **KHÔNG đóng vai trò phản chứng bác bỏ `F24`** (tương tự E10 null cũng không bác bỏ `F24`); nó chỉ cho thấy lát cắt EDIR `n=45` hiện có không ghi nhận tụt `R@1` thô và không xác nhận được `F24`, trong khi PinPoint mới chỉ có `query_07835` đơn lẻ.
- **Thay đổi so với ban đầu:** Rút kết luận phủ định v2 (`FALSIFIED`) và trạng thái bác bỏ cục bộ ban đầu: chuyển **`F24` sang `undetermined`** — không bác bỏ hành vi Limb Pose Blindness bằng null `I_ref` ROI-masking hay phép so sánh mô tả không đối chứng trên EDIR `n=45`, nhưng cũng chưa có chứng cứ hành vi đa truy vấn sạch xác nhận failure này.
- **Trạng thái bằng chứng (`evidence_status`):** **`undetermined`** — Can thiệp che vùng pixel-diff trên `I_ref` (`E10`) không bác bỏ được hành vi mù tư thế chi, E04 chỉ là `text_tag_only`, còn phép so sánh E05 raw `F24 (n=45)` vs `Non-F24 (n=958)` (`14/16` model cao hơn) chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`11/45` FPs, không kiểm soát độ khó query/loại edit/distractor) nên không bác bỏ lẫn xác nhận `F24` (PinPoint mới có `query_07835` đơn lẻ) — củng cố **`undetermined`**.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Không đóng nhánh với nhãn bác bỏ giả tạo; cần tập kiểm định tư thế chi sạch (lọc thủ công bỏ regex false positives trên EDIR & mở rộng từ PinPoint `query_07835`) nếu muốn kết luận hành vi F24.
- **Điều còn thiếu:** Xây dựng benchmark tư thế chi sạch (`n >= 50` verified pose-edit pairs không nhiễu regex) đo trực tiếp paired behavioral accuracy thay vì E10 `I_ref` diff-box masking hay E04 text tag.

### F25 — Homophone Hijack
- **Phát biểu chính xác:** Lỗi đồng âm gõ nhầm (`sea through` vs `see-through`) kéo kết quả theo nghĩa đen của từ đồng âm, gây phạt nặng hơn lỗi chính tả ngẫu nhiên.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #3 / F3 (Group I: Lexical Ambiguity & Typo) | Nguồn: R5 §4.3 L118 (`FIQ dress:1193 sea through -> váy xanh biển`), R6 §4.3
- **Evidence ban đầu:** Case study `FIQ dress:1193`; phân tách typo đơn lẻ không hại (R4 §4 #2) vs đồng âm đổi nghĩa.
- **E/V tác động:** E12 (`f25_homophone_audited`: `true_homophone` vs `typo` & `synonym` + BPE hijack pull), E04
- **Evidence hiện tại (v3):** E12 `f25_homophone_audited` kiểm soát theo BPE tokenization & length: FIQ `true_homophone` `homophone - typo extra penalty` med=`-0.0213` (mean=-0.0299, âm ở 16/16 models); EDIR F25 (`n=59`) extra penalty med=`-0.00304`.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** FIQ 16 models (`true_homophone` vs `typo` đối chứng); EDIR 16 models (`n=59` audited).
- **Phản chứng & giải thích cạnh tranh:** Kích thước hiệu ứng trung bình trên EDIR nhỏ (`-0.00304`), và tần suất câu chứa đồng âm trong tự nhiên thấp hơn nhiều so với phủ định hay edit-distance.
- **Thay đổi so với ban đầu:** Được kiểm chứng nhân quả sạch hơn v1 nhờ tách `true_homophone` khỏi `near_homophone`, đối chiếu trực tiếp với `typo` và đo lực kéo BPE.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Thử nghiệm có đối chứng trực tiếp với `typo` & `synonym` xác nhận thiệt hại đặc thù của `true_homophone` trên 16/16 model.
- **Quyết định nghiên cứu (`research_decision`):** **`keep_as_context_control`** — Là ca chứng minh rất đẹp cho cơ chế 'text shortcut', nhưng tần suất thấp nên dùng làm kiểm tra đơn vị text robustness hơn là trục kiến trúc chính.
- **Điều còn thiếu:** Đã đo đủ ở E12 v2.

### F26 — Gender-Identity Drop *(v2 đã đổi thành `Gender/Category Preservation Drop`)*
- **Phát biểu chính xác:** Gốc R5/v1: Mất bản sắc giới tính dưới biến đổi phong cách (`PP query_00470` woman -> man tuxedo). v2 thu hẹp thành `Gender/Category Preservation Drop` qua metadata `l1_interest`.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #5 / F5 (Group II: Identity & Preservation — DISCREPANCY) | Nguồn: R5 §4.3 L119 (`Gender-Identity Drop`, `PP query_00470`), spec v1 L77, `FAILURES_29[25]`; bị đổi tên trong `coverage_matrix_v2`
- **Evidence ban đầu:** R5 §4.3 `query_00470`; v1 E09 `pp_preserve_drop` med=12.28% (tổng hợp proxy).
- **E/V tác động:** E09/F26, V02, V06 PP (`36` runs), Blind Pack (`E09_F26: 88`)
- **Evidence hiện tại (v3):** Audit v3 (`A07a`, `A07b`) trên `88` episodes `e09_f26_v2` (chỉ từ `32` unique refs): (1) `86/88` thiếu annotation bảo toàn; (2) **`8/88` (9.1%)** thực chất là `Context Fit` **yêu cầu đổi sang Home Decor/gối/đèn**, bị `img_to_l1_oracle` gán nhầm nhãn `Women's Fashion` của query; (3) **`neg[0]` sai nhãn chính mình `68/88`** (`55` unlabeled, `13` khác `l1`). Trên V06 PP `pp_baseline -> pp_ref_negative`: proxy `viol_cat` tăng (clip4cir `8.71%->13.64%` = `1.57×`, conesep `4.55%->12.88%`, sprc `4.55%->14.39%`) NHƯNG **`both_ok` TĂNG trên `clip4cir` (`60.61%->70.83%`) và `conesep` (`67.80%->77.65%`)**, còn `NoRef mAP@10` sụt thê thảm (`0.1981->0.0867` conesep). v3 đã lưu full float score banks cho 16 models + GME PP F26 bank (baseline proxy med `edit_only_viol_cat` = 6.82%, GME `3.41%`).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** PP 16 models (`n=88` episodes, `32` unique `ref_id`, proxy `l1_interest`); V06 PP 3 models x 4 arms x 3 seeds (`corpus_full 109,598` & `4-cand` F26 proxy); GME `corpus_full`.
- **Phản chứng & giải thích cạnh tranh:** Rút hoàn toàn tuyên bố 'pp_ref_negative gây gấp 2–3 lần vi phạm bảo toàn F26' (`A07b`); đồng thời công bố sai lệch lịch sử tên gọi giữa `Gender-Identity Drop` gốc và `l1_interest Category` của v2.
- **Thay đổi so với ban đầu:** Thu hẹp cực mạnh về scope proxy metadata + rút overclaim `2-3×`, chuyển phần ngữ nghĩa bảo toàn danh tính/category sang `awaiting_human` (`88` items trong gói mù).
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Proxy `l1_interest` cho thấy mầm đánh đổi giữa tránh RefCopy và lệch danh mục, nhưng dữ liệu `88` ep có 8 ca đổi Home Decor và 68 `neg[0]` sai/thiếu nhãn nên không thể khẳng định tỷ lệ bảo toàn GT.
- **Quyết định nghiên cứu (`research_decision`):** **`needs_more_labels_or_evidence`** — Cần tách bạch biến đổi được yêu cầu (`Context Fit` đổi Home Decor không là lỗi) và lấy nhãn người bảo toàn từ `88` mục F26 trước khi kết luận.
- **Điều còn thiếu:** Nhãn người cho `E09_F26 (88)` tách `preservation_status` khỏi `category_field`, rồi chạy `import-labels -> recompute_only` trên bank đã khóa (`0` GPU).

### F27 — Visual Edit-Distance Cliff
- **Phát biểu chính xác:** Độ chính xác tụt dốc đơn điệu theo khoảng cách thị giác d_edit giữa ảnh gốc và ảnh đích; hướng dịch chuyển embedding lệch trực giao hoặc thừa/thiếu chuẩn độ dài.
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #4 / F4 (Group II: Edit Distance & Tangent Geometry) | Nguồn: R5 §2 (EDIR d>=0.50 -> 12.0%, 11.7x fail; PP d>=0.55 -> 47.0%, 19.5% ZeroPos10), R6 §3
- **Evidence ban đầu:** EDIR Q1->Q4 monotonic drop; v1 E01 `pos_ids[:10]` bị cắt làm lệch tangent cosine.
- **E/V tác động:** E01 (`100% positives`, `2D angle x mag_ratio`, `macro-by-query`), E03
- **Evidence hiện tại (v3):** v2 E01 sửa cắt 10 positives (tái sử dụng trọn vẹn trong v3): 15-model (trừ `dcnet` không có emb) EDIR `macro_mean_tangent_cos` med=`0.2372` (range [-0.0854, 0.3685]); BLIP-2 MaxSim `same_token_rate` trên multi-pos PP med=`2.60%`; bảng 2D `angle × mag_ratio` xác nhận hiệu năng rơi thảm khi đồng thời lệch góc hoặc dưới-chuẩn.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR 15 models with embeddings (`n=1,003`) + `dcnet` proxy ranks (`16` tổng); PP 16 models (`n=1,337`, 1,229 multi-pos); FIQ 16 models (`n=6,016`).
- **Phản chứng & giải thích cạnh tranh:** Đo khoảng cách d_edit dựa trên trọng tài CLIP là đo lường quan sát (correlational), đồng thời trên PP ảnh dài/xa mang thay đổi lớn tự nhiên khó hơn mà không chỉ do thuật toán.
- **Thay đổi so với ban đầu:** Chính xác hơn hẳn v1 sau khi bỏ cắt `pos_ids[:10]` (`macro tangent cos` EDIR tăng lên `0.2372` nhưng vẫn gần trực giao).
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Vách đá theo khoảng cách chỉnh sửa 2D (`angle × mag_ratio`) và hình học gần trực giao được xác nhận trên 100% positives toàn 3 benchmark.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Gắn chặt với bài toán cân bằng độ lớn vector dịch chuyển khi chỉnh sửa lớn mà không làm sụp nhận diện ngữ cảnh.
- **Điều còn thiếu:** Đã đo đủ cho E01 v2.

### F28 — BLIP-2 Blind Spot
- **Phát biểu chính xác:** Mô hình nền BLIP-2 (32 Q-Former tokens) trượt hàng loạt truy vấn mà CLIP đơn giản hơn lại giải đúng; cần phân biệt độ nhạy can thiệp tầng giữa Q-Former vs phân tán chú ý thị giác bởi I_ref (vốn cũng xuất hiện ở CLIP).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #6 / F6 (Group II: Q-Former Distraction / Visual Anchoring) | Nguồn: R5 §3 (`66` ca EDIR `0/10 BLIP-2 vs >=1/4 CLIP`, `40` PP, `374` FIQ), R6 §4.6
- **Evidence ban đầu:** 66 ca EDIR, 40 ca PP, 374 ca FIQ; EDIR Q4=13.5%.
- **E/V tác động:** V03 (`test_v03` + untouched `edir_v03_holdout` với native `Qformer.bert.encoder.layer[5]` hook & `seed=42` CIs), E04, E11, E05
- **Evidence hiện tại (v3):** V03 (v3, thống nhất **`seed=42`** khớp 100% `v03_mechanism_and_holdout_summary.json`, `0` TOST, `0` hiệu chỉnh đa bội FWER/FDR trên `8` contrasts × `2` cohorts × `3` models × `3` metrics): **(1) Hook một tầng `Qformer.bert.encoder.layer[5]` (`1/12` layers, `tokens 0:32`, `noop diff=0.00e+00`) — tách riêng từng model BLIP-2:** `conesep` `top4 - sham4`: `holdout ΔR@1 = +4.17 pp [+0.00, +8.35]` (6 rescues / 1 harm, Δmargin=+0.00013; nhạy ranh giới ở `seed=20261201`: `+4.17 pp [+0.81, +8.33]`), NHƯNG `test_v03` đảo dấu thành `-2.50 pp [-7.50, +2.50]` (3 res / 6 harm). `sprc` `top4 - sham4`: `holdout ΔR@1 = -1.67 pp [-5.83, +1.67]` (2 res / 4 harm; `top4 - baseline = -5.00 pp [-10.00, -0.83]`) và `test_v03 -0.83 pp [-5.00, +3.33]` (3 res / 4 harm). `gallery_token_score_order_ablation` (`A09a`) cũng không kết luận được (`conesep holdout +0.83 pp [-5.00, +5.83]`). **(2) `vis_zero` (báo đủ `FWS_R@1`, full `R@1`, `R@10`) — KHÔNG đặc hiệu cho BLIP-2:** `conesep` `test_v03`: `FWS +0.83 pp [-10.00, +11.67]`, `R@1 -32.50 pp [-41.67, -24.17]`, **`R@10 -93.33 pp [-97.50, -88.33]`**; `holdout`: `FWS +16.67 pp [+5.83, +26.67]`, `R@1 -17.50 pp [-25.00, -10.83]`, **`R@10 -93.33 pp [-97.50, -88.33]`**. `sprc` `test_v03`: `FWS +11.67 pp [+2.50, +21.67]`, `R@1 -30.83 pp [-39.17, -21.67]`, **`R@10 -68.33 pp [-75.83, -60.00]`**; `holdout`: `FWS +11.67 pp [+1.67, +20.83]`, `R@1 -27.50 pp [-36.67, -18.33]`, **`R@10 -64.17 pp [-72.50, -55.81]`**. **ĐỐI CHỨNG NON-QFORMER `clip4cir` (pure CLIP combiner) cho cùng mẫu hình `vis_zero`:** `holdout` `FWS +10.83 pp [+0.00, +20.83]`, `R@1 -25.00 pp [-33.33, -17.50]`, **`R@10 -71.67 pp [-79.17, -63.33]`**; `test_v03` `FWS +9.17 pp [-0.83, +19.17]`, `R@10 -90.00 pp [-95.00, -84.17]` (riêng stratum `blip_hit_clip_miss n=30` nhảy `FWS 0.00% -> 40.00% = +40.00 pp`, `R@10 -90.00 pp`). **(3) ROI masking:** `roi_oracle` cải thiện nhẹ margin (`sprc holdout Δmargin=+0.00133 [-0.00160, +0.00479]`), còn `roi_clip` (TargetPad mean `32.4` patches) đạt `conesep holdout Δmargin=-0.00003 [-0.00221, +0.00208]`.
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** `sprc`, `conesep` (BLIP-2) & `clip4cir` (CLIP đối chứng không Q-Former) trên `test_v03 (120)` và `edir_v03_holdout (120 scenes rời rạc, 28,645 gallery)`; bootstrap `seed=42` unadjusted 95% CIs.
- **Phản chứng & giải thích cạnh tranh:** Các giới hạn bắt buộc: (1) Can thiệp `top4` vs `sham4` có CI rộng vắt qua `0` (và `conesep` đảo dấu giữa hai cohort, ranh giới `+0.00 pp..+8.35 pp` tại `seed=42` vs `+0.81 pp..+8.33 pp` tại `seed=20261201`), lại **không có TOST equivalence test** và **không hiệu chỉnh đa bội FWER/FDR** -> đây là **chưa đủ lực thống kê / inconclusive** trước sham, TUYỆT ĐỐI không tuyên bố đồng nhất với sham; (2) Hook chỉ cắt `K=4/32` token khi suy luận tại **một tầng giữa `layer[5]`** (tầng `6..11` có thể định tuyến lại) nên không bác bỏ giả thuyết nghẽn 32-token Q-Former nói chung hay lúc huấn luyện; (3) Hiệu ứng `vis_zero` tăng `FWS_R@1` cũng xảy ra trên **`clip4cir` (không có Q-Former)** trong khi làm sập `R@10` `-64.17 pp..-93.33 pp` -> `vis_zero` phản ánh xung đột neo thị giác chung (`F02/F03`), KHÔNG phải cơ chế riêng của BLIP-2; (4) `test_v03` chứa 60/120 v1 (`A08`).
- **Thay đổi so với ban đầu:** Tách sạch các thành phần: (i) Xung đột neo ảnh `I_ref` (`vis_zero` tăng `FWS_R@1` nhưng sập `R@1` và `R@10` `-64.17 pp..-93.33 pp` trên **cả BLIP-2 lẫn CLIP `clip4cir`**) xác nhận độc lập trên `edir_v03_holdout`; (ii) Tác động cục bộ 1 tầng `layer[5] K=4` trước sham là underpowered/inconclusive (không tuyên bố đồng nhất, không dùng để bác bỏ toàn bộ giả thuyết Q-Former).
- **Trạng thái bằng chứng (`evidence_status`):** **`qualified`** — Đánh đổi `Scene@1/R@10` vs `FWS_R@1` dưới `vis_zero` tái lập trên 120 scene holdout sạch ở cả BLIP-2 lẫn CLIP `clip4cir` (không đặc hiệu BLIP-2); trong khi can thiệp `K=4` tại một tầng `Qformer.bert.encoder.layer[5]` cho CI rộng/đảo dấu trước sham (chưa đủ lực phân định, không phải bằng chứng tương đương hay bác bỏ tổng quát Q-Former).
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Cơ chế chú ý thị giác của I_ref chèn lấn edit văn bản cần được mổ xẻ riêng cho phần chênh lệch BLIP-2 vs CLIP (cross-attention nhiều tầng / gradient attribution / training-time bottleneck), tách khỏi nhiễu neo ảnh chung.
- **Điều còn thiếu:** Can thiệp đa tầng (`layer[5..11]` hoặc cross-attention routing toàn dải) có kiểm định TOST/FDR nếu muốn phân định cơ chế riêng của Q-Former so với CLIP.

### F29 — Pure Fusion Failure
- **Phát biểu chính xác:** Cơ chế fusion (nội tại đa phương thức) xếp hạng thua phép cộng điểm đơn phương thức muộn (`score_add`) ngay cả khi cả ảnh-đơn (I+) lẫn chữ-đơn (T+) cùng đúng (`I+ & T+ -> F-`).
- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** #6 / F6 (Group II: Fusion Degradation) | Nguồn: R5 §3 (`Q4 Pure Fusion Collapse` 13.5% EDIR), R6 §4.6
- **Evidence ban đầu:** v1 EDIR n=300 subset: `f29_cond` med=8.30%, `Acc(F)-Acc(B)` med=-4.00 pp.
- **E/V tác động:** E05 (recompute 48 JSONLs + minimal K=50 shortlist), V03, V07 GME `corpus_full (109,598)`, E04
- **Evidence hiện tại (v3):** **EDIR (28,645, n=1,003):** full-gallery `R@1` fusion THUA `score_add_dev` **14/16** model (`2/16` thắng, med `26.77%` vs `40.08%`; vs `score_add_50` `3/16` thắng); pairwise tái tính 16 models cho `f29_cond` med=`7.55%` (BLIP-2 `8.08%` vs non-BLIP-2 `4.17%`), fusion THUA `score_add_dev` trên 14/16 (`Δ med = -8.97 pp`; vs `add_50` `5/16` thắng, `Δ med = -3.69 pp`). Diagnostic shortlist `K=50` mới (v3) đo trực tiếp trên `clip4cir/conesep/sprc`: `fusion_top50` đạt `R@50 = 98.90% / 99.70% / 99.20%` (`11/3/8` misses), rerank trực tiếp tập top-50 này bằng `score_add_dev` nhảy `R@1` của `conesep` từ `25.12%` -> **`44.97%`** (`sprc` `36.19%` -> **`45.96%`**, `compat_dev` `47.56%`), bác bỏ phép nhân biên sai (`72.66% / 71.21%`) và rút `48.4%` (`A12_484`). **FIQ (15,415 / pair n=450):** full-gallery `ref_excluded R@10` fusion THẮNG `score_add_dev` **15/16** (`1` thua, med `50.50%` vs `46.25%`; vs `add_50` `16/16`); pairwise `f29_cond` med=`0.00%`, đạt `10W+3T/3L` (`+0.22 pp`; vs `add_50` `13W+3T/0L`, `+0.67 pp`). **PP (`corpus_full 109,598`, `n=1,337`):** trên full-gallery **`NoRef mAP@10`**, fusion THUA `score_add_dev` **10/16** (`6/16` thắng, med `0.1837` vs `0.1936`; `NoRef R@1` cũng `6/16` thắng / `10` thua; `raw mAP@10` `11/16`; vs `add_50` `NoRef mAP@10` `11/16`), TRONG KHI ở pairwise (`n=1,337`) fusion thắng `score_add_dev` **13/16** (`f29_cond` med=`1.43%`, `Δ med = +2.06 pp`; vs `add_50` `16/16`, `+4.56 pp`). **V07 GME-2B đối chứng hệ thống:** *(1) Tổng hợp vs `score_add_dev`:* đảo chiều dấu thắng/thua so với `score_add_dev` trên 3/3 benchmark (`multimodal > score_add_dev`: EDIR `38.38% vs 32.40%`, FIQ `44.17% vs 37.67%`, PP 109k `0.2249 vs 0.1674`; pairwise ΔAcc: EDIR `+2.69 pp`, FIQ `+1.33 pp`, PP 109k `+5.31 pp`, `PP corpus_full ΔNoRef mAP@10=+0.0575` — khác dàn 16 specialist). *(2) Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:* giảm mạnh so với dàn specialist (`7.55%` EDIR med), **nhưng VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** (EDIR `5/308 = 1.62%`, FIQ `1/327 = 0.31%`, PP 109k `6/589 = 1.02%`) — KHÔNG bị triệt tiêu hoàn toàn! *(3) Đồng chuẩn `corpus_full (109,598)`:* GME vẫn rơi mạnh `0.3497 -> 0.2249` và rerank `K=50` bằng `score_add_dev` đạt `29.92%` (vs tích biên sai `63.00%`).
- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** EDIR (n=1,003), FIQ (n=450 verified neg), PP (n=1,337 `corpus_full`), 16 specialist + GME-2B đồng chuẩn 109k.
- **Phản chứng & giải thích cạnh tranh:** CẢNH BÁO SCOPE (Prompt §11.1 L370/L374): (1) Fusion thua nặng ở **EDIR same-scene scoring** (full R@1 `14/16` & pairwise `14/16`, không thiếu candidate Top-50), thắng cả full (`15/16`) & pairwise trên FIQ, nhưng trên **PinPoint TUYỆT ĐỐI KHÔNG đồng nhất pairwise (`13/16` thắng) với full-gallery `NoRef mAP@10` (`10/16` THUA `score_add_dev`, `0.1837` vs `0.1936`)**; (2) V07 GME-2B khác scale 2B + pretrain đa nhiệm + instruction prompt (`A12_early_fusion_confound`), không chứng minh đơn thuần early-fusion, và dù `multimodal > score_add_dev` 3/3 benchmark thì `f29_cond = P(F- | I+, T+)` vẫn `> 0` cả 3/3 (EDIR `5/308 = 1.62%`, FIQ `1/327 = 0.31%`, PP 109k `6/589 = 1.02%`); (3) Rút dự báo `48.4%` vì không chạy pipeline riêng.
- **Thay đổi so với ban đầu:** Đo chính xác nhất từ trước đến nay: xác nhận `F29` là lỗi thuần scoring nội bộ trong cùng cảnh EDIR bằng `K=50` trực tiếp (0 ép positive, 0 bỏ miss) và đưa V07 GME về đúng protocol `109,598` trên PinPoint.
- **Trạng thái bằng chứng (`evidence_status`):** **`confirmed_in_scope`** — Lỗi F29 trên EDIR (chấm cặp và full-gallery `R@1` trong `Top-50` sẵn có) được tái xác nhận vững chắc trên panel 16 specialist CIR với đối chứng `same_score_control = 0.0`, trong khi hệ thống đối chứng generalist 2B (`V07 GME-2B`) đảo chiều dấu thắng/thua tổng hợp so với `score_add_dev` trên 3/3 benchmark (`multimodal > score_add_dev`) nhưng `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`7.55%` EDIR med) vẫn tồn tại `> 0` cả 3/3 (EDIR `5/308 = 1.62%`, FIQ `1/327 = 0.31%`, PP 109k `6/589 = 1.02%`) và vẫn sụt mạnh khi đồng chuẩn 109k.
- **Quyết định nghiên cứu (`research_decision`):** **`pursue_now`** — Trực tiếp chứng minh điểm nghẽn nằm ở hàm chấm điểm/trộn khi giữ đồng thời visual scene và fine edit — không phải lỗi truy hồi ứng viên ban đầu.
- **Điều còn thiếu:** Không dựng pipeline retrieve->rerank riêng ở đợt này (`deferred_out_of_scope`); mở hướng kiến trúc mới khắc phục early-fusion drift và late-scoring bias.
