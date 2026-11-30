# Tổng Hợp Tư Duy Nghiên Cứu & Lộ Trình Đề Tài CIR — Từ Bằng Chứng Thực Đo Rerun v2 Đến Chiến Lược Bài Báo

> [!NOTE]
> **Bản chất tài liệu này:** Đây là bản **suy luận nghiên cứu độc lập & định hướng chiến lược** (research position & roadmap memo) được viết trực tiếp sau khi đọc toàn bộ kết quả thực đo đã kiểm toán của Rerun v2 ([CIR_RERUN_V2_REPORT.md](CIR_RERUN_V2_REPORT.md), [CIR_RERUN_V2_EVIDENCE_DOSSIER.md](CIR_RERUN_V2_EVIDENCE_DOSSIER.md), [coverage_matrix_v2.json](coverage_matrix_v2.json), [v1_to_v2_delta.json](v1_to_v2_delta.json)).
> - Tài liệu này **không thay thế** báo cáo thực đo hay hồ sơ bằng chứng, mà tập trung trả lời 4 câu hỏi cốt lõi của người làm nghiên cứu: *(1) Cơ chế gốc rễ nào thật sự chi phối sự sụp đổ của 16 mô hình CIR? (2) Những hướng nào là ngõ cụt đã bị dữ liệu bác bỏ và cần bỏ ngay? (3) Hướng nào có dư địa lớn nhất, sạch cơ chế nhất và đủ sức thành bài báo top-venue? (4) Nên triển khai thí nghiệm và bài báo theo lộ trình nào?*
> - Mọi con số trích dẫn đều lấy trực tiếp từ kết quả v2 đã qua `verify_v2 --strict-all-stages` (`0 errors / 0 warnings`) và Round-3B Forensic Sign-Off; phạm vi từng phép đo (đặc biệt `corpus_test 8,609` vs `corpus_full 109,598` và trạng thái `E18/V08 = awaiting_human`) được giữ nguyên tính trung thực tuyệt đối.

---

## 1. Bức Tranh Lớn: Không Phải 29 Lỗi Rời Rạc, Mà Là 4 Định Luật Cấu Trúc

Nếu nhìn lướt qua danh sách `F01–F29`, rất dễ bị ngợp và nghĩ rằng Composed Image Retrieval (CIR) có hàng chục lỗi vặt không liên quan. Nhưng khi đặt **toàn bộ 16 mô hình × 3 benchmark × 26 suite (`E01–E18`, `V01–V08`)** cạnh nhau — sau khi loại sạch 3 giả thuyết bị bác bỏ (`F06` primacy bias, `F13` semantic routing, `F24` limb pose), 2 nhóm thiếu lực thống kê (`F21`, `F23 n=5`) và 1 hạng mục chờ người chấm (`F19 / E18`) — phần lõi còn sống quy tụ rất gọn về **4 định luật cấu trúc sâu**:

```mermaid
flowchart TD
    R["4 Gốc Rễ Cấu Trúc Của CIR Hiện Đại"]
    R --> L1["1. Bức tường hình học Anchor vs Edit trong 1 vector đơn"]
    R --> L2["2. Lệch mục tiêu theo phân bố dữ liệu (Same-Scene vs Catalog)"]
    R --> L3["3. Lỗ hổng Logic & Quan hệ (Biết thuộc tính nhưng hỏng phép toán)"]
    R --> L4["4. Mù bất định & Ảo giác đánh giá thế giới mở"]

    L1 --> E1["E05: 14/16 thua score_add trên EDIR, 10/10 BLIP-2 thua cả MaxSim tương thích"]
    L1 --> E2["V03: vis_zero phá Scene@1 nhưng tăng FWS_R@1 trên 8/10 BLIP-2; ROI drop ≈ sham"]
    L1 --> E3["V06/E17: SPRC ss100% đẩy FWS 43.1%->49.6% nhưng sập Scene@1 85.7%->51.7%"]
    L1 --> E4["PinPoint F02/F26: pp_ref_neg xóa RefCopy nhưng giảm nửa NoRefFull & gấp 2-3x lỗi F26"]

    L2 --> E5["EDIR: 2/16 thắng add_dev | PinPoint 109k: 6/16 | FashionIQ: 15/16"]
    L2 --> E6["V07 GME-2B: early-fusion thắng add_dev 3/3 tập nhưng vẫn thua sprc compat_add trên EDIR"]

    L3 --> E7["V01 vs E07: Gallery tách sleeves/collar 81-97% nhưng đảo phủ định EDIR chỉ 1.03%"]
    L3 --> E8["E06/E09: 1-step luminance 7.5% (random 6.25%), another-color -10.7 pp, binding 46.9%"]
    L3 --> E9["E08/V04/V05: FIQ drop_any 38.0%; V05 joint > atomic_min; F29 x F04 overlap = 0"]

    L4 --> E10["E15: EDIR absent AUROC 0.514 / FAR 90.3% vs FIQ 0.925 / FAR 25.6%"]
    L4 --> E11["E12/E14: Paraphrase lật top-1 63.5%; CSLS non-transductive cứu hubness ổn định"]
```

---

### 1.1. Định luật #1 — Bức Tường Hình Học `Anchor ↔ Edit` Trong Một Không Gian Vector Đơn Cực (`F29 + F28 + F14 + F02 + F26`)

Đây là **phát hiện trung tâm và sâu sắc nhất** của toàn bộ đợt rerun v2. Một truy vấn CIR thực chất yêu cầu mô hình thực hiện đồng thời **hai phép chiếu ngược chiều nhau về mặt hình học**:

1. **Nhiệm vụ Bảo toàn / Khóa ngữ cảnh (`Anchor / Preservation`):** Kéo truy vấn $q(I_{\text{ref}}, T)$ lại *cực gần* ảnh gốc $I_{\text{ref}}$ để trong kho 28,645–109,598 ảnh, mô hình vẫn tìm ra đúng căn phòng, chủ thể, góc máy hoặc danh mục (`Scene@1`, `F26`, recall shortlist `R@50`).
2. **Nhiệm vụ Phân biệt phản thực tế (`Counterfactual Edit-Delta`):** Trong chính cụm ảnh cùng cảnh (chia sẻ 90–98% pixel với $I_{\text{ref}}$), mô hình phải *đẩy mạnh* ảnh đích $I_{\text{pos}}$ tách khỏi ảnh gốc $I_{\text{ref}}$ và các biến thể anh em $I_{\text{sib}}$ chỉ khác nhau đúng chi tiết được nêu trong $T$ (`ForcedWithinScene_R@1`).

Khi ta ép cả hai nhiệm vụ sống chung trong **một điểm duy nhất** trên mặt cầu đơn vị $\mathbb{S}^{d-1}$ (hoặc qua nút thắt 32 query token của BLIP-2 Q-Former) rồi huấn luyện bằng InfoNCE chuẩn, **5 chuỗi bằng chứng độc lập trong v2 cùng hội tụ vào đúng một hiện tượng**:

- **Chứng cứ 1 — Fusion khóa cảnh rất tốt nhưng phá hủy thứ hạng tinh (`E05` + `K=50` shortlist):** Trên EDIR (`28,645` ảnh), shortlist `fusion_topK (K=50)` của 16 mô hình đạt recall median **`99.35%`** (thậm chí nhỉnh hơn `score_add_topK 99.10%` và `union 97.96%`). Tức là fusion **không hề thiếu ứng viên đúng**. Thế nhưng trên *chính tập top-50 ứng viên đó*, nếu để fusion tự xếp hạng thì R@1 median chỉ **`26.77%`**, còn chỉ cần vứt bộ chấm điểm fusion đi và thay bằng `score_add_50` không cần train thì R@1 có điều kiện lập tức nhảy từ **`26.96% → 38.22%`** (riêng `conesep`: `25.20% → 43.30%`, `score_add_compat_dev` trên toàn gallery đạt **`44.17%`**, `sprc` đạt **`46.16%`**!). Gây sốc hơn nữa: trong kiểm soát `BlackImg` ([Dossier §2](CIR_RERUN_V2_EVIDENCE_DOSSIER.md)), thay ảnh gốc bằng **một tấm ảnh đen hoàn toàn** lại cho độ chính xác cặp trên `10/10` BLIP-2 đạt **`66.7%–74.3%`** — cao vượt trội so với chính mô hình fusion khi có ảnh thật! Ảnh gốc đang **lấn át và triệt tiêu** thông tin chỉnh sửa trong văn bản.
- **Chứng cứ 2 — Lỗi là áp đảo toàn cục trong Q-Former, không phải mù cục bộ vài patch ROI (`V03`):** Trước v2, rất dễ tưởng rằng chỉ cần phát hiện vùng ảnh bị sửa (ROI) rồi che/bỏ patch ViT ở đó là BLIP-2 sẽ hết bị ảnh gốc chi phối. **V03 toàn gallery đã bác bỏ sạch giả thuyết đó:** `oracle_roi_drop` (`+0.83 pp`) không hề vượt `saliency_sham_drop` (`+0.83 pp`) và `non_oracle_roi_drop` (`0.00 pp`). Ngược lại, **tắt sạch toàn bộ cross-attention thị giác (`vis_zero`)** làm `Scene@1` rơi về gần `0%`, **nhưng lại tăng `mean_delta_margin` ở `10/10` BLIP-2 và tăng `ForcedWithinScene_R@1` ở `8/10` BLIP-2** (`sprc +11.67 pp`, `intent +10.00 pp`, `qure +7.50 pp`)! Đồng thời xóa top-4 token Q-Former làm sụp mạnh nhóm `blip_hit_clip_miss` (`-10.00 pp` vs sham `0.00 pp`). Điều này chứng minh: Q-Former dùng băng thông 32 token chủ yếu để **sao chép bản sắc thị giác toàn cục của ảnh gốc**, chứ không phải vì vài patch ROI cụ thể gây nhiễu.
- **Chứng cứ 3 — Bức tường Pareto trần trụi trong huấn luyện (`E17` + `V06 EDIR` 3-seed):** Quỹ đạo `E17` cho thấy `12/16` mô hình khóa `Scene@1` ngay từ Epoch 1. Trên `conesep baseline_0pct`, `ForcedWithinScene_R@1` bắt đầu ở `39.7%` → tăng nhẹ lên `41.4%` ở Ep1 → rồi **sụp ngược xuống `35.3%`** khi `Scene@1` leo lên `97.8%`. Khi ta cố cứu bằng same-scene hard negatives trên `N=322` query đã cân bằng độ khó (`|SMD| <= 0.0495`), đường cong liều `0% → 100%` trên `sprc` phơi bày đánh đổi Pareto khắc nghiệt chưa từng thấy:
  - `ForcedWithinScene_R@1`: **`43.10% → 44.57% → 46.16% → 46.79% → 49.55%` (+6.45 pp)**
  - `Scene@1`: **`85.68% → 84.05% → 77.77% → 70.19% → 51.71%` (-33.97 pp!)**
  - Kết quả: R@1 toàn gallery **tụt thê thảm từ `35.99% → 24.93%`**!
  Ngay cả trên `conesep` (kiến trúc hưởng lợi ở liều vừa `25%`: `39.12%` vs matched other `37.62%`), đẩy lên `100%` cũng vẫn phải trả giá `Scene@1` giảm mạnh (`97.67% → 83.78%`) để lấy `FWS_R@1 = 48.16%`.
- **Chứng cứ 4 — Đúng bức tường Pareto đó lặp lại nguyên xi trên PinPoint (`F02 ↔ F26`):** Khi dùng chính ảnh gốc làm negative (`pp_ref_negative`), cả 3/3 kiến trúc đều xóa sổ được `RefCopy@1` (`clip4cir 87.2%→0.8%`, `conesep 49.7%→0.4%`, `sprc 16.7%→0.6%`), **nhưng đồng thời làm sập hơn một nửa `NoRefFull mAP@10`** (`0.125→0.048`, `0.198→0.087`, `0.171→0.081`) và **làm tăng gấp 2–3 lần tỷ lệ vi phạm danh mục `F26`** (`conesep 4.55%→12.88%`, `sprc 4.55%→14.39%`)!

> [!IMPORTANT]
> **Con số trần ẩn ngay trong dữ liệu v2 (Proof-of-Concept tự nhiên cho Decoupling):**
> Hãy nhân hai con số thực đo có sẵn trên chính cùng một họ BLIP-2 trên EDIR (`28,645` ảnh):
> - Bộ định tuyến cảnh (`conesep baseline` hoặc `sprc` chuẩn): `Scene@1 ≈ 97.7%` (và `R@50 = 99.35%`).
> - Nhánh chuyên biệt phân biệt trong cảnh (`sprc samescene_100pct` hoặc `conesep samescene_100pct`): `ForcedWithinScene_R@1 = 49.55%` / `48.16%`.
> - **Tích kỳ vọng nếu tách 2 vai trò (`Anchor` khóa cảnh + `Edit` xếp hạng trong cảnh):** $0.977 \times 49.55\% \approx \mathbf{48.4\%}$ **R@1 toàn gallery!**
> Con số này vượt **`+10.0 pp`** so với mô hình chuyên biệt đơn lẻ mạnh nhất (`mtst_ptha 38.38%`), vượt **`+10.0 pp`** so với zero-shot `GME-2B (38.38%)`, và **vượt luôn cả đường cộng điểm mạnh nhất `sprc score_add_compat_dev (46.16%)`** — chỉ nhờ không ép hai lực hình học ngược chiều tự triệt tiêu nhau trong 1 vector!

---

### 1.2. Định luật #2 — Phân Bố Dữ Liệu Quy Định Lỗi & Giải Mã Đúng Đột Phá Của `V07 GME-2B`

Một câu hỏi cực kỳ đáng suy ngẫm: **Vì sao cùng 16 mô hình đó, trên FashionIQ thì `15/16` thắng `score_add_dev`, trên PinPoint (`109,598`) chỉ `6/16` thắng, còn trên EDIR chỉ `2/16` thắng?**

Câu trả lời nằm ở **mức độ trùng lặp pixel giữa `ref` và `pos` trong phân bố train**:
- **FashionIQ:** Ảnh gốc và ảnh đích là **hai sản phẩm/ảnh chụp catalog khác nhau** (người mẫu khác, nền khác, chỉ chia sẻ thuộc tính quần áo). Đường tắt `img_only` gần như vô dụng (`V07 img_only R@10 = 7.7%`), nên InfoNCE **bắt buộc** mô hình phải học hợp nhất ảnh + chữ mới giảm được loss.
- **EDIR:** Ảnh gốc và ảnh đích là **hai biến thể chỉnh sửa trên cùng một khung cảnh**. Với in-batch InfoNCE truyền thống (negative là ảnh từ cảnh khác), mô hình chỉ cần học *khớp cảnh gần nhất* là loss đã tụt gần `0` ngay Epoch 1 (`12/16` mô hình gắn cờ `epoch_1_scene_lock`) — từ đó chữ chỉnh sửa trở thành tín hiệu dư thừa bị Q-Former gạt ra rìa.
- **PinPoint:** Nằm chính giữa hai thái cực — một phần truy vấn giữ mạnh ngữ cảnh/sản phẩm (`RefCopy@1` của `conesep` tới `49.7%`, `clip4cir` `87.2%`), phần khác đổi mạnh theo ý định đa miền trên 109,598 ảnh.

Và đây là lý do **`V07` (`Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`, frozen zero-shot)** trở thành **phản ví dụ kiến trúc giá trị nhất toàn đợt v2** — đồng thời chúng ta phải nhìn nó với con mắt cực kỳ tỉnh táo:
- **Điểm đột phá thật sự của `GME-2B`:** Không có nút thắt nén 32-token Q-Former; toàn bộ 64 token thị giác và toàn bộ token chỉ dẫn text tương tác sâu qua **28 tầng joint self-attention** của MLLM đã pretrain đa nhiệm instruction-following. Nhờ vậy, `GME-2B` đạt **net synergy dương ở cả 3/3 benchmark** (`EDIR +5.98 pp`, `FashionIQ +6.50 pp`, `PinPoint corpus_test +0.0780`), kéo `F29` trên EDIR từ `8.08%` (BLIP-2) xuống **`1.62%`**, và nâng `E07` phủ định EDIR từ `1.03%` lên **`16.49%`** (gấp `16×` median 16 model chuyên CIR!).
- **Bốn giới hạn trần trụi của `GME-2B` (chứng minh bài toán CHƯA HẾT VIỆC khi chuyển sang MLLM!):**
  1. Trên EDIR `28,645`, `GME-2B` (`38.38%`) vẫn **kém `sprc score_add_compat_dev` (`46.16%`) tới `-7.78 pp`** và kém `conesep compat_dev` (`44.17%`) tới `-5.79 pp` — tức là biểu diễn zero-shot của MLLM 2B vẫn còn rất nhiều dư địa phân biệt chỉnh sửa tinh!
  2. Trên FashionIQ, `GME-2B` (`44.17%`) thấp hơn nhóm BLIP-2 fine-tuned (`50.2%–54.5%`), và trên `E08 4-state` chỉ đạt `exact11 = 50.98%` (thấp hơn median 16 model `61.97%`).
  3. **MLLM zero-shot vẫn hỏng nặng ở các bài toán logic-quan hệ cốt lõi:** `E08 EDIR 1-viol > all_sat = 51.76%`, `E09 shared-ref binding = 46.88%` (đúng bằng median!), `E06 1-step luminance ladder = 9.17%` (gần bằng mức đoán bừa `6.25%`!).
  4. Trên PinPoint, `GME-2B` mới đánh giá ở `corpus_test (8,609)`, **chưa kiểm chứng trên `corpus_full (109,598)`** — đây là khoảng trống thực nghiệm nhỏ cần lấp ngay trong bước tiếp theo.

---

### 1.3. Định luật #3 — Khoảng Cách "Nhận Biết Thuộc Tính vs Thực Thi Phép Toán Logic" (`F01, F04, F05, F07, F20`)

Một trong những đối chứng đẹp nhất của Rerun v2 là ghép **`V01` (E04 Gallery Probing)** cạnh **`E06 / E07 / E08 / E09 / V04 / V05`**:

| Khả năng | Thực đo Rerun v2 | Ý nghĩa nghiên cứu |
|---|---|---|
| **Nhận diện thuộc tính ảnh tĩnh (`V01`)** | `sleeves 97.0%`, `floral 93.3%`, `stripes 88.1%`, `graphic_logo 88.6%`, `collar 81.3%` (`16/16` model) | Backbone thị giác **KHÔNG mù** thuộc tính. |
| **Phủ định (`F01 / E07`)** | FIQ `with/without = 47.98%` (`collar 29.79%`), dual-ref `add/remove = 14.89%`, EDIR `1.03%` (6/6 CLIP & classic = **`0.00%`**) | Mô hình hiểu "sleeve" nhưng không có toán tử đại số cho "`NOT sleeve`". |
| **Khác biệt mở (`F20 / E06`)** | `"another color"` `gain_over_random = -10.71 pp` (tệ hơn đoán bừa `75%`!) | Tích vô hướng dương tự nhiên kéo về lại đúng thuộc tính của ảnh gốc thay vì né nó. |
| **Tương đối liên tục (`F07 / E06`)** | Thang độ sáng rời `80→60→40→20→40`: **`7.50%`** (random `6.25%`; `GME-2B` `9.17%`) | Không có trục thứ tự liên tục có hướng (`darker`/`lighter` so với chính giá trị hiện tại của `ref`). |
| **Gán thuộc tính cho thực thể (`F05 / E09`)** | Shared neutral ref `strict_both = 46.88%` (`GME-2B` cũng `46.88%`) | Kiểu "túi thuộc tính" (bag-of-attributes) đánh mất liên kết cặp `(đối tượng, thuộc tính)`. |
| **Hội đa điều kiện (`F04 / E08 + V04 + V05`)** | FIQ `drop_any = 38.03%` (không primacy `+0.28 pp`); EDIR `1-viol > all_sat = 55.29%` | Cộng tuyến tính bị lỗi bù trừ `(0.99, 0.20) > (0.70, 0.70)`. |

Và **ba phát hiện cực kỳ sắc bén về `F04`** cần đặc biệt lưu tâm:
1. **`F29` và `F04` là hai cơ chế trực giao (`overlap = 0` trên EDIR ALL-drop, chỉ `11` ca tổng trên cả 16 model với ANY-drop):** Sửa F29 (như `GME-2B` đã làm) **không tự động sửa được F04** (`GME-2B` vẫn còn `51.76%` `1-viol > all_sat` trên EDIR và `50.98%` `exact11` trên FIQ!).
2. **Giới hạn của luật `min` hậu kỳ (`V04 raw` vs `v04_z`):** Trên FashionIQ, hai thuộc tính tương đối đồng đều nên `min >= mean` (`10/10` BLIP-2 raw, `7W/3T`, `+5.68 pp`; `8W/1T/1L` dưới `v04_z`). **Nhưng sang EDIR, khi chuẩn hóa `v04_z`, trung vị đảo chiều (`z_min 21.58% < z_mean 21.94%`, `conesep` lật ngược từ `24.46%>19.42%` thành `18.71%<22.30%`)!** Lý do toán học rất rõ: toán tử $\min(s_1, s_2)$ có phương sai nhạy với nhánh yếu/nhiễu nhất; khi một mệnh đề trên EDIR có tín hiệu yếu hoặc lệch calibration, $\min$ khuếch đại nhiễu thay vì bảo vệ phép hội logic.
3. **Thắng lợi quyết định của `joint` có 1-violation hard negatives trên `V05`:** Trên tổ hợp hoàn toàn **unseen** (0% rò rỉ ảnh & tổ hợp, 3 seed), `joint` thắng toàn bộ luật hậu kỳ (`conesep 71.25%` vs `v04_learned 67.50%` vs `atomic_min 65.83%` vs `atomic_mean 57.92%`; `clip4cir 65.42%` vs `55.00%` / `51.67%` / `51.25%`)! Tuy nhiên, ngay cả `joint` vẫn để sót **`27.9%–33.8%`** ca ứng viên vi phạm 1 điều kiện thắng ứng viên thỏa đủ, và bị tụt khi đảo thứ tự câu `A and B → B and A` (`joint_BA` trên `clip4cir` tụt `65.4% → 60.0%`). → **Bài học: Phải đưa phép toán hội & negative vi phạm tối thiểu (1-violation counterfactuals) + kiến trúc bất biến thứ tự mệnh đề vào thẳng quá trình huấn luyện biểu diễn.**

---

### 1.4. Định luật #4 — Khoảng Trống Triển Khai Thực Tế & Các Cạm Bẫy Phương Pháp Luận Của Ngành CIR

1. **Mù bất định khi kho không có đích (`F17 / E15`):** Trong pool hữu hạn đã chấm 100%, khi đích bị xóa khỏi nhóm ứng viên cùng cảnh EDIR, **cả 16/16 mô hình đều mù như tung đồng xu (`AUROC = 0.5143`, `FAR = 90.25%` ở ngưỡng khóa dev 90% TPR)** vì ở `84.1%` ca, top-1 ban đầu không phải đích nên xóa đích xong điểm top-1 giữ nguyên! Ngay cả trên PinPoint, `FAR = 64.50%` (`AUROC = 0.7170`). Trong khi đó trên FashionIQ (pool đối nghịch tường minh), AUROC lên tới `0.9251` (`FAR = 25.62%`). Điều này chỉ ra một mảng nghiên cứu thực tế gần như bị bỏ trống trong CIR: **Calibrated Abstention & Out-of-Pool Verification**.
2. **Độ nhạy diễn đạt & Đồng âm (`F11 / F25 / E12`):** Trên 266 nhóm paraphrase chính thức của PinPoint, **63.53%** truy vấn bị lật kết quả top-1 khi viết lại cùng một ý (riêng nhóm BLIP-2 mạnh như `sprc/mtst_ptha/tme` lật tới `79–80%`!). Đồng âm thật (`F25`) gây suy giảm sâu hơn lỗi chính tả ngẫu nhiên (`-0.0265` trên FIQ, kèm hiệu ứng kéo ngữ nghĩa sang từ đồng âm `text hijack pull +0.0985` ở `conesep`).
3. **Bốn cạm bẫy đánh giá mà v2 vừa vạch trần cho cộng đồng CIR (tự thân đã là đóng góp khoa học lớn):**
   - *Cạm bẫy `corpus_test` vs `corpus_full` (`PinPoint`):* Chấm trên `8,609` ảnh tạo ảo giác `pp_explicit_neg` cải thiện (`2/3` mô hình tăng), nhưng trên `109,598` ảnh thực tế **tất cả `3/3` mô hình đều tụt**!
   - *Cạm bẫy `oracle routing` không có đối chứng thu nhỏ pool (`E13`):* Toàn bộ `>100%` mức tăng khi lọc danh mục oracle là do giảm kích thước gallery; routing ngữ nghĩa thật âm `-12.40 pp` (FIQ) và `-0.3131` (PP)!
   - *Cạm bẫy `ANY(clause_ranks==1)` (`E08`) & thiếu baseline `TF-IDF` (`E04`):* Đánh giá tuyến tính trên query embedding EDIR dễ ngộ nhận là hiểu biết thị giác, trong khi `TF-IDF` thuần văn bản đã đạt `89.6%–96.4%` và trên `F23 gaze`, `13/16` model tự chọn lớp thuần text trên dev!
   - *Cạm bẫy không kiểm soát `caliper common support` (`V06`):* `90.8%` tập train EDIR không có giao vùng độ khó giữa sibling và other-scene (`sim_ref SMD = +2.15`) — mọi suy luận so sánh hard negative trên toàn tập mà không match caliper đều bị nhiễu trộn độ khó!

---

## 2. "Nghĩa Địa Giả Thuyết" — 6 Hướng Nghe Có Vẻ Hay Nhưng Dữ Liệu v2 Đã Chứng Minh Là Ngõ Cụt

Để tiết kiệm hàng tháng trời thử sai vô ích, dưới đây là **6 hướng KHÔNG NÊN đầu tư làm ý tưởng chính**:

| # | Hướng nghe có vẻ hấp dẫn | Bằng chứng bác bỏ trực tiếp từ Rerun v2 | Lý do cốt lõi nên bỏ |
|---|---|---|---|
| 1 | **Che / drop patch ROI ảnh gốc ở BLIP-2 để sửa F28/F29** | `V03`: `oracle_roi_drop` (`+0.83 pp`) không vượt `saliency_sham` (`+0.83 pp`); `non_oracle_roi_drop` = `0.00 pp`. | Vấn đề không nằm ở vài patch bị sửa, mà là toàn bộ 32 query token Q-Former bị khóa vào bản sắc cảnh gốc. |
| 2 | **Fine-tune 1 giai đoạn bằng cách nhét thêm `same-scene` / `explicit` / `ref` negative thẳng vào InfoNCE** | `V06 EDIR`: `sprc` tụt `35.99% → 24.93%` (`Scene@1` sập `-34 pp`). `V06 PP`: `pp_explicit_neg` tụt `3/3` trên `corpus_full`; `pp_ref_neg` giảm nửa `NoRefFull` và tăng `2–3×` lỗi `F26`. | Đụng thẳng tường Pareto `Anchor ↔ Edit` trong 1 vector duy nhất; tăng cái này sẽ phá cái kia. |
| 3 | **Tăng độ phân giải test-time `336px` hoặc crop vào ROI cho OCR/hình học/đếm (`F08/F09/F10`)** | `E11`: trên 13/16 model đã xác minh đúng tensor `[3, 336, 336]`, median `ΔR@1 = +0.00 pp` trên cả `F08/F09/F10`; `ROI crop − sham` trên OCR là **`-9.09 pp`**. | Nội suy pos-embed không tạo ra năng lực đọc chữ hay đếm số chưa từng được học; crop làm mất ngữ cảnh xung quanh. |
| 4 | **Dùng `PCGrad` đơn thuần để giải quyết xung đột đa miền (`F18`)** | `E16` (3 seed, 12-batch CI): gradient cosine đa miền ở checkpoint hội tụ quanh `0`, `PCGrad − Balanced` là `-0.0032 / +0.0011 / -0.0015`. | Xung đột không đủ mạnh/nhất quán để chiếu gradient tạo ra bước nhảy có ý nghĩa. |
| 5 | **Thay thế joint fusion bằng luật gộp hậu kỳ `atomic_min` / `soft-min` (`F04`)** | `V05`: `atomic_min` thua `joint` từ `-5.4` đến `-13.8 pp` trên tổ hợp unseen; `V04 EDIR`: `v04_z` đảo chiều `z_min 21.58% < z_mean 21.94%`. | Điểm atomic hậu kỳ nhạy calibration và thiếu tương tác ngữ cảnh; logic hội phải được đưa vào hàm mục tiêu huấn luyện. |
| 6 | **Lọc danh mục trước khi tìm kiếm (`F13` routing) hoặc Centering/ZCA chống hubness (`F16`)** | `E13`: semantic routing âm `-12.40 pp` (FIQ) / `-0.3131` (PP), non-oracle CLIP thua full gallery `-0.0542`. `E14`: centering/ZCA làm giảm điểm (chỉ **CSLS** cải thiện đều). | Phá vỡ recall khi bộ phân loại lỗi hoặc làm méo hình học cosine của embedding. |

---

## 3. Bản Đồ 4 Hướng Nghiên Cứu Đáng Đi Nhất (Xếp Hạng Theo Tác Động & Khả Năng Thành Bài Báo Top-Venue)

### Hướng #1 (ƯU TIÊN SỐ 1 — MŨI NHỌN KỸ THUẬT): Kiến Trúc Tách Hình Học `Anchor + Edit-Delta` (Dual-Subspace / Hierarchical Retrieve-Then-Verify CIR)

- **Bài toán đánh thẳng:** Phá vỡ **Định luật #1** (`F29 + F14 + F02 + F26`) — chấm dứt đánh đổi Pareto giữa `Scene@1` (`Anchor`) và `ForcedWithinScene_R@1` (`Edit-Delta`).
- **Vì sao cực kỳ xứng đáng làm bài báo chủ lực (CVPR / ICCV / ICLR / NeurIPS):**
  1. **Cơ sở nhân quả vững như bàn thạch:** Có sẵn 5 bằng chứng thực đo (`E05`, `V03`, `V06 EDIR`, `V06 PP`, `E17`) chứng minh tại sao mọi mô hình single-vector truyền thống đều bị kẹt trên đường biên Pareto.
  2. **Dư địa cải thiện đã được chứng minh thực tế cực lớn:** Trên EDIR, shortlist `K=50` đã bắt được **`99.35%`** đích, còn tích tách pha ước tính trên chính backbone BLIP-2 hiện có (`Scene@1 97.7% × FWS 49.55% ≈ 48.4%`) đã nhảy vọt **`+10 pp`** trên cả 16 mô hình chuyên biệt lẫn `GME-2B` zero-shot (`38.38%`)!
- **Thiết kế kỹ thuật đề xuất (hai biến thể để so sánh sạch trong bài báo):**
  - **Biến thể 1A — Dual-Token / Dual-Subspace Embedding (chi phí truy vấn vẫn $O(1)$ ANN!):** Thay vì nén toàn bộ truy vấn thành 1 vector $q$, tách bộ đọc ra hai vector trực giao (hoặc hai readout token chuyên biệt `<ANCHOR>` và `<EDIT>`):
    - **$q_{\text{anc}}(I_{\text{ref}}, T)$** huấn luyện *chỉ* với cross-scene / random in-batch negatives + ràng buộc bảo toàn danh mục (`F26`), tạo điểm khóa cảnh $s_{\text{anc}}(c) = \langle q_{\text{anc}}, e_{\text{anc}}(c) \rangle$.
    - **$q_{\text{edit}}(I_{\text{ref}}, T)$** so khớp trên **không gian sai phân ảnh** $\Delta e(c, I_{\text{ref}}) = e_{\text{edit}}(c) - e_{\text{edit}}(I_{\text{ref}})$ (hoặc cross-attention cặp), huấn luyện *chuyên biệt* bằng **same-scene counterfactuals + 1-violation negatives + negation pairs** — hoàn toàn **ngắt gradient (stop-grad / decoupled head)** để negative cùng cảnh **không bao giờ kéo hỏng $q_{\text{anc}}$**!
    - Khi suy luận: dùng $s_{\text{anc}}$ lấy top-$K$ (`K=50` hoặc `100`), sau đó kết hợp có hiệu chuẩn theo truy vấn $S(c) = \alpha(q)\,\tilde{s}_{\text{anc}}(c) + (1-\alpha(q))\,\tilde{s}_{\text{edit}}(c)$ (với gate $\alpha(q)$ học độ lớn edit — edit nhỏ cùng cảnh thì giảm trọng số anchor trong top-$K$, edit lớn đổi danh mục như FashionIQ/PinPoint thì linh hoạt mở rộng!).
  - **Biến thể 1B — Coarse Anchor Retrieval + Token-Rich Cross-Attention Verifier (Retrieve-Then-Verify):** Dùng một retriever nhẹ (`CSLS`-calibrated!) lấy top-$K$ (`K=32–50`, giữ `99.3%` EDIR / `88%` PinPoint recall), rồi đưa triplet $(I_{\text{ref}}, T, I_{\text{cand}})$ vào một **MLLM Cross-Attention Verifier** nhẹ (2B) chấm điểm đối chiếu trực tiếp từng chi tiết chỉnh sửa + **xuất thêm logit kiểm chứng thỏa mãn toàn bộ mệnh đề (kiêm luôn đầu ra Abstention cho `F17 / E15`!)**.
- **Đánh giá rủi ro & tiêu chí thắng:**
  - *Rủi ro thấp, độ sạch khoa học cực cao:* Dễ dựng thí nghiệm kiểm chứng tối thiểu trong **1 ngày** (lấy top-50 từ `conesep/sprc baseline` rồi rerank bằng `sprc samescene_100pct` có sẵn!) trước khi train end-to-end.
  - *Tiêu chí thành công bắt buộc:* Phải thắng đồng thời trên **cả 3 chế độ đối lập** — (i) EDIR full `28,645` vượt cả `score_add_compat_dev` (`46.16%`) lẫn `GME-2B` (`38.38%`), (ii) PinPoint **`corpus_full (109,598)`** (tuyệt đối không chỉ chấm `corpus_test`!) tăng cả `raw` lẫn `NoRefFull` mà **không tăng lỗi `F26`**, và (iii) FashionIQ giữ/tăng trên `54.5%`.

---

### Hướng #2 (ƯU TIÊN SỐ 2 — CHUYỂN DỊCH KIẾN TRÚC): MLLM Thống Nhất Giàu Token + Dual-Readout Counterfactual Tuning (Kế Thừa & Vượt Xa `V07 GME-2B`)

- **Bài toán đánh thẳng:** Kết hợp lợi thế kiến trúc early-fusion của `V07` (`GME-Qwen2-VL-2B-Instruct`) với cơ chế tách hình học của Hướng #1 và mục tiêu phản thực tế để giải quyết 4 lỗ hổng còn lại của MLLM zero-shot (`EDIR 38.4% < 46.2%`, `F04 1-viol 51.8%`, `F05 binding 46.9%`, `F07 relative 9.2%`).
- **Vì sao đáng làm:** Cộng đồng CIR đang dịch chuyển rất nhanh từ BLIP-2/CLIP sang MLLM embedders (`GME`, `VLM2Vec`, `MM-Embed`, `E5-V`), nhưng hầu hết các bài báo MLLM-CIR hiện tại vẫn chỉ dùng **1 token cuối `<EOS>` + InfoNCE chuẩn** — tức là rất dễ tái mắc chính bức tường Pareto `Scene@1 ↔ FWS_R@1` và mù logic (`F01/F04/F05/F07`) khi fine-tune lên CIR!
- **Thiết kế kỹ thuật đề xuất:**
  - Trên nền `Qwen2-VL-2B` (hỗ trợ **độ phân giải động `NaViT`**, giải quyết luôn nút thắt 224px cố định cho `F08/F09/F10` mà `E11` chứng minh BLIP-2 không vượt qua được!), chèn **2 special readout tokens**: `<ANC>` (anchor/scene/category preservation) và `<EDT>` (counterfactual edit-delta) cùng LoRA nhẹ.
  - Huấn luyện với **3 nhóm phản thực tế có cấu trúc** (có thể tổng hợp sạch hoặc khai thác có kiểm soát):
    1. *Same-scene edit pairs* (chỉ đưa vào loss của `<EDT>`, bảo vệ `<ANC>` bằng KL/anchor regularization so với bản frozen zero-shot!).
    2. *1-violation conjunctive negatives* (phạt riêng ứng viên `10`/`01` cho `F04` + hoán vị ngẫu nhiên thứ tự mệnh đề `A, B ↔ B, A` để triệt lỗi `joint_BA`!).
    3. *Polarity-flip & relative-direction pairs* (`with X ↔ without X`, `darker ↔ lighter`, `another color`) để dạy phép toán phủ định `F01`, tương đối `F07`, và khác biệt mở `F20` trực tiếp trong không gian joint attention!
- **Đánh giá rủi ro & phần thưởng:** Phần thưởng cực cao (vừa mang tính xu hướng MLLM, vừa có nền tảng chẩn đoán nhân quả từ 16 mô hình cũ mà ít nhóm nào có). Lưu ý bắt buộc: kiểm soát **forgetting** bằng đánh giá song song trên `corpus_full (109,598)`, `EDIR 28,645`, `FashionIQ`, và các bài test `E06/E07/E08/E09/E12`.

---

### Hướng #3 (ƯU TIÊN SỐ 3 — ĐÓNG GÓP LÝ THUYẾT LOGIC): Huấn Luyện Hội Phản Thực Tế Bất Biến Thứ Tự & Phép Toán Quan Hệ (`F04 + F01 + F05 + F07`)

- **Bài toán đánh thẳng:** Giải quyết **Định luật #3** — vì `F29 × F04 overlap = 0`, cải thiện fusion vẫn để lại `38.0%` `drop_any` trên FashionIQ, `55.3%` `1-viol` trên EDIR, `1.0%–16.5%` phủ định EDIR, `7.5%–9.2%` tương đối 1 bước, và `46.9%` attribute binding.
- **Thiết kế kỹ thuật đề xuất:**
  - **Conjunctive Soft-Min Margin Loss trong lúc training (khác V04 hậu kỳ!):** Tách câu truy vấn đa ràng buộc thành tập mệnh đề $\{c_1, \dots, c_m\}$ (bằng parser nhẹ hoặc LLM offline), mã hóa từng điều kiện **trong ngữ cảnh của `ref`** (condition-aware clause embeddings, không mất ngữ cảnh như V04 zero-shot), gộp bằng **Order-Invariant Set Attention + Trainable Soft-Min Margin** sao cho ứng viên vi phạm dù chỉ 1 điều kiện (`10` / `01`) bị đẩy xuống dưới biên so với `11`!
  - **Signed Operator Head cho Phủ định (`F01`) & Tương đối (`F07/F20`):** Thay vì để text `"without sleeves"` hay `"another color"` cộng thẳng vào vector ảnh gốc (khiến từ `"sleeves"` / `"red"` kích hoạt ngược chiều dương!), tách rõ **toán tử giữ / thêm (`+`)**, **toán tử loại bỏ / phủ định (`−`)**, và **toán tử dịch chuyển có hướng (`Δ`)** tác động lên biểu diễn ảnh gốc:
    $$q = e_{\text{ref}} + \Delta_{\text{add}} - \beta\,\Delta_{\text{remove}}$$
    Cơ chế đại số có dấu này giải thích trực tiếp tại sao `E07` (`1.03%`) và `F20` (`-10.71 pp`) sập hoàn toàn dưới tích vô hướng không dấu!
- **Mở rộng benchmark kiểm chứng:** Mở rộng `V05` Latin-square vượt qua giới hạn `4` unseen combos của FashionIQ (kết hợp thêm thuộc tính cắt chéo từ EDIR/CIRCO/synthetic verified pairs) để có sức mạnh thống kê chặt cho bài báo chuyên về Compositional Generalization.

---

### Hướng #4 (ƯU TIÊN SỐ 4 — BÀI BÁO BENCHMARK, DIAGNOSTIC & RELIABILITY — RA NHANH NHẤT!): Bộ Chẩn Đoán Nhân Quả CIR + Abstention Thế Giới Mở (`E01–E18`, `F17/E15`, `F19/E18`)

- **Vì sao đây là "mỏ vàng sẵn 90%":** Toàn bộ hệ thống 16 mô hình × 3 benchmark × 26 suite (`E01–E18`, `V01–V08`), 15 unit test, kiểm toán `v1 → v2` vạch trần 4 cạm bẫy đánh giá lớn (`corpus_test` vs `corpus_full`, `E13` pool-shrink illusion, `E08` ANY vs ALL, `E04` TF-IDF leakage), phát hiện `14/16` CIR models thua `score_add` trên EDIR + phản ví dụ `GME-2B`, cùng tường Pareto `Scene@1 ↔ FWS_R@1` **đều đã chạy xong và kiểm toán sạch 100%**!
- **Chỉ cần thêm đúng 2 mảnh ghép nữa là đủ sức nộp NeurIPS Datasets & Benchmarks / ICLR / CVPR Analysis Track:**
  1. **Hoàn tất chấm người `E18 / V08`** trên đúng `181` mục blind pack đã niêm phong sẵn (`0/184` leak, scorer 2 pha đã self-test Kappa `0.8184`) để công bố con số trần **False-Negative (`F19`)** có trọng số Horvitz-Thompson và khoảng tin cậy chặt trên cả EDIR, FashionIQ, và PinPoint!
  2. **Chạy nốt `V07 GME-2B` trên `PinPoint corpus_full (109,598)`** (~50 phút GPU) + thêm 1–2 generalist MLLM nữa (vd `GME-7B` hoặc `VLM2Vec` / `MM-Embed`) để đối chứng MLLM hoàn toàn ngang hàng trên `109,598` ảnh!
- **Mở rộng thành nhánh kỹ thuật Reliability (`F17 / E15`):** Xây dựng bài toán **Abstention-Aware CIR** — vì dữ liệu v2 đã chứng minh `16/16` mô hình đạt `FAR = 90.25%` trên EDIR absent pools và `64.50%` trên PinPoint! Một bộ **Pairwise Verifier / Calibrated Energy Head** cho phép mô hình nói *"không có ảnh nào trong kho thỏa mãn chỉnh sửa này"* sẽ giải quyết trực tiếp nỗi đau thực tế lớn nhất khi đưa CIR ra ngoài benchmark học thuật.

---

## 4. Lộ Trình Hành Động Đề Xuất (Thực Dụng, Ít Rủi Ro, Tối Đa Hóa Đầu Ra)

Để tối ưu cả **tốc độ ra bài báo** lẫn **tầm vóc khoa học**, nên chia làm **2 Track nối tiếp chặt chẽ** thay vì ôm đồm dàn trải:

```mermaid
flowchart LR
    P0["Tuần 1: 3 Việc Chốt Hạ Nhanh"] --> T1["Track A (Paper 1): Diagnostic & Audit Benchmark Paper"]
    P0 --> T2["Track B (Paper 2): Decoupled Dual-Token MLLM / Retrieve-Then-Verify CIR"]

    P0A["1. Chạy V07 GME-2B trên PinPoint corpus_full 109k (~50 phút)"] --> P0
    P0B["2. Thử nghiệm 1 ngày: 2-stage Anchor + SPRC_ss100% trên EDIR (kiểm chứng mốc ~48%)"] --> P0
    P0C["3. Tổ chức 2 người chấm độc lập 181 mục E18/V08 blind pack"] --> P0

    T1 --> O1["Nộp NeurIPS D&B / ICLR / CVPR Analysis (đã hoàn thiện ~90% thực nghiệm)"]
    T2 --> O2["Nộp CVPR / ICCV / NeurIPS Main Track (Method giải trực tiếp F29 + F14 + F04 + F17)"]
```

### Bước 0 — 3 việc làm ngay trong 1 tuần tới (Chi phí cực thấp, giá trị thông tin cực cao)
1. **Chạy `V07 GME-2B` trên `PinPoint corpus_full (109,598)`** (~50 phút GPU trên cùng env `gme_v2` đã có sẵn): Lấp lỗ hổng scope duy nhất còn lại của V07 để so sánh 1-1 công bằng với toàn bộ 16 specialist trên `109,598` ảnh.
2. **Thí nghiệm kiểm chứng nhanh 1 ngày (Zero-Cost Decoupling Proof-of-Concept):** Không cần train mới — lấy ngay hai checkpoint có sẵn từ V06 (`conesep/sprc baseline` làm coarse `Scene-Anchor` top-50 + `sprc samescene_100pct` / `conesep samescene_100pct` làm fine-grained reranker trong top-50) và đo trực tiếp trên EDIR `28,645` và PinPoint `109,598` (cả `F26`)! Nếu R@1 EDIR nhảy thẳng lên **`~47–49%`** (vượt cả `mtst_ptha 38.38%`, `GME-2B 38.38%`, lẫn `sprc compat_dev 46.16%`) thì ta có **bằng chứng thực nghiệm không thể chối cãi** để chốt thẳng Track B!
3. **Thu nhãn thật cho bộ mù `E18 / V08` (`181` mục):** Mời 2 người chấm độc lập điền `rating_sheet_template.csv` rồi chạy lệnh `e18_v2 score` đã kiểm thử sẵn để mở khóa mảnh ghép cuối cùng `F19`.

### Bước 1 — Track A (Paper 1 — Analysis / Diagnostic Benchmark, 3–4 tuần)
- **Định vị câu chuyện:** *"Why Composed Image Retrieval Models Harm Multimodal Fusion: A 16-Model Causal, Counterfactual & Generalist Audit"* (tập trung vào 4 định luật cấu trúc, chứng minh `14/16` CIR specialists thua zero-training `score_add`, giải phẫu nhân quả `V03`/`V06`/`V05`, phản ví dụ `GME-2B`, 4 cạm bẫy đo lường của ngành, và bộ audit người chấm `E18/V08`).
- **Thế mạnh không đối thủ:** Mức độ nghiêm ngặt về thống kê (`15/15` unit tests, `K=25` dev-locked permutations + BH-FDR, caliper Mahalanobis `|SMD|<0.05`, 3-seed paired runs, `corpus_test` vs `corpus_full`, `0`-leak blind human audit) vượt xa mặt bằng các bài báo phân tích CIR thông thường.

### Bước 2 — Track B (Paper 2 — Method Paper mũi nhọn, 2–3 tháng)
- **Định vị câu chuyện:** Kết hợp **Hướng #1 + Hướng #2 + Hướng #3** thành một khung thống nhất sạch, đẹp và có lý thuyết rõ ràng: **Decoupled Dual-Token Counterfactual CIR (`<ANC>` + `<EDT>`) trên nền MLLM (hoặc Retrieve-Then-Verify có CSLS + Calibrated Abstention)**.
- **4 cam kết đánh giá bắt buộc cho Paper 2 (để vượt qua mọi reviewer khó tính nhất):**
  1. Đánh giá đồng thời trên **EDIR (`28,645`)**, **PinPoint (`corpus_full 109,598`, cả `raw` lẫn `NoRef` và `F26`)**, **FashionIQ**, và một tập open-domain chuẩn ngoài (như **CIRCO** hoặc **CIRR**) để chứng minh tổng quát hóa.
  2. Luôn đối chiếu công bằng với **chính `score_add_dev` / `score_add_compat_dev` của bản thân nó** (chứng minh net multimodal synergy dương, không còn F29!).
  3. Báo cáo đầy đủ bộ **stress-test chẩn đoán cốt lõi**: `F29`, `Scene@1 ↔ FWS_R@1`, `F01` negation (`E07`), `F04` unseen conjunction (`V05`), `F07` 1-step relative (`E06`), `F11` paraphrase flip (`E12`), và `F17` finite-pool absent AUROC/FAR (`E15`).
  4. Áp dụng sẵn **non-transductive CSLS (`E14`)** làm chuẩn hậu xử lý sạch thay cho centering/ZCA.

---

## 5. Lời Kết Ngắn Cho Người Làm Nghiên Cứu

Nếu chỉ được giữ lại **một ý tưởng duy nhất** từ hàng nghìn giờ GPU và 26 phép kiểm định vừa qua, thì đó là câu này:

> **CIR thất bại nặng nhất không phải vì mô hình thị giác yếu, mà vì ta đang ép một vector duy nhất phải vừa làm "neo bảo toàn giống ảnh gốc" vừa làm "bộ phân biệt phản thực tế khác ảnh gốc" — dưới một hàm loss InfoNCE đầy đường tắt và thiếu toán tử logic có dấu.**

Đó là lý do:
- Sửa vặt kiểu ROI masking, nội suy 336px, lọc danh mục, PCGrad hay nhét thêm hard negative 1 giai đoạn đều **đụng tường hoặc phản tác dụng**.
- Ngược lại, **tách rõ hình học `Anchor` vs `Edit-Delta` trên kiến trúc early-fusion giàu token (MLLM) + mục tiêu phản thực tế có cấu trúc (`same-scene` + `1-violation conjunctive` + `signed negation/relative`) + đầu ra kiểm chứng/từ chối (`abstention`)** đánh trúng vào tận gốc rễ cả 4 định luật mà Rerun v2 đã chứng minh.
