# Tổng Hợp Nghiên Cứu 60 Bài Báo Khoa Học — Đột Phá Giảm Lỗi Dấu Thanh Tiếng Việt Cho Siêu OCR

- **Phạm vi:** Tìm kiếm 157 bài trên arXiv → tuyển chọn, tải trọn bộ **60/60 file PDF (`153.7 MB`)**, trích xuất toàn văn và phân tích sâu bằng 5 nhóm chuyên đề.
- **Kho lưu trữ 60 PDF gốc (Google Drive 5 TB):** `antigravity/04-nghien-cuu-khoa-hoc/kho_60_bai_bao_giam_loi_dau_pdf.zip`
- **Danh sách đầy đủ 60 bài:** [`DANH_SACH_60_BAI_BAO_KHOA_HOC.md`](DANH_SACH_60_BAI_BAO_KHOA_HOC.md)
- **Phân tích chi tiết từng bài (5 nhóm × 12 bài):** [`chi-tiet-5-nhom/`](chi-tiet-5-nhom/)
- **Hệ thống hiện tại (Baseline):** `Flash OCR v6.0 INT8` (`9.08 MB`, `ZoneAwareHeightPool` + `LocalDiacriticConv` + `SGM` + `Aux Tone-Head`) + `ViToneFix-Tiny INT8` (`1.03 MB`, OOD-locked `>= 0.80`) → lỗi dấu `val_v48_hard`: **`6.29%`**, `val_real12mon`: **`0.98%`**, `val_toan11`: **`1.27%`**, `val_viethtr`: **`3.64%`**.

---

## 1. Tại sao lỗi dấu thanh tiếng Việt vẫn còn sót? (Chẩn đoán từ 60 bài báo)

1. **Cạm bẫy *Real-Word Error* (`#06 — 2610.20461`, `#11 — 2604.27712`):**
   - **52.8%** từ tiếng Việt bị trùng dạng khi bỏ dấu; lỗi sai dấu tiếng Việt có mức độ nghiêm trọng **0.48** (gấp 5–8× tiếng Anh/Tây Ban Nha).
   - **87%–93%** lỗi dấu của mô hình giàu ngữ cảnh là **real-word error** (ví dụ `bán ↔ bàn`, `hòa ↔ hóa`, `đường ↔ dương`) — cả từ sai lẫn từ đúng **đều nằm trong `am_tiet_vi.txt`**, nên bộ lọc OOD-only hiện tại *không thể sửa*!
2. **Đứt gãy giao tiếp giữa Thị giác (Flash OCR) và Ngôn ngữ (ViToneFix) (`#16 ABINet`, `#26`, `#33`, `#45`):**
   - Hiện tại `Flash v6.0` chỉ ném **chuỗi ký tự cứng (hard-text)** sang `ViToneFix-Tiny` và vứt bỏ toàn bộ **xác suất Top-2 / Visual Margin $\Delta p = p_1 - p_2$** của CTC! Khi Flash phân vân `51% bán vs 49% bàn`, `ViToneFix` không biết từ đó đang bị mờ để vào cuộc sửa!
3. **Điểm yếu nội tại của CTC & ảnh chữ nhỏ `H=48` (`#21 GTC`, `#38 DCTC`, `#40 KD-LTR`, `#13 SVTRv2`):**
   - CTC chuẩn giả định các frame độc lập có điều kiện nên tối ưu toàn chuỗi nhưng lơ là chi tiết dấu thanh ở từng frame.
   - Chữ nghiêng/viết tay làm dấu thanh bị **lệch cột theo phương ngang** so với thân nguyên âm (`ZoneAwareHeightPool` tách theo chiều dọc nhưng chưa căn thẳng cột ngang).
   - Chữ nhỏ/PDF nén JPEG ở `H=48` bị mất pixel dấu sắc/hỏi/ngã trước khi vào encoder.

---

## 2. Top 12 Kỹ Thuật Đột Phá Nhất (Xếp hạng theo ROI cho Web ONNX ≤ 11.5 MB)

### Nhóm A — Nâng cấp Huấn luyện & Hàm Loss (**+0.00 MB ONNX, 0 ms chậm thêm trên Web!**)

| # | Kỹ thuật | Nguồn bài báo | Cơ chế trị lỗi dấu & cách gắn vào Flash v7.0 |
| :---: | :--- | :--- | :--- |
| **1** | **DCTC Loss (Closed-form MAP Self-Distillation CTC)** | `#38` (`2308.08806`) | Dùng chính gradient CTC $G = \partial \mathcal{L}_{\text{CTC}}/\partial U'$ tìm alignment tối ưu từng frame $z_t^* = \arg\min (G/P)$, cộng frame-wise CE nhân trọng số dấu thanh. Tăng SVTR-T `+0.9%`, **0 tham số thêm**. |
| **2** | **GTC-NRTR Guided Training (Chưng cất Attention → CTC)** | `#10` (`2510.04003`), `#19` (`2507.05595`), `#21` (`2002.01276`), `#35` (`2206.03001`) | Gắn nhánh Attention Sequence Decoder siêu nhẹ (`GTC-NRTR`) song song với CTC lúc train để dẫn hướng `RepSVTREncoder` học tương quan dấu–chữ 2 chiều, **cắt bỏ hoàn toàn khi export ONNX**. |
| **3** | **KD-LTR (High-Res `H=96` → Low-Res `H=48` Distillation)** | `#40` (`2308.02770`), `#30` (`2210.06924`), `#53` (`2211.00288`) | Teacher nhìn ảnh nét cao `H=96` (hoặc ảnh sạch trước khi làm mờ) truyền feature tầng nông (nhân mask ưu tiên dải dấu trên/dưới) + soft-logits sang Student `H=48`. Trị tận gốc lỗi mờ dấu ở chữ nhỏ PDF/vở! |
| **4** | **Hierarchical Vần/Âm-tiết Aux-CTC Head** | `#18` (`2209.03592` MGP-STR), `#57` (`2012.14459`) | Gắn thêm nhánh phụ CTC dự đoán Top-1000 âm tiết/vần có dấu phổ biến tiếng Việt ở giữa 2 lớp SVTR; cắt bỏ khi export ONNX → ép backbone học ràng buộc vần–thanh điệu nội tại. |
| **5** | **2D-SGM (Semantic Guidance trực tiếp trên feature 2D)** | `#13` (`2411.15858` SVTRv2) | Nâng SGM từ chuỗi 1D lên thẳng tensor 2D `[B, 384, 3, W/4]` trước khi pooling (cắt bỏ khi export ONNX) để tín hiệu ngữ cảnh chảy trực tiếp vào 3 tầng dấu. |

### Nhóm B — Nâng cấp Kiến trúc Thị giác Siêu Nhẹ cho `Flash OCR v7.0` (**chỉ `+0.3–0.5 MB` ONNX**)

| # | Kỹ thuật | Nguồn bài báo | Cơ chế trị lỗi dấu & chi phí ONNX |
| :---: | :--- | :--- | :--- |
| **6** | **Horizontal FRM / Vertical Axial Attention trên 3 dải** | `#13` (`2411.15858` SVTRv2), `#30` (`2210.06924`) | Chèn 1 lớp nhẹ căn chỉnh lệch cột ngang (Horizontal Rearranging) + chú ý dọc trên tensor `[B, 384, 3, W/4]` ngay trước `ZoneAwareHeightPool` (`~+0.35 MB INT8`) → kéo dấu sắc/hỏi/ngã bị viết xiên thẳng hàng với nguyên âm. |
| **7** | **HF-Enhance / Dual-Res Detail Reinjection** | `#39` (`2612.01648` NeuroInk), `#43` (`2205.14879`) | Cộng nhánh lọc cao tần (High-Frequency Laplacian/DWConv 3×3) siêu nhẹ ngay đầu stem `H=48` (`< 0.05 MB`) giữ sắc nét nét chấm dấu nặng `.` và móc `ơ/ư/ă`. |

### Nhóm C — Nâng cấp Đột phá cho `ViToneFix v2` (**`~1.2 MB INT8 ONNX`, mở khóa sửa được cả *Real-Word Error*!**)

| # | Kỹ thuật | Nguồn bài báo | Cơ chế trị lỗi dấu & tại sao vượt trội bản v1 |
| :---: | :--- | :--- | :--- |
| **8** | **Visual Margin Gate ($\Delta p = p_1 - p_2$) + Top-2 CTC Fusion** | `#06` (`2610.20461`), `#16` (`2103.06495` ABINet), `#33` (`2204.14044`), `#45` (`2607.18946`) | Thay vì chỉ sửa OOD, truyền **độ phân vân CTC ($\Delta p = p_1 - p_2$)** và **Top-2 ứng viên dấu** từ `Flash v7.0` sang `ViToneFix v2`: khi từ đã rõ nét ($\Delta p \ge 0.35$) thì khóa cứng 100%; khi Flash phân vân ($\Delta p < 0.25$, ví dụ `52% bán / 48% bàn`) thì cho `ViToneFix v2` dùng ngữ cảnh cả câu chọn đúng giữa Top-2 → **phá bẫy real-word error mà vẫn 0% sửa lố!** |
| **9** | **Bidirectional Cloze Attention (BCN) + Factored Tone-Instruction Head** | `#16` (`2103.06495`), `#17` (`2207.06966` PARSeq), `#52` (`2105.11408`) | Mask đường chéo $M_{ii} = -\infty$ (chống tự copy dấu sai từ input) + đổi đầu ra từ 270 ký tự tự do sang **2 đầu phân rã**: `head_tone` (7 thanh: ngang/sắc/huyền/hỏi/ngã/nặng/giữ nguyên) + `head_vowel_mod` (mũ/móc/đ/giữ nguyên) → giảm **35% lỗi tiếng Việt** so với dự đoán ký tự tự do! |
| **10** | **Vietnamese Phonological Attention Bias (8 chiều) + Acausal Dilated TCN** | `#11` (`2604.27712` PhonoSTFG), `#07` (`1912.06900`), `#50` (`2201.06757`) | Thêm vector đặc trưng âm vị học 8 chiều (`0.002 MB`) + `Conv2d(1,5)` dilation `1,2,4,8` (`1D-as-2D` chạy nhanh gấp 3× trên WASM). |

### Nhóm D — Dữ liệu & Augmentation Chuyên Trị Dấu Thanh (**+0.00 MB ONNX**)

| # | Kỹ thuật | Nguồn bài báo | Cơ chế trị lỗi dấu |
| :---: | :--- | :--- | :--- |
| **11** | **Counterfactual Diacritic Twins + Mark Survival Check** | `#27` (`2612.03484` Nuqta OCR 2026) | Sinh cặp ảnh giống hệt font/nền nhưng chỉ đổi dấu thanh (`ma/má/mà/mả/mã/mạ`, `toán/toàn/toản/toạn`) để triệt tiêu đoán mò theo ngữ cảnh; kiểm tra độ sống sót mực dấu `r_survive >= 0.35` sau augmentation để không bao giờ ép model đoán dấu từ ảnh đã bị làm mất dấu. |
| **12** | **Round-Trip Error Mining + Syllable StackMix** | `#46` (`2311.15896`), `#59` (`2108.11667`), `#56` (`2108.06949`) | Cho chính `Flash v6.0` chạy qua tập ảnh thật/tổng hợp để thu **lỗi dấu thực tế của chính model** làm dữ liệu train `ViToneFix v2` (thay cho nhiễu ngẫu nhiên thuần túy); dùng CTC peaks cắt-ghép âm tiết ảnh thật (`Syllable StackMix`) để nhân bản các dấu hiếm (`?`, `~`, `.`, `ữ`, `ễ`, `ộ`). |

---

## 3. Lộ trình thực thi đề xuất: **Siêu OCR Flash v7.0 + ViToneFix v2**

| Giai đoạn | Hạng mục | Dung lượng Web | Thời gian Colab T4 | Kỳ vọng giảm lỗi dấu |
| :--- | :--- | :---: | :---: | :--- |
| **Pha 1 (Nhanh, 0 MB thêm — làm ngay được trên Web!)** | Triển khai **Visual Margin Gate ($\Delta p = p_1 - p_2$)** + **Constrained Top-2 Diacritic Lattice** giữa `Flash v6.0` và `ViToneFix-Tiny` ngay trong JS trình duyệt (`index.html`) | `+0.0 MB` | `0 phút` (chạy ngay!) | Sửa được cả *real-word error* khi Flash phân vân Top-2 |
| **Pha 2 (Train Flash OCR v7.0 trên 1× Colab T4)** | `FlashRepSVTRv7` = `v6.0` + **Horizontal FRM** (`+0.35 MB`) + **DCTC Loss** + **GTC-NRTR Teacher** + **KD-LTR (`H=96→48`)** + **Counterfactual Diacritic Twins + Mark Survival Check** | `~9.4 MB INT8` | `~22 phút` | `val_v48_hard` Dia `6.29% → ~4.8%`, `val_toan11` Dia `1.27% → < 0.9%` |
| **Pha 3 (Train ViToneFix v2 trong cùng 1 notebook)** | `ViToneFix v2` = **BCN Cloze Attention** + **Factored Tone/Mod Head** + **Phono 8D Bias** + **Round-Trip Error Mining** từ chính Flash v6.0 | `~1.2 MB INT8` | `~4 phút` | Giảm thêm `25%–35%` lỗi dấu còn sót sau Flash v7.0 |

*(Tổng cả hệ thống `Flash v7.0 + ViToneFix v2` chỉ **~10.6 MB INT8 ONNX**, nhẹ gọn, chạy 100% offline trên trình duyệt điện thoại & máy tính.)*
