# Kế Hoạch Huấn Luyện Flash OCR v4.3 — Đột Phá Độ Phân Giải Ngang (`T = W/4`) & Chạy Liên Tục Giảm 50% Toàn Bộ Chỉ Số Lỗi

*Ngày lập: 26/12/2026 — Kế thừa trực tiếp từ `flash_v4.2_best.pt` (`05-models/flash_v4.2_int8.onnx`).*

---

## 1. Chẩn đoán kỹ thuật nguyên nhân gốc rễ (bằng số liệu thực tế từ v4.2)
Qua phân tích ảnh thực tế trên 3 tập viết tay (`VNOnDB`, `UIT-HWDB`, `VietHTR`) và tập Toán 11, ta phát hiện **3 nút cổ chai chí mạng** khiến v4.2 chưa thể giảm sâu hơn:

| Tập dữ liệu | Chiều rộng TB (ở H gốc) | Chiều rộng khi thu H=48 | Số bước CTC hiện tại (`T = W/8`) | Độ dài chuỗi ký tự (TB / Max) | Mật độ mực (`ink%`) | Chẩn đoán lỗi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`VNOnDB`** | 502 px (`H=57`) | **422 px** | **52 bước** | **69.1 / 93 ký tự** | **3.77%** *(rất mảnh)* | **Thiếu timestep CTC nghiêm trọng (`52 < 69–93`)** → CTC buộc phải nuốt chữ → CER bị kẹt `75.5%`! |
| **`UIT-HWDB`** | 761 px (`H=64`) | **570 px** | **71 bước** | **66.2 / 83 ký tự** | 7.06% | Sát nút `T ≈ len(text)`, không đủ `<blank>` tách chữ viết tay liền nét → kẹt ở `37.95%` |
| **`VietHTR`** | 686 px (`H=64`) | **514 px** | **64 bước** | **71.8 / 95 ký tự** | 8.24% | Dòng dài bị thiếu bước CTC → kẹt ở `37.95%` |
| **Số vòng học v4.2** | — | — | — | Mới học **706 steps** (~0.27 epoch) | — | Chưa đi hết nổi **1/3 của 1 epoch** trên kho 61k mẫu; loss vẫn `0.48` chưa bão hòa |

---

## 2. Mục tiêu định lượng Flash v4.3 (Giảm ≥ 50% tất cả các chỉ số lỗi so với v4.2)

| Tập đánh giá | Flash v4.2 hiện tại (INT8) | **Mục tiêu Flash v4.3 (INT8 + BeamLM)** | Mức giảm mục tiêu |
| :--- | :---: | :---: | :---: |
| **`val_toan11`** (300 dòng SGK Toán 11) | CER `7.21%` / Sai dấu `1.39%` | **CER `< 3.5%` / Sai dấu `< 0.7%`** | Giảm **≥ 50%** |
| **`val_synth`** (200 dòng 32 font VN) | CER `0.95%` / Sai dấu `1.39%` | **CER `< 0.45%` / Sai dấu `< 0.6%`** | Giảm **≥ 50%** |
| **`val_math`** (200 dòng 40 ký hiệu Toán/Lý/Hóa) | CER `4.04%` / Sai dấu `2.69%` | **CER `< 2.0%` / Sai dấu `< 1.3%`** | Giảm **≥ 50%** |
| **`val_viethtr` & `val_uit`** (viết tay thực tế) | CER `37.95%` / Sai dấu `7.02%` | **CER `< 18.0%` / Sai dấu `< 3.5%`** | Giảm **≥ 52%** |
| **`val_vnondb`** (viết tay tự do 200 người) | CER `75.50%` | **CER `< 25–30%`** | Giảm **≥ 60%** |
| **`04-du-lieu/samples/`** (6 ảnh mẫu) | CER `61.33%` (`hw_0`: `20.0%`, `hw_1`: `19.7%`) | **CER `< 30%`** (`hw_0` & `hw_1`: **`< 9–10%`**) | Giảm **≥ 50%** |

---

## 3. Chiến lược đột phá 5 mũi nhọn cho Flash v4.3

### Mũi nhọn 1 — Phá vỡ nút cổ chai CTC: Tăng gấp đôi độ phân giải ngang (`T = W/4`, không tăng 1 tham số nào!)
- Trong `EncoderWithSVTR.pool_h_2`: **bỏ phép `avg_pool2d(1, 2)` theo chiều ngang**, chỉ giữ `x.mean(dim=2, keepdim=True)` để nén chiều cao `3 → 1` và **giữ nguyên chiều rộng `W/4`**!
- **Tác động ngay lập tức:**
  - `VNOnDB` (`W=422px`): tăng từ `52` bước → **`105` bước CTC** (dư sức biểu diễn dòng 93 ký tự + `<blank>`!).
  - `UIT-HWDB` / `VietHTR` (`W=514–570px`): tăng từ `64–71` bước → **`128–142` bước CTC**!
  - **Tương thích trọng số 100%:** Nạp trọn vẹn **100% trọng số** từ `flash_v4.2_best.pt` (không thay đổi 1 lớp Conv/Linear nào, giữ nguyên `4.63M` params và dung lượng **`~6.56 MB`** Selective INT8!).

### Mũi nhọn 2 — Xử lý nét mảnh & chuẩn hóa ảnh viết tay (`Stroke Enhancement`)
- Tự động phát hiện ảnh viết tay nét siêu mảnh (`ink% < 4.5%`, điển hình là `VNOnDB`) và áp dụng **làm đậm nét nhẹ (morphological erosion `2×2` mềm + contrast stretch)** trước khi resize về `48px` → giữ nét dấu thanh (`sắc/huyền/hỏi/ngã/nặng`) sắc nét, không bị mờ tan khi thu nhỏ.
- Tự động cắt lề trắng thừa 2 đầu dòng (`auto-trim horizontal whitespace`) để không lãng phí bước CTC vào khoảng trắng rỗng.

### Mũi nhọn 3 — Mở rộng dữ liệu thực SGK từ 678 trang 7 bộ PDF có sẵn
- Khai thác `/home/antigravity/flash_v4_train/data/pdf-dataset-v4-7pdfs.zip` (đã tải sẵn từ Drive 5 TB) bằng `PP-OCRv6_tiny_det` + đồng thuận 2 teacher (`dzngo_w8` + `Flash v4.2`, chỉ giữ dòng đồng thuận similarity `≥ 0.90` và confidence `≥ 0.88`) để bổ sung **~5,000–6,000 dòng chữ in SGK/đề ôn đa môn (Toán-Lý-Hóa-Anh)** → kéo `val_toan11` xuống dưới **`3.5%`**.

### Mũi nhọn 4 — Tăng tốc độ huấn luyện CPU gấp ~1.8× bằng `Length-Bucketed Sampler`
- Thay vì trộn ngẫu nhiên dòng 80px với dòng 700px trong cùng 1 batch (làm 80% tính toán bị đốt vào vùng pad trắng), nhóm các dòng có chiều rộng tương đương vào cùng **bucket** (có xáo trộn thứ tự bucket & trong bucket mỗi epoch).
- Kết hợp **Multi-stage Adaptive LR + Cosine Warm Restarts** + **SGM (`0.10`)** + **Hard-Example Mining nhẹ** (tăng trọng số lấy mẫu ở các dòng có loss cao ở giai đoạn cuối).

### Mũi nhọn 5 — Nâng cấp bộ đánh giá & hậu xử lý (`PP-OCRv6_tiny_det` + `CTC Prefix BeamLM`)
- Đánh giá trên `04-du-lieu/samples/` dùng `PP-OCRv6_tiny_det_onnx` (thay `det_v3.onnx` cũ) + ghép thứ tự đọc cột chuẩn.
- Bật **CTC Prefix Beam Search + `vi-distilled.json` / `am_tiet_vi.txt`** làm bước giải mã chuẩn cuối cùng khi xuất kết quả thực chiến.

---

## 4. Lộ trình chạy liên tục (Continuous Checkpointed Training)
Huấn luyện liên tục nhiều chặng nối tiếp nhau (mỗi chặng **7.5 phút** trên 4 vCPU, tự động lưu `checkpoint_last.pt` & `checkpoint_best.pt`, báo cáo ngắn gọn sau mỗi mốc lớn và tự đồng bộ định kỳ lên GitHub + Drive 5 TB):

| Giai đoạn | Số chặng dự kiến | Nội dung & Mục tiêu cụ thể |
| :--- | :---: | :--- |
| **GĐ 1 — Chuẩn bị & Sửa nút cổ chai** | ~10 phút | • Viết `06-colab-training/flash_v4_3/` (`model_v43.py` với `T=W/4`, `dataset_v43.py` có `Stroke Enhancement` + `Auto-Trim` + `Length-Bucketed Sampler`).<br>• Trích thêm ~5,000 dòng chữ in sạch từ `pdf-dataset-v4-7pdfs.zip` (có subagent Helium phụ trách song song). |
| **GĐ 2 — Thích nghi độ phân giải `W/4`** | 2–3 chặng (~20 phút) | • Warm-start từ `flash_v4.2_best.pt`, LR `6e-4`, chạy ~500–600 steps để toàn bộ mạng thích nghi với stride `W/4`.<br>• Kỳ vọng: `VNOnDB` rơi thẳng từ `75.5% → < 40%`, `VietHTR/UIT` xuống `< 28%`. |
| **GĐ 3 — Chạy liên tục kéo sâu đa miền** | 6–8 chặng (~50 phút) | • Chạy liên tiếp 1,500–2,000 steps (đi trọn **≥ 2 epoch** toàn kho ~45k dòng sạch), tự động giảm LR theo Cosine (`4e-4 → 1e-4`), tăng tỷ trọng viết tay & Toán 11.<br>• Cứ mỗi 3 chặng: tự xuất ONNX test nhanh + đồng bộ tiến độ lên GitHub & Drive 5 TB. |
| **GĐ 4 — Fine-tune thực chiến & Hard-Example** | 2–3 chặng (~20 phút) | • LR mịn `8e-5 → 2e-5`, giảm `aug_strength=0.25`, tập trung vào ảnh thực (Toán 11 + 7 PDF + VNOnDB + UIT-HWDB + VietHTR).<br>• Chốt `checkpoint_best.pt` khi đạt mục tiêu giảm ≥ 50% toàn bộ chỉ số. |
| **GĐ 5 — Xuất `flash_v4.3_int8.onnx`, Tích hợp & Đồng bộ** | ~10 phút | • Xuất `flash_v4.3_fp32.onnx` & `flash_v4.3_int8.onnx` (Selective INT8 ~6.56 MB).<br>• Benchmark đầy đủ **4 thế hệ (v3 → v4.1 → v4.2 → v4.3 + BeamLM)** trên 7 tập + chạy lại Document OCR 3 trang Toán 11.<br>• Cập nhật `localOcr.ts` / `unified_models.json` (nếu duyệt), viết báo cáo `BAO_CAO_FLASH_V4_3.md` và đồng bộ 2 chiều GitHub + Drive 5 TB. |

---

## 5. Điều kiện dừng thông minh (Early-Stop / Target-Reached)
Trong quá trình chạy liên tục ở GĐ 2–4, hệ thống sẽ tự theo dõi bảng điểm sau mỗi chặng:
- **Dừng sớm thành công** ngay khi đạt mục tiêu: `val_toan11 < 3.5%`, `val_viethtr/uit < 18%`, `val_vnondb < 30%`, `val_math < 2.0%`, `val_synth < 0.45%`.
- **Hoặc dừng an toàn** nếu sau 3 chặng liên tiếp không giảm thêm `combined_cer > 0.3%` (tránh tốn thời gian vô ích) và chuyển ngay sang GĐ 5 xuất bản & báo cáo.
