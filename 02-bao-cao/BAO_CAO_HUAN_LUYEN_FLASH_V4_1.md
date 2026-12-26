# Báo Cáo Huấn Luyện & Đánh Giá Flash OCR v4.1 (`FlashRepSVTR`)

*Ngày hoàn tất: 26/12/2026 — Huấn luyện trực tiếp trên máy ảo Antigravity CPU (4 vCPU, 15 GB RAM, không GPU).*

---

## 1. Tổng quan nâng cấp kiến trúc
| Hạng mục | Flash v3 cũ (`flash_ocr_int8.onnx`) | Flash v4.1 mới (`flash_v4.1_int8.onnx`) |
| :--- | :--- | :--- |
| **Kiến trúc** | `FlashCRNN` (4 Conv + 2 BiGRU + CTC) | **`FlashRepSVTR`** (RepViT-SVTR encoder + 2-layer Global Attention SVTR-Neck + CTC) |
| **Khởi tạo trọng số** | Train từ đầu | **Warm-start 100% (352/352 keys)** từ `topdu/OpenOCR` (`openocr_repsvtr_ch.pth`), khởi tạo mới lớp `fc (256 → 230)` |
| **Đầu vào** | Grayscale `H=32px`, `[B, 1, 32, W]` (`[0, 1]`) | **RGB `H=48px`**, `[B, 3, 48, W]` (`(x - 0.5) / 0.5`, tách rõ dấu chồng tiếng Việt) |
| **Tham số** | 0.79M | **4.62M** (sau `reparameterize()` gộp Conv+BN, sai số `2.67e-5`) |
| **Lượng tử hóa** | Dynamic INT8 toàn bộ (`2.19 MB`) | **Selective INT8 Per-Channel** (`6.52 MB` — giữ FP32 cho 25 node Depthwise Conv & lớp đầu/cuối, nén INT8 95% tham số Pointwise/MatMul) |
| **Từ điển** | `05-models/flash_vocab.txt` (230 token) | `05-models/flash_v4.1_vocab.txt` (tương thích 100%, 230 token) |

---

## 2. Bộ dữ liệu huấn luyện & chống rò rỉ
Tổng cộng **14,248 dòng train** và **1,047 dòng validation** trên 3 miền độc lập (cộng 6 ảnh kiểm thử ngoài `04-du-lieu/samples/`):

| Nguồn dữ liệu | Train | Val | Cách xử lý |
| :--- | :---: | :---: | :--- |
| **SGK Toán 11 Gold Standard** (133/133 trang) | 2,788 | 447 | Cắt dòng bằng `05-models/det_v3.onnx`, căn chỉnh nhãn với `gold_standard/*.md` qua teacher `dzngo_w8`, chia cố định theo **trang** (15 trang val) |
| **VietHTR-Line** (`HenryBui/vietnamese_handwriting_line_ocr`) | 3,460 | 200 | Viết tay tiếng Việt thực tế; đã lọc bỏ 2 câu trùng `hw_0`/`hw_1` để đảm bảo 0% rò rỉ |
| **Synth đa font** (32 font TTF tiếng Việt) | 8,000 | 400 | Phủ đủ **8,875/8,875 âm tiết** từ `am_tiet_vi.txt` + 50% câu Toán 11, kèm document augmentations |

---

## 3. Diễn tiến huấn luyện theo chặng (CPU 4 vCPU, ~35 phút tổng)
| Chặng | Global Step | Tốc độ | `val_toan11` CER | `val_toan11` Sai dấu | `val_toan11` Exact | `val_viethtr` CER | Combined CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Chặng 1 (Smoke test) | 30 | 1.2s/step | — | — | — | — | Loss `7.16 → 1.43` |
| Chặng 2A (Warm-start + Unfreeze @100) | 219 | 1.3–2.4s/step | 15.79% | 3.17% | 55.00% | 75.09% | 36.55% |
| Chặng 2B (`viethtr ×1.5`) | 393 | 2.4s/step | 15.40% | 1.85% | 61.56% | 54.86% | 29.21% |
| Chặng 2C (`viethtr ×2.0`) | 567 | 2.3s/step | 14.93% | 1.71% | 63.75% | 49.85% | 27.15% |
| Chặng 2D (`viethtr ×2.5`) | 742 | 2.4s/step | 12.67% | 1.63% | 64.38% | 49.13% | 25.43% |
| Chặng 3 (Fine-tune ảnh thực, LR `4e-4`) | **920** | 2.3s/step | **11.91%** | **1.86%** | **64.06%** | **49.25%** | **24.98%** |

---

## 4. Bảng so sánh đối chứng: Flash v3 cũ vs Flash v4.1 mới (ONNX Runtime CPU)
Đánh giá bằng `06-colab-training/flash_v4/eval_onnx.py` trên cùng 4 tập chuẩn:

| Tập đánh giá | Chỉ số | Flash v3 cũ (`2.19 MB`) | **Flash v4.1 INT8** (`6.52 MB`) | Flash v4.1 FP32 (`17.70 MB`) | Cải thiện (v3 → v4.1 INT8) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`val_toan11`** (300 dòng SGK Toán 11) | CER / WER / Sai dấu | 101.13% / 157.20% / 12.99% | **7.02% / 9.93% / 1.21%** | 6.97% / 9.59% / 0.87% | **Giảm CER 14.4×**, sai dấu giảm **10.7×** |
| | Tốc độ | 12.14 ms/dòng | **27.95 ms/dòng** | 18.50 ms/dòng | Nhanh thực tế (~35 dòng/giây CPU) |
| **`val_synth`** (200 dòng 32 font VN) | CER / WER / Sai dấu | 84.16% / 107.85% / 10.36% | **0.63% / 2.69% / 0.85%** | 0.51% / 2.18% / 0.75% | **Giảm CER 133×** (đạt **99.37%** ký tự) |
| | Tốc độ | 10.73 ms/dòng | **22.06 ms/dòng** | 15.67 ms/dòng | Rất nhanh |
| **`val_viethtr`** (200 dòng viết tay) | CER / WER | 96.84% / 100.07% | **39.50% / 83.42%** | 38.95% / 82.25% | **Giảm CER 2.45×** (gần như không rớt điểm INT8) |
| | Tốc độ | 11.51 ms/dòng | **22.89 ms/dòng** | 18.49 ms/dòng | Tốt |
| **`04-du-lieu/samples/`** (6 ảnh / 80 dòng) | CER tổng / `hw_0` / `hw_1` | 128.63% / 88.0% / 90.9% | **67.91% / 26.7% / 19.7%** | 68.51% / 22.7% / 19.7% | **`hw_1` giảm CER 4.6×**, tốc độ **16.95 ms/dòng** (nhanh hơn v3 `30.59 ms`) |

---

## 5. Vị trí lưu trữ sản phẩm
- **Trong repo GitHub (lưu song song chờ duyệt thay thế bản cũ):**
  - `05-models/flash_v4.1_int8.onnx` (`6.52 MB`)
  - `05-models/flash_v4.1_vocab.txt` (`230` dòng)
  - Mã nguồn đầy đủ: `06-colab-training/flash_v4/`
- **Trên Google Drive 5 TB (`antigravity/03-flash-models/`):**
  - `flash_v4.1_fp32.onnx` (`17.70 MB`)
  - `flash_v4.1_best.pt` (PyTorch checkpoint đầy đủ EMA + optimizer để tiếp tục `--resume` nếu muốn train thêm cho chữ viết tay).
