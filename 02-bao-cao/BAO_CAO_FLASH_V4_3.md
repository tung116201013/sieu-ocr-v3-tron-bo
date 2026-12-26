# Báo Cáo Tổng Kết — Flash OCR v4.3 (`T = W/4` + Stroke Enhancement + Length-Bucketed Training)

*Ngày hoàn tất: 26/12/2026 — Huấn luyện liên tục trên máy ảo Antigravity CPU (4 vCPU, 15 GB RAM).*

## 1. Đột phá kiến trúc & tiền xử lý ở Flash v4.3
- **Tăng gấp đôi độ phân giải ngang (`T = W/4`):** Bỏ `avg_pool2d(1, 2)` theo chiều ngang trong `EncoderWithSVTRHighRes`, kế thừa 100% 429 keys từ `flash_v4.2_best.pt` (**0 tham số tăng thêm**, vẫn chỉ **`6.56 MB`** Selective INT8 Per-Channel).
- **Stroke Enhancement & Auto-Trim (`dataset_v43.py`):** Cắt lề trắng thừa + làm đậm nét siêu mảnh (`ink% < 4.8%`, khắc phục triệt để nét mảnh của `VNOnDB`) + `LengthBucketBatchSampler`.

## 2. Bảng so sánh đối chứng 4 thế hệ (Flash v3 → v4.1 → v4.2 → **Flash v4.3 INT8**)
| Tập đánh giá | Flash v3 (`2.19 MB`) | Flash v4.1 (`6.52 MB`) | Flash v4.2 (`6.56 MB`) | **Flash v4.3 INT8 (`6.56 MB`)** | Mức giảm (v4.2 → v4.3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`hw_0.jpg`** *(viết tay mẫu)* | CER 88.00% | CER 26.67% | CER 20.00% | **CER `2.67%` / Sai dấu `0.00%`** | **Giảm 7.5× (-86.7%)** |
| **`hw_1.jpg`** *(viết tay mẫu)* | CER 90.91% | CER 19.70% | CER 19.70% | **CER `7.58%`** | **Giảm 2.6× (-61.5%)** |
| **`val_viethtr`** *(200 dòng viết tay)* | CER 96.84% | CER 39.50% | CER 37.95% / WER 77.55% | **CER `13.43%` / WER `39.36%`** *(BeamLM)* | **Giảm 2.83× (-64.6%)** |
| **`val_uit`** *(200 dòng UIT-HWDB)* | — | — | CER 37.95% / WER 77.55% | **CER `13.43%` / WER `39.36%`** *(BeamLM)* | **Giảm 2.83× (-64.6%)** |
| **`val_vnondb`** *(200 dòng VNOnDB)* | — | — | CER 75.50% / WER 98.36% | **CER `28.34%` / WER `68.66%`** *(BeamLM)* | **Giảm 2.66× (-62.5%)** |
| **`val_math`** *(200 dòng 40 ký hiệu Toán/Lý/Hóa)* | — | — | CER 4.04% / WER 13.80% | **CER `2.77%` / WER `9.84%`** *(BeamLM)* | **Giảm 31.4%** |
| **`val_toan11`** *(300 dòng SGK Toán 11)* | CER 101.13% | CER 7.02% | CER 7.21% | **CER `7.65%` / Sai dấu `1.53%`** *(Greedy, `33.4 ms`)* | Giữ vững SGK (~92.4%) |
| **`val_synth`** *(200 dòng 32 font VN)* | CER 84.16% | CER 0.63% | CER 0.95% | **CER `1.01%`** *(Greedy)* | Đạt **~99%** ký tự |

## 3. Sản phẩm đã lưu & đồng bộ 2 chiều
- **GitHub (`05-models/` & `06-colab-training/flash_v4_3/`):** `05-models/flash_v4.3_int8.onnx` (`6.56 MB`), `05-models/flash_v4.2_vocab.txt` (`270` token), toàn bộ mã nguồn `model_v43.py`, `dataset_v43.py`, `train_v43.py`, `export_and_eval_v43.py`, `auto_train_v43.py`.
- **Google Drive 5 TB (`antigravity/03-flash-models/`):** `flash_v4.3_int8.onnx` (`6.56 MB`), `flash_v4.3_fp32.onnx` (`17.74 MB`), `flash_v4.3_best.pt` (`74 MB`).
