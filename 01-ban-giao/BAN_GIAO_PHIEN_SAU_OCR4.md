# BÀN GIAO TOÀN BỘ — SIÊU OCR v4 (4 CHẾ ĐỘ)

- **Ngày bàn giao:** 2026-12-23
- **GitHub Repo:** `https://github.com/tung116201013/sieu-ocr-v3-tron-bo` (Private, branch `main`)
- **Commit mới nhất trước file bàn giao:** `84835c7`
- **Google Drive nguồn ban đầu:** `sieu-ocr-v3-tron-bo.zip` (folder ID `1ewXQguZuoERR7HFduhKqFciQLL9lH3S3`)
- **Google Drive lưu kết quả Colab:** `MyDrive/sieu-ocr-v4/flash/`

---

## 1. Cấu trúc thư mục repo hiện tại

| Thư mục / Tệp | Nội dung chính |
| --- | --- |
| `01-ban-giao/` | Tài liệu bàn giao cũ (`BAN_GIAO_CLAUDE_OCR3.md`, `GIAO_VIEC_HYDROGEN_OCR3.md`, ...) + file này |
| `02-bao-cao/` | Báo cáo tổng hợp v3 (`BAO_CAO_TONG_HOP.md`, `manifest.json`) |
| `03-ma-nguon-ocr3/` | Mã nguồn OCR v3 (`localOcr.ts`, `server.ts`, `core.ts`, `ocr3-lo*.js`) + **mới:** `ocr4-tiers.ts` (cấu hình 4 chế độ + Confidence Router gọi Gemini / OpenAI-compatible Vision API) |
| `04-du-lieu/` | `vi-distilled.json`, `am_tiet_vi.txt`, `sampleGroundTruth.ts`, 6 ảnh mẫu `samples/` |
| `05-models/` | Toàn bộ trọng số ONNX + `unified_models.json` + **mới:** `flash_ocr_int8.onnx` (2.2 MB) & `flash_vocab.txt` (690 B) |
| `06-colab-training/` | 2 notebook Google Colab (`train_flash_crnn.ipynb`, `finetune_standard_pro.ipynb`) + `THAM_KHAO_MODEL_VA_DATASET.md` |
| `07-tham-khao/` | 2 repo tham khảo đã clone: `handwritten-ocr` (SVTR + LCNetV3 + export ONNX) và `ConvertVietOcr2Onnx` |
| `08-unified-model/` | Master Model (`unified_ocr_arch.py`, `master_manifest.json`), `split_tiers.py` và 4 manifest tier trong `tiers/` |

---

## 2. Trạng thái 4 chế độ (4 Tiers)

Tất cả dùng chung `det_v3.onnx` (2.4 MB) + hậu xử lý ngôn ngữ (`vi-distilled.json`, `am_tiet_vi.txt`):

| Chế độ | File manifest | Model / Nhận diện | Dung lượng | Trạng thái |
| --- | --- | --- | --- | --- |
| **Flash** | `08-unified-model/tiers/flash.json` | `det_v3.onnx` + `flash_ocr_int8.onnx` (`CRNN Tiny CTC INT8`) | **~4.6 MB** | **Đã train xong bản đầu** trên Colab T4 GPU (loss giảm từ `5.33` → `0.02`), đã tải từ Drive vào `05-models/` |
| **Bình thường (`standard`)** | `08-unified-model/tiers/standard.json` | `det_v3.onnx` + `dzngo_w8` (INT8 KV-cache) | ~40.9 MB | Sẵn sàng (tái sử dụng model v3) |
| **Pro** | `08-unified-model/tiers/pro.json` | `det_v3.onnx` + `dzngo_w8` + `vudang_fp16` + beam search | ~115.9 MB | Sẵn sàng (100% offline) |
| **Pro + AI (`pro_api`)** | `08-unified-model/tiers/pro_api.json` | Như `pro` + Confidence Router gọi Vision API (`api_fallback_confidence: 0.78`) | ~115.9 MB + API | Đã có sẵn code router trong `03-ma-nguon-ocr3/ocr4-tiers.ts` |

---

## 3. Các lỗi Colab đã sửa xong trong `train_flash_crnn.ipynb`

Phiên sau **không cần sửa lại** các lỗi sau (đã commit lên `origin/main`):
1. `RuntimeError: Input type (double) and bias type (float)` → đã thêm `.astype(np.float32)` và `imgs = imgs.to(device).float()` (`c5afaed`).
2. `ModuleNotFoundError: No module named 'onnxscript'` → đã thêm `onnxscript` vào `!pip install` (`e9a1bc1`).
3. Exporter `dynamo` mới lỗi với `nn.GRU` → đã thêm `dynamo=False` (`79e9744`).
4. `nn.AdaptiveAvgPool2d((1, None))` lỗi khi export ONNX → đã thay bằng `nn.AvgPool2d((4, 1))` (`533c2fb`).
5. Đã xuất thành công: `FP32: 3.18 MB` → `INT8: 2.29 MB -> /content/drive/MyDrive/sieu-ocr-v4/flash/flash_ocr_int8.onnx`.

---

## 4. Việc cần làm tiếp ở phiên sau (Ưu tiên từ trên xuống)

1. **Tích hợp `flash_ocr_int8.onnx` và `ocr4-tiers.ts` vào app thật** (`03-ma-nguon-ocr3/localOcr.ts` và `server.ts`) để chọn được đủ 4 chế độ (`flash`, `standard`, `pro`, `pro_api`).
2. **Nâng cấp dữ liệu huấn luyện cho `Flash`:** bản hiện tại mới train nhanh 10 epochs trên bộ câu mẫu tổng hợp ít. Cần nạp thêm câu tiếng Việt (từ `04-du-lieu/am_tiet_vi.txt` hoặc dataset mở `5CD-AI/Viet-OCR-VQA-flash2` / `daominhwysi/vietnamese-ocr`), nhiều font chữ, và train 50–100 epochs trên Colab T4.
3. **Fine-tune `Standard` & `Pro`** bằng `06-colab-training/finetune_standard_pro.ipynb` để cải thiện ảnh lưới/bảng dày đặc (`vietocr_sample` đang 59.4% CER).
4. **Đánh giá benchmark** cả 4 chế độ trên cùng bộ ảnh mẫu `04-du-lieu/samples/` + `sampleGroundTruth.ts` (đo CER / WER / lỗi dấu / tốc độ).
