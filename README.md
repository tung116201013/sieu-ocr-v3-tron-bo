# Siêu OCR v3 — Gói trọn bộ (Model · Bàn giao · Báo cáo · Dữ liệu)

Đóng gói lúc: 2026-12-23T10:34:00.305Z (37 tệp)

## Cấu trúc thư mục

- `01-ban-giao/` — **Tài liệu bàn giao**: Hướng dẫn ghép 3 khối OCR v3 vào index.html (trước cfsync.js), chữ ký LIBX.ocr2.*, tài liệu giao việc gốc và bản nền 4 khối Dobai v2.1.
- `02-bao-cao/` — **Báo cáo tổng hợp & tự rà**: Bảng tự rà ràng buộc kỹ thuật, Mục D minh bạch nguồn chưng cất & ngưỡng đánh giá, bảng kết quả đối chiếu đáp án chuẩn và manifest kiểm chứng SHA-256.
- `03-ma-nguon-ocr3/` — **Mã nguồn OCR v3 & Bộ thử**: Trọn bộ 3 lô JS thuần IIFE (Lô 1–3), bộ thử offline v3 + hồi quy v2.1, lõi TypeScript kèm unit test, máy chủ ONNX và script chưng cất từ điển.
- `04-du-lieu/` — **Dữ liệu ngôn ngữ & Ảnh mẫu**: Dữ liệu chưng cất vi-distilled.json (26.000 bigram, 1.926 trigram, 303 từ EN), từ điển âm tiết am_tiet_vi.txt, đáp án chuẩn và 6 ảnh mẫu kiểm thử.
- `05-models/` — **Trọng số Model ONNX & Vocab (~114 MB)**: Toàn bộ 8 tệp trọng số ONNX và từ vựng đã kiểm chứng: chữ viết tay vudang449 FP16, chữ in dzngo INT8 KV-cache, phát hiện dòng DBNet v3 và cấu hình vietocr.json.

## Hướng dẫn nhanh

1. Đọc `01-ban-giao/BAN_GIAO_CLAUDE_OCR3.md` để ghép 3 khối `ocr3-lo1.js`, `ocr3-lo2.js`, `ocr3-lo3.js` vào `index.html`.
2. Chép `04-du-lieu/vi-distilled.json` và `04-du-lieu/am_tiet_vi.txt` vào đường dẫn tĩnh `/ocr3/vi-distilled.json` và `/ocr/am_tiet_vi.txt`.
3. Để chạy suy luận ONNX cục bộ (`POST /api/local-ocr`), đặt các tệp trong `05-models/` vào `/tmp/ocr3-models-cache` (hoặc phục vụ qua `/ocr/vietocr/*`).
4. Xem `02-bao-cao/BAO_CAO_TONG_HOP.md` và `manifest.json` để kiểm chứng toàn bộ dung lượng và mã băm SHA-256.

## Nâng cấp v4 — 4 Chế độ & Huấn luyện trên Google Colab

- **`03-ma-nguon-ocr3/ocr4-tiers.ts`** — Cấu hình 4 chế độ (`flash`, `standard`, `pro`, `pro_api`) + Confidence Router & adapter gọi AI Vision API bên ngoài (Gemini hoặc OpenAI-compatible).
- **`06-colab-training/train_flash_crnn.ipynb`** — Notebook Colab (T4 GPU) huấn luyện model **Flash** (CRNN Tiny CTC) và xuất `flash_ocr_int8.onnx` (≤ 12 MB).
- **`06-colab-training/finetune_standard_pro.ipynb`** — Notebook Colab (T4 GPU) fine-tune model **Bình thường (Standard)** và **Pro** (VietOCR).
