# Miêu Tả Dự Án — Siêu OCR (v3 → v4)

## 1. Mục tiêu dự án
Xây dựng hệ thống **OCR tiếng Việt + công thức Toán/Lý/Hóa (LaTeX/Markdown)** chạy nhanh, nhẹ, chính xác cao (kể cả trên thiết bị yếu / trình duyệt ONNX / CPU), phục vụ số hóa sách giáo khoa, đề thi, tài liệu học tập tiếng Việt và bài viết tay.

## 2. Kiến trúc hệ thống & các dòng model
Dự án gồm 2 nhánh chính bổ trợ cho nhau:

1. **Nhánh Tạo Dữ Liệu Giáo Viên (OCR Teachers + Gold Standard):**
   - Dùng 4 model OCR VLM/Document cục bộ (`LightOnOCR-3-4B`, `PaddleOCR-VL-1.8`, `Xiaomi-OCR-0`, `OXR-1.0`) chạy trên ảnh trang sách giáo khoa tiếng Việt.
   - Kết hợp đội **7 agent Gemini Helium** gõ tay và kiểm định chéo từng trang theo 2 vòng (so ảnh gốc với đáp án chuẩn và 4 model) để tạo bộ **Gold Standard** sạch tuyệt đối cho huấn luyện và distillation.

2. **Nhánh Model Sản Phẩm Tự Huấn Luyện (Flash & Unified OCR):**
   - **Flash OCR v3 (hiện tại):** `FlashCRNN` (`0.79M` tham số, đầu vào xám `32px`, 4 tầng Conv + 2 tầng BiGRU + CTC, `2.19 MB` INT8 ONNX tại `05-models/flash_ocr_int8.onnx`). Nhẹ và rất nhanh nhưng còn hạn chế ở dấu tiếng Việt phức tạp và công thức toán.
   - **Flash OCR v4.1 (mục tiêu nâng cấp sắp huấn luyện):** Nâng cấp lên kiến trúc nhẹ SOTA **SVTRv2-Tiny / PP-LCNetV3** (tham khảo `Topdu/OpenOCR` và `PaddleOCR` PP-OCRv5/v6):
     - Chiều cao đầu vào `48px` (bắt dấu tiếng Việt sắc nét hơn hẳn `32px`).
     - Tích hợp **FRM** (Feature Rearrangement Module) + **SGM** (Semantic Guidance Module — chỉ dùng lúc train, bỏ hoàn toàn lúc inference nên không tốn tốc độ).
     - Quy mô ~3.5M–5M tham số, xuất **INT8 ONNX (~4–5 MB)** chạy 1 lượt CTC duy nhất.
     - Huấn luyện kết hợp: dòng cắt từ bộ **Gold Standard SGK Toán 11** + dữ liệu mở tiếng Việt (`5CD-AI/VietHTR-Line`, `brianhuster/VietnameseOCRdataset`, `iAmHieu2012/vietnamese-ocr-dataset-aggregated`) + dữ liệu tổng hợp từ `am_tiet_vi.txt`.

## 3. Nền tảng lưu trữ & đồng bộ
- **Mã nguồn & dữ liệu nhẹ:** GitHub [`tung116201013/sieu-ocr-v3-tron-bo`](https://github.com/tung116201013/sieu-ocr-v3-tron-bo) (nhánh `main`).
- **Tài nguyên nặng (models GGUF/ONNX, PDF gốc, bộ ảnh ZIP, binaries):** Google Drive 5 TB, thư mục gốc **`antigravity`** (`1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ`).
