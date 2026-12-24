# BÀN GIAO PHIÊN MỚI — SIÊU OCR v4 (CẬP NHẬT 2026-12-24 — V3)

- **Ngày cập nhật:** 2026-12-24
- **GitHub Repo:** `https://github.com/tung116201013/sieu-ocr-v3-tron-bo` (nhánh `main`)
- **Commit mới nhất trước file bàn giao này:** `c9c4dcc`
- **Tài nguyên trên Google Drive:**
  - **Thư mục 9 PDF gốc:** `1qxGBnrQ-zFwn2kO787oB4CcEw_QCO_R6` — https://drive.google.com/drive/folders/1qxGBnrQ-zFwn2kO787oB4CcEw_QCO_R6
  - **Gói 665 trang scan tách từ 7 PDF (`pdf-dataset-v4-7pdfs.zip`, 470 MB):** `1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx` — https://drive.google.com/file/d/1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx/view
  - **Gói backup V2 cũ (`sieu-ocr-v4-session-output.zip`):** `1e3sApV-Pht1RC8JGoQjqqCJ-4HJfhMz3` (đã đẩy đầy đủ lên GitHub nhánh `main` ở commit `2fccb03`).

---

## 1. Những gì đã hoàn thành trong phiên này

### A. Đồng bộ toàn bộ code & dữ liệu V2 lên GitHub (`2fccb03`)
- Đã giải nén `sieu-ocr-v4-session-output.zip` và đẩy lên nhánh `main`:
  - `03-ma-nguon-ocr3/localOcr.ts`
  - `03-ma-nguon-ocr3/server.ts`
  - `06-colab-training/train_flash_crnn.ipynb`
  - `06-colab-training/extract_pdf_dataset.py`
  - `04-du-lieu/pdf-dataset-v4/` (98 dòng từ 2 PDF đáp án Vật lí 11)

### B. Tách toàn bộ 7 file PDF scan còn lại (665 trang)
- Phát hiện cả 7 file PDF còn lại **không có text layer** (100% ảnh scan).
- Đã xuất đủ **665 trang PNG** (`scanned_pages/0001.png` → `0665.png`), nén và tải lên Google Drive (`pdf-dataset-v4-7pdfs.zip`, **470 MB**, ID `1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx`).
  - `anh_sang_1.pdf`: 32 trang (`0001`–`0032`)
  - `anh_sang_2.pdf`: 32 trang (`0033`–`0064`)
  - `chup_anh_de_on_1_2.pdf`: 9 trang (`0065`–`0073`)
  - `hoahoc11_kntt.pdf`: 158 trang (`0074`–`0231`)
  - `ketnoi11_tap1.pdf`: 166 trang (`0232`–`0397`)
  - `tieng_anh_11_global_success.pdf`: 134 trang (`0398`–`0531`)
  - `toan11_tap1_kntt.pdf`: 134 trang (`0532`–`0665`)

### C. Cài đặt model giáo viên trên CPU & tạo nhãn thủ công mẫu
- Đã cài và test thành công ngay trên CPU:
  - **Tesseract 5.3.4 (`vie` + `eng`)**: đo thực tế trên 3 trang mẫu (`manual_pilot_3pages.jsonl`):
    - `chup_anh_de_on_1_2.pdf` tr. 6: **3.92s | CER = 4.9%**
    - `toan11_tap1_kntt.pdf` tr. 6: **1.92s | CER = 20.3%**
    - `hoahoc11_kntt.pdf` tr. 6: **0.91s | CER = 35.7%**
  - **VietOCR `vgg_transformer`** (~1.0s/dòng trên CPU)
- Đã gõ tay ground truth 3 trang đại diện: `04-du-lieu/pdf-dataset-v4/manual_pilot_3pages.jsonl`.

### D. Xử lý 70 trang đầu SGK Toán 11 (`toan11_tap1_kntt.pdf`) & đẩy lên GitHub
- Script tái sử dụng: `06-colab-training/teacher_label_toan11.py` (hỗ trợ `--src-dir`, `--out-dir`, `--start-page`, `--end-page`, `--start-idx`).
- **Trang 1–20 (`04-du-lieu/toan11-teacher-20pages/`, commit `0706711`, 9.6 MB):**
  - **570 dòng** ảnh (`466` dòng sạch, `103` dòng `conf < 75`).
  - Đã sửa tay **4 công thức** (`manual_fixes.jsonl`).
  - `train.txt`: **424 mẫu** | `val.txt`: **46 mẫu**.
- **Trang 21–70 (`04-du-lieu/toan11-teacher-p21-70/`, commit `c9c4dcc`, 28 MB):**
  - **1.577 dòng** ảnh (`1.308` dòng sạch, `268` dòng `conf < 75`).
  - Đã sửa tay **4 công thức** (`manual_fixes.jsonl`).
  - `train.txt`: **1.182 mẫu** | `val.txt`: **130 mẫu**.
- **Tổng cộng Toán 11 trên GitHub `main`:** **70 trang** | **2.147 dòng ảnh** | **1.606 mẫu train** + **176 mẫu val**.

---

## 2. Việc cần làm tiếp ở phiên mới (Ưu tiên từ trên xuống)

1. **Tải gói 665 trang scan** từ Google Drive (`1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx`) nếu xử lý tiếp trên máy mới.
2. **Xử lý nốt 64 trang cuối SGK Toán 11 (tr. 71–134)** bằng:
   ```bash
   python3 06-colab-training/teacher_label_toan11.py \
     --start-page 71 --end-page 134 --start-idx 602 \
     --out-dir 04-du-lieu/toan11-teacher-p71-134
   ```
3. **Sửa tay thêm các dòng công thức độ tin cậy thấp** trong:
   - `04-du-lieu/toan11-teacher-20pages/low_conf_lines.jsonl` (còn ~99 dòng)
   - `04-du-lieu/toan11-teacher-p21-70/low_conf_lines.jsonl` (còn ~264 dòng)
4. **Chạy benchmark 4 chế độ** (Flash, Bình thường, Pro, Pro + AI API) trên `04-du-lieu/samples/` đối chiếu `04-du-lieu/sampleGroundTruth.ts` và `manual_pilot_3pages.jsonl`.
5. **Mở rộng sang các sách còn lại:** `chup_anh_de_on_1_2.pdf` (9 trang), `hoahoc11_kntt.pdf` (158 trang), `tieng_anh_11_global_success.pdf` (134 trang), `ketnoi11_tap1.pdf` (166 trang), `anh_sang_1/2.pdf` (64 trang).
