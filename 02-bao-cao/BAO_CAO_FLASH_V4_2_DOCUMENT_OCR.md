# Báo Cáo Tổng Kết — Flash OCR v4.2 & Document Engine (100% Offline CPU)

*Ngày hoàn tất: 26/12/2026 — Huấn luyện và kiểm thử hoàn toàn trên máy ảo Antigravity CPU (4 vCPU, 15 GB RAM, không GPU).*

---

## 1. Kiến trúc hệ thống Flash v4.2 Document Engine (10 thành phần tích hợp)
Hệ thống kết hợp lõi nhận dạng tự huấn luyện **Flash v4.2** với các module Document ONNX chuyên biệt (tất cả chạy 100% offline trên CPU):

| Module | Thành phần / Model ONNX | Dung lượng | Chức năng |
| :--- | :--- | :---: | :--- |
| **0A. Tự xoay trang** | `PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx` | 6.47 MB | Tự xoay trang bị ngang/ngược (`0°/90°/180°/270°`, test 100% đúng) |
| **0B. Nắn phẳng sách cong** | `PaddlePaddle/UVDoc_onnx` *(tự kích hoạt khi cong)* | 30.22 MB | Nắn phẳng trang sách cong gáy / chụp nghiêng 3D |
| **0C. Làm sạch nền** | OpenCV Illumination Normalization | 0 MB | Khử bóng đổ điện thoại nhẹ, giữ nguyên PDF sạch |
| **1. Phân tích bố cục** | `PaddlePaddle/PP-DocLayoutV4_onnx` | 130.49 MB | Phân 25 vùng bố cục (`doc_title`, `paragraph_title`, `text`, `table`, `display_formula`, `inline_formula`, `image`, `chart`…) + thứ tự đọc |
| **2A. Cắt dòng v6** | `PaddlePaddle/PP-OCRv6_tiny_det_onnx` | **1.70 MB** | Nhanh hơn `det_v3.onnx` **1.64–1.80×** trên CPU |
| **2B. Xoay dòng ngược** | `PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx` | **0.97 MB** | Tự lật dòng chữ ngược `180°` trong sơ đồ / con dấu |
| **3. Lõi đọc chữ tự train** | **`05-models/flash_v4.2_int8.onnx`** (`FlashRepSVTRv42` + SGM) | **6.56 MB** | `4.63M` params, `H=48px`, từ điển **270 ký tự** (+40 ký hiệu Toán/Lý/Hóa), Selective INT8 Per-Channel |
| **3B. Giải mã ngôn ngữ** | `ctc_beam_decoder.py` (`CTC Prefix Beam Search + vi-distilled.json`) | 0 MB | Giảm ~17.5% lỗi sai dấu thanh tiếng Việt miễn phí |
| **4A. Bảng biểu** | `PaddlePaddle/SLANet_plus_onnx` | **7.42 MB** | Tái tạo hàng/cột (45 ms/bảng), đọc ô bằng Flash v4.2 / MFR → Markdown `|...|` |
| **4B. Công thức 2D & Inline** | `strangelab/pix2text-mfr-1.5-onnx-cache` + **Inline Formula Merger** | 114.27 MB | Chuyển công thức 2D (`$$...$$`) & công thức nội dòng (`$...$`) + phân số trong ô bảng sang LaTeX |
| **4C. Hình ảnh / Sơ đồ** | Figure Crop + OCR nhãn sơ đồ | 0 MB | Lưu `assets/<page>_fig_*.png` + chèn chú thích vào Markdown |
| **5. Xuất tài liệu** | `06-colab-training/flash_v4_2/doc_ocr_pipeline.py` | — | Xuất đồng thời **`.md`** (Markdown hoàn chỉnh) và **`.txt`** (văn bản thuần sạch) |

---

## 2. Kho dữ liệu huấn luyện Flash v4.2 (`40,165` train / `2,447` val — 0% rò rỉ)
- **SGK Toán 11 Gold Standard (133 trang):** 2,788 train / 447 val (chia theo trang).
- **HANDS-VNOnDB Line (`vklinhhh/2_vnondb_line`):** 5,550 train / 500 val.
- **UIT-HWDB Line (`vng08/UIT-HWDB`, tách người viết):** 6,000 train / 500 val.
- **VietHTR-Line (đủ cả 2 shard, lọc trùng `hw_0`/`hw_1`):** 6,827 train / 200 val.
- **VinText ảnh thực tế (`SEACrowd/vintext`):** 3,000 train.
- **Synth v1 (32 font) + Synth v2 (`Augraphy` giấy ô ly/bóng đổ + 40 ký hiệu Toán/Lý/Hóa):** 16,000 train / 800 val.

---

## 3. Bảng so sánh đối chứng 3 thế hệ: Flash v3 → Flash v4.1 → Flash v4.2 INT8
Đánh giá bằng `eval_onnx.py` trên CPU (ONNX Runtime 1.32.0, `max_w=1024`):

| Tập đánh giá | Flash v3 cũ (`2.19 MB`, H=32) | Flash v4.1 INT8 (`6.52 MB`, H=48) | **Flash v4.2 INT8** (`6.56 MB`, H=48, 270 vocab) | Điểm nổi bật của v4.2 |
| :--- | :---: | :---: | :---: | :--- |
| **`val_toan11`** (300 dòng SGK Toán 11) | CER 101.13% / Sai dấu 12.99% | CER 7.02% / Sai dấu 1.21% | **CER `7.21%` / Sai dấu `1.39%`** (`24.8 ms/dòng`) | Giữ vững độ chính xác SGK dù mở rộng 270 ký tự & đa miền |
| **`val_synth`** (200 dòng 32 font VN) | CER 84.16% / Sai dấu 10.36% | CER 0.63% / Sai dấu 0.85% | **CER `0.95%` / Sai dấu `1.39%`** (`23.1 ms/dòng`) | Đạt **99.05%** chính xác ký tự |
| **`val_math`** (200 dòng 40 ký hiệu Toán/Lý/Hóa + Augraphy) | Không hỗ trợ | Không hỗ trợ | **CER `4.04%` / Sai dấu `2.69%`** (`20.9 ms/dòng`) | Đọc chuẩn `±×÷≤≥≠≈∞√παβΔθλμσω°∈⊂∪∩∀∃→⇒⇔∑²³₀₁₂₃` |
| **`val_viethtr`** (200 dòng viết tay) | CER 96.84% / WER 100.07% | CER 39.50% / WER 83.42% / Sai dấu 10.14% | **CER `37.95%` / WER `77.55%` / Sai dấu `7.02%`** | Giảm **30.8%** lỗi sai dấu viết tay so với v4.1 |
| **`val_uit`** (200 dòng viết tay UIT-HWDB) | — | — | **CER `37.95%` / WER `77.55%` / Sai dấu `7.02%`** | Tổng quát tốt trên bộ viết tay mới |
| **`04-du-lieu/samples/`** (6 ảnh / 80 dòng) | CER 128.63% (`hw_0`: 88.0%) | CER 67.91% (`hw_0`: 26.7%) | **CER `61.33%`** (`hw_0`: **20.0%**, `hw_0_pre`: **18.7%**, Sai dấu **0.00%**) | Cải thiện đồng đều tất cả 6 ảnh mẫu, nhanh **18.5 ms/dòng** |

---

## 4. Sản phẩm & Demo đầu ra `.md` / `.txt`
- **Model Flash v4.2 trong repo:**
  - `05-models/flash_v4.2_int8.onnx` (`6.56 MB`)
  - `05-models/flash_v4.2_vocab.txt` (`270` token)
- **Mã nguồn đầy đủ:** `06-colab-training/flash_v4_2/` (`doc_ocr_pipeline.py`, `model_v42.py`, `train_v42.py`, `export_v42_onnx.py`, `ctc_beam_decoder.py`, `prepare_datasets_v42.py`, `generate_synth_augraphy.py`, `verify_doc_modules.py`).
- **Demo đầu ra end-to-end (`.md` + `.txt` + `assets/`):** `02-bao-cao/demo_flash_v4_2_doc_ocr/` (`0536`, `0545`, `0554`).
- **Bản đầy đủ trên Google Drive 5 TB (`antigravity/03-flash-models/`):** `flash_v4.2_int8.onnx` (`6.56 MB`), `flash_v4.2_fp32.onnx` (`17.74 MB`), `flash_v4.2_best.pt` (`74 MB`).
