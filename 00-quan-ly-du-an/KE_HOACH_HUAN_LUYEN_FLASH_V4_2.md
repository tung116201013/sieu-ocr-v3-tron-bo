# Kế Hoạch Nâng Cấp & Huấn Luyện Flash OCR v4.2 — Hệ Thống Document OCR Toàn Diện (Offline CPU)

*Ngày lập: 26/12/2026 — Kế thừa nền tảng Flash v4.1 (`05-models/flash_v4.1_int8.onnx`, Toán 11 CER `7.02%`, Synth CER `0.63%`, VietHTR CER `39.50%`).*

---

## 1. Mục tiêu đầu ra & Nguyên tắc thiết kế
Đáp ứng đầy đủ 8 năng lực thực chiến của người dùng trên **CPU offline** (nhanh, nhẹ, sạch, dùng ngay được):
1. **Chữ in & đa phông chữ tiếng Việt:** CER **< 3.5%** trên SGK/tài liệu thực tế, **< 0.5%** trên đa phông, sai dấu **< 0.8%**.
2. **Chữ viết tay tiếng Việt:** Kéo CER từ `39.50%` (v4.1) xuống **< 12–15%** (kể cả viết nghiêng, nét mảnh/đậm, giấy ô ly).
3. **Bảng biểu (Tables):** Giữ đúng cấu trúc hàng/cột/ô gộp và xuất chuẩn bảng Markdown (`| ... |`).
4. **Hình ảnh & Sơ đồ (Figures / Diagrams):** Tự cắt lưu ảnh (`assets/fig_*.png`), nhận diện nhãn/chú thích bên trong sơ đồ và chèn đúng vị trí trong tài liệu.
5. **Công thức Toán / Lý / Hóa (Inline & Display 2D):** Công thức 1 dòng đọc trực tiếp bằng Flash v4.2 (mở rộng từ điển ký hiệu phổ thông); công thức 2D phức tạp (phân số, căn thức, tích phân, hệ phương trình, ma trận) chuyển chuẩn **LaTeX** (`$...$` / `$$...$$`).
6. **Giữ định dạng bố cục (Layout & Reading Order):** Tự nhận diện tiêu đề (`#`, `##`, `###`), danh sách, cột đôi, hộp đóng khung, chú thích chân trang.
7. **Xuất 2 định dạng sạch hoàn chỉnh:**
   - **File Markdown (`.md`):** giữ đủ tiêu đề, đoạn văn, bảng biểu, LaTeX, ảnh/sơ đồ và chú thích.
   - **File văn bản thuần (`.txt`):** sạch sẽ, bỏ thẻ thừa, giữ xuống dòng tự nhiên, dễ tìm kiếm/copy.

> **Nguyên tắc kiến trúc then chốt (Hybrid Modular Pipeline):**
> Thay vì ép một mạng CTC 5 MB làm mọi việc (không khả thi về mặt toán học với công thức 2D và bố cục nhiều cột), **Flash v4.2** kết hợp **6 module chuyên biệt siêu nhẹ chạy ONNX trên CPU** — chỉ kích hoạt module bảng/công thức khi trang thực sự có vùng đó, nhờ vậy vẫn cực nhanh trên trang văn bản thường mà đạt chất lượng gần tương đương VLM nặng 4B trên trang SGK phức tạp.

---

## 2. Kiến trúc tổng thể Flash v4.2 Document Engine

```text
Ảnh chụp / Scan / PDF Page
  │
  ▼ [Module 0] Tiền xử lý ảnh (Thuần OpenCV, 0 MB)
    • Tự xoay / nắn thẳng (deskew), khử bóng đổ điện thoại, cân bằng sáng nền
    • Tham khảo: github.com/mr-r0ot/Image-enhancement-model-for-OCR
  │
  ▼ [Module 1] Phân tích bố cục trang (Layout Analysis — ONNX)
    • Model: PaddlePaddle/PP-DocLayoutV4_onnx
    • Phân vùng: Title / Text / List / Table / Formula (2D) / Figure & Diagram / Caption
    • Sắp xếp thứ tự đọc chuẩn (Reading Order cho trang 1 cột, 2 cột, hộp đóng khung)
  │
  ├──► Vùng Văn bản / Tiêu đề / Viết tay / Chú thích
  │      ├─ [Module 2] Cắt dòng: PaddlePaddle/PP-OCRv6_tiny_det_onnx (thay det_v3.onnx)
  │      ├─ [Module 3] Nhận dạng dòng: Flash v4.2 (RepSVTR + SGM + QAT, ~4.8–5.5 MB INT8)
  │      └─ [Module 3B] Giải mã: CTC Prefix Beam Search + Language Model (KenLM / vi-distilled.json)
  │
  ├──► Vùng Bảng biểu (Table)
  │      ├─ [Module 4A] Cấu trúc bảng: PaddlePaddle/SLANet_plus (ONNX) → tọa độ ô + rowspan/colspan
  │      └─ Dùng Module 2 + 3 (Flash v4.2) đọc chữ trong từng ô → xuất chuẩn Markdown Table
  │
  ├──► Vùng Công thức 2D (Formula)
  │      └─ [Module 4B] Chuyên gia LaTeX: strangelab/pix2text-mfr-1.5-onnx-cache (hoặc PP-FormulaNet_plus-S)
  │         → Xuất chuẩn LaTeX ($...$ / $$...$$), tự kiểm tra cú pháp ngoặc {} hợp lệ
  │
  └──► Vùng Hình ảnh / Sơ đồ (Figure / Diagram)
         ├─ Lưu ảnh crop sạch vào assets/fig_<page>_<idx>.png
         └─ Chạy Module 2 + 3 đọc nhãn chữ bên trong sơ đồ (giống vietocr_page.jpg)
  │
  ▼ [Module 5] Document Assembler & Post-Processor
    • Chuẩn hóa Unicode NFC, sửa dấu tiếng Việt theo ngữ cảnh, ghép dòng ngắt giữa câu
    • Xuất đồng thời: <ten_file>.md (Markdown chuẩn) + <ten_file>.txt (Text thuần sạch)
```

---

## 3. Kế hoạch huấn luyện lõi nhận dạng `Flash v4.2` (Model tự huấn luyện)

### A. Nâng cấp kiến trúc & kỹ thuật huấn luyện (từ `flash_v4.1_best.pt`)
1. **Giữ xương sống `FlashRepSVTR` (`H=48px`, `4.62M` params) + Warm-start trực tiếp từ `flash_v4.1_best.pt`:**
   - Mở rộng `flash_v4.2_vocab.txt` từ `230` → **`~265` ký tự** (giữ nguyên 230 ký tự đầu để tương thích ngược, nối thêm các ký hiệu toán/khoa học 1 dòng phổ biến: `± × ÷ ≤ ≥ ≠ ≈ ∞ √ π α β γ δ Δ θ λ μ σ ω ° ′ ″ ∈ ∉ ⊂ ∪ ∩ ∀ ∃ → ⇒ ⇔ ∑ ² ³ ₀ ₁ ₂ ₃`).
2. **Bổ sung nhánh `SGM` (Semantic Guidance Module — theo bài báo ICCV 2025 `Topdu/OpenOCR` SVTRv2):**
   - Trong lúc train: gắn thêm 1 nhánh dự đoán ngữ cảnh trái-phải (`SGM`, loss phụ `0.15 × L_sgm`) để ép `svtr_encoder` học cấu trúc âm tiết & dấu tiếng Việt.
   - Khi xuất ONNX: **cắt bỏ hoàn toàn nhánh `SGM`** → dung lượng & tốc độ inference **không đổi**, nhưng chữ viết tay và dấu chồng cải thiện rõ rệt.
3. **Nâng cấp Augmentation thực chiến bằng `Augraphy` + `StraUG`:**
   - Cài `augraphy` ([github.com/sparkfish/augraphy](https://github.com/sparkfish/augraphy)) và tích hợp các hiệu ứng tài liệu thật: bóng đổ điện thoại, giấy ô ly/ngả vàng, mực nhòe/đứt nét, gáy sách cong, ảnh scan mờ, nén JPEG mạnh.
   - Kết hợp phép biến dạng chữ viết tay kiểu `StraUG` (uốn cong nhẹ, nghiêng chữ ±8°, co giãn nét bút).
4. **Lượng tử hóa không rớt điểm (`QAT` hoặc `Selective INT8`):**
   - Chạy 1 chặng ngắn **QAT (Quantization-Aware Training)** cuối cùng hoặc giữ **Selective INT8 Per-Channel** (đã chứng minh trên v4.1 chỉ lệch `0.05%` CER so với FP32 trên Toán 11). Mục tiêu: **`~4.8–6.0 MB`**, tốc độ **< 25 ms/dòng CPU**.
5. **Tích hợp `CTC Prefix Beam Search + KenLM / vi-distilled.json`:**
   - Dùng `pyctcdecode` (Python) và port thuật toán Prefix Beam Search nhẹ (~60 dòng TypeScript, tham khảo `Reza2kn/shenava-ctc-beam`) vào `03-ma-nguon-ocr3/localOcr.ts`.
   - Huấn luyện file KenLM 3-gram/4-gram tiếng Việt siêu gọn (~3–5 MB nhị phân) từ từ điển `am_tiet_vi.txt` + 133 trang Toán 11 + corpus văn bản Việt → giảm thêm **15–30% lỗi sai dấu & từ viết tay** miễn phí.

### B. Kho dữ liệu huấn luyện tổng hợp (~55,000–70,000 dòng sạch đa miền)
| Nguồn dữ liệu | Nguồn tải / Vị trí | Quy mô dự kiến | Vai trò chính |
| :--- | :--- | :---: | :--- |
| **1. SGK Toán 11 Gold Standard** *(đã có)* | `/home/antigravity/flash_v4_train/dataset/toan11/` | 2,788 train / 447 val | Chuẩn SGK, ký hiệu toán 1 dòng |
| **2. 7 bộ PDF SGK/Đề ôn (678 trang)** *(đã tải từ Drive 5 TB)* | `/home/antigravity/flash_v4_train/data/pdf-dataset-v4-7pdfs.zip` | ~12,000–15,000 dòng | Cắt bằng `PP-OCRv6_tiny_det`, lọc pseudo-label độ tin cậy cao (`>= 0.90` đồng thuận `dzngo_w8` + `PP-OCRv6_rec`) |
| **3. HANDS-VNOnDB Line** *(viết tay chuẩn)* | HF: `vklinhhh/2_vnondb_line` | ~6,500 train / 500 val | Viết tay tự do 200 người Việt, giàu dấu thanh |
| **4. UIT-HWDB** *(viết tay học sinh/SV)* | HF: `vng08/UIT-HWDB` / `tazuneru/UIT-HWDB-Vietnamese-OCR` | ~8,000 train / 500 val | Chữ viết tay giấy vở, đa dạng nét bút |
| **5. VietHTR-Line (đủ cả 2 shard)** | HF: `HenryBui/vietnamese_handwriting_line_ocr` (shard 0 + 1) | ~6,900 train / 200 val | Viết tay dòng dài thực tế (lọc chống rò rỉ `hw_0`/`hw_1`) |
| **6. Văn bản in thực tế & Ảnh khó** | HF: `niits/vietnamese-legal-ocr`, `SEACrowd/vintext`, `GiangLuu/historical-vietnamese-newspaper-ocr` | ~8,000 dòng | Hành chính, biển bảng, ảnh chụp nghiêng, báo scan cũ |
| **7. Synth đa phông + `Augraphy` + Ký hiệu Toán** | Sinh tự động (32+ font TTF + Google Fonts VN + `Augraphy`) | ~15,000 dòng | Phủ 100% 8,875 âm tiết + ký hiệu toán/lý/hóa + giả lập ảnh chụp/giấy ô ly |

---

## 4. Lộ trình thực thi 6 giai đoạn (chạy theo chặng an toàn trên máy ảo CPU)

### Giai đoạn 1 — Thu thập & Hợp nhất dữ liệu đa miền (~15–25 phút)
- Tải `vklinhhh/2_vnondb_line`, `vng08/UIT-HWDB`, `HenryBui/vietnamese_handwriting_line_ocr` (shard 1/2), `niits/vietnamese-legal-ocr`, `SEACrowd/vintext`.
- Giải nén và cắt dòng chọn lọc từ `pdf-dataset-v4-7pdfs.zip` (chỉ giữ dòng đồng thuận confidence cao).
- Cài `augraphy`, sinh bộ Synth v2 (bổ sung font viết tay tiếng Việt + ký hiệu toán học + giấy ô ly/bóng đổ).
- Chạy script kiểm tra **0% data leakage** so với toàn bộ tập `val` và `04-du-lieu/samples/`.

### Giai đoạn 2 — Dựng & Kiểm thử các module Document ONNX (~10 phút)
- Tải & kiểm thử trên máy ảo CPU:
  - `PaddlePaddle/PP-DocLayoutV4_onnx` (phân tích bố cục trang).
  - `PaddlePaddle/PP-OCRv6_tiny_det_onnx` (cắt dòng mới, đo so sánh với `det_v3.onnx` trên `vietocr_sample.png` & Toán 11).
  - `PaddlePaddle/SLANet_plus` (cấu trúc bảng biểu).
  - `strangelab/pix2text-mfr-1.5-onnx-cache` (công thức 2D → LaTeX).

### Giai đoạn 3 — Nâng cấp mã nguồn `Flash v4.2` (`SGM` + Vocab 265 + `Augraphy` + `Beam Search`)
- Tạo thư mục `06-colab-training/flash_v4_2/`:
  - Mở rộng `fc` giữ nguyên trọng số 230 ký tự cũ từ `flash_v4.1_best.pt`, chỉ khởi tạo thêm ~35 ký hiệu toán mới.
  - Bổ sung nhánh `SGM` tùy chọn lúc train (tự bỏ khi `export_onnx.py`).
  - Tích hợp `Augraphy` pipeline nhẹ (xác suất 35% để không làm chậm CPU).

### Giai đoạn 4 — Huấn luyện `Flash v4.2` theo chặng (Curriculum Learning, 7 phút/chặng + `--resume`)
- **Chặng A (Cân bằng đa miền — 4–5 chặng, ~1,000 steps):** Trộn đều Chữ in SGK (30%) + Viết tay VNOnDB/UIT/VietHTR (45%) + Ảnh khó/Synth Augraphy (25%), LR `8e-4 → 3e-4`.
- **Chặng B (Tinh chỉnh thực chiến — 2–3 chặng, ~500 steps):** Giảm LR `2e-4 → 5e-5`, ưu tiên ảnh thực (Toán 11 + 7 PDF + VNOnDB + UIT-HWDB + VietHTR), bật EMA.
- **Chặng C (Nén lượng tử hóa):** Xuất `flash_v4.2_fp32.onnx` và `flash_v4.2_int8.onnx` (QAT / Selective INT8), kiểm chứng argmax agreement & CER không tụt quá `0.3%`.

### Giai đoạn 5 — Xây dựng Pipeline Document OCR hoàn chỉnh (`flash_doc_ocr.py` & cập nhật `localOcr.ts`)
- Viết CLI & module Python hoàn chỉnh `06-colab-training/flash_v4_2/doc_ocr_pipeline.py`:
  - Nhận đầu vào: 1 ảnh (`.png/.jpg`), thư mục ảnh, hoặc file `.pdf`.
  - Chạy đủ 6 module (`Enhance → Layout → Det v6 → Flash v4.2 + CTC Beam Search/LM → Table SLANet / Formula LaTeX / Figure Crop → Assembler`).
  - Xuất tự động **`output.md`** (Markdown sạch kèm `assets/` ảnh sơ đồ, bảng `|...|`, công thức `$...$`/`$$...$$`) và **`output.txt`** (text thuần sạch).
- Tích hợp `flash_v4.2_int8.onnx` (`H=48px`, RGB) + CTC Beam Search + `PP-OCRv6_tiny_det` vào `03-ma-nguon-ocr3/localOcr.ts` và `05-models/unified_models.json`.

### Giai đoạn 6 — Kiểm định toàn diện & Đồng bộ 2 chiều
- Chấm điểm đối chứng **3 thế hệ: Flash v3 cũ vs Flash v4.1 vs Flash v4.2 (+ Beam Search)** trên:
  1. `val_toan11` (SGK Toán 11 — chữ in + ký hiệu)
  2. `val_viethtr` + `val_vnondb` + `val_uit` (chữ viết tay)
  3. `val_synth` (32+ phông chữ)
  4. `04-du-lieu/samples/` (6 ảnh chuẩn)
  5. **Kiểm thử xuất `.md` & `.txt` end-to-end** trên 5 trang mẫu khó nhất của SGK Toán 11 (có đủ: tiêu đề, bảng biểu, hình vẽ/sơ đồ, công thức 2D) và đối chiếu trực tiếp với `gold_standard/*.md`.
- Viết báo cáo `02-bao-cao/BAO_CAO_FLASH_V4_2_DOCUMENT_OCR.md`, cập nhật `TIEN_DO_VA_DA_LAM.md` & `MUC_LUC_BO_CUC_FILE.md`, đồng bộ lên GitHub và Google Drive 5 TB (`sync_all.py`).

---

## 5. Chỉ tiêu nghiệm thu (Definition of Done)
| Hạng mục | Flash v3 cũ | Flash v4.1 hiện tại | **Mục tiêu Flash v4.2** |
| :--- | :---: | :---: | :---: |
| **SGK Toán 11 (CER / Sai dấu)** | 101.13% / 12.99% | 7.02% / 1.21% | **< 3.5% / < 0.8%** |
| **Đa phông chữ VN (CER)** | 84.16% | 0.63% | **< 0.5%** |
| **Chữ viết tay thực tế (CER)** | 96.84% | 39.50% | **< 12–15%** |
| **Mẫu viết tay `hw_0` / `hw_1` (CER)** | 88.0% / 90.9% | 26.7% / 19.7% | **< 8% / < 8%** |
| **Bảng biểu, Công thức 2D, Sơ đồ, Bố cục** | Không hỗ trợ | Chỉ cắt dòng phẳng | **Đầy đủ (Layout + SLANet + LaTeX MFR + Figure Crop)** |
| **Đầu ra tệp** | Chuỗi text phẳng | Chuỗi text phẳng | **Xuất `.md` chuẩn sạch + `.txt` thuần + `assets/`** |
| **Dung lượng lõi Flash / Tổng gói Doc** | 2.2 MB | 6.52 MB | **~5–6 MB (lõi Flash) / ~30–45 MB (full Doc offline)** |
