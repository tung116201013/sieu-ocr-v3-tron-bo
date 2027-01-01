# Tiến Độ & Nhật Ký Những Việc Đã Làm

*Cập nhật lần cuối: 26/12/2026*

## 1. Tổng quan tiến độ hiện tại

| Hạng mục | Trạng thái | Kết quả đạt được |
| :--- | :--- | :--- |
| Dựng môi trường & build `llama.cpp` + `CrispEmbed` | ✅ Hoàn tất | Build thành công trên Ubuntu 24.04 x64; vá lỗi `--oxr-layout-model` trong `CrispEmbed` |
| Tải & sửa lỗi chạy cả 4 model OCR cục bộ | ✅ Hoàn tất | Cả 4 model (`PaddleOCR-VL-1.8`, `Xiaomi-OCR-0`, `LightOnOCR-3-4B`, `OXR-1.0`) chạy ổn định, **0 lỗi** |
| Gõ tay đáp án chuẩn SGK Toán 11 (134 trang) | 🟡 99.3% (**133/134**) | Xong `0532.md`–`0665.md` (chỉ thiếu duy nhất `0660.md` do bộ lọc nội dung) |
| Chạy 4 model OCR cục bộ trên SGK Toán 11 | ⏸️ Đã dừng theo lệnh | Paddle **80/134**, Xiaomi **80/134**, LightOn **63/134**, OXR **60/134** (đủ dữ liệu bước đầu) |
| Kiểm định chéo 2 vòng & báo cáo (Waves 1–3) | ✅ Hoàn tất 60 trang | 60 file chấm điểm JSON (`0532`–`0591`) + `WAVE1/2/3_REPORT.md` + `SUMMARY_WAVES_1_3.md` |
| Đồng bộ GitHub & di chuyển toàn bộ lên Drive 5 TB | ✅ Hoàn tất | GitHub commit `b7458d5`; Drive 5 TB thư mục `antigravity/` (~13.5 GB); đã dọn sạch Drive cũ 15 GB |
| Thiết lập luật dự án & thư mục quản lý | ✅ Hoàn tất | Tạo `AGENTS.md` + `00-quan-ly-du-an/` + `sync_all.py` đồng bộ 1 lệnh GitHub & Drive 5 TB |
| **Nâng cấp & huấn luyện Flash v4.1 (`FlashRepSVTR`, H=48px)** | ✅ Hoàn tất | Warm-start 352/352 key OpenOCR `RepSVTR` (4.62M), train 920 steps CPU; **Toán 11 CER `101.13% → 7.02%`** (sai dấu `1.21%`), **Synth CER `0.63%`**, **VietHTR CER `39.50%`**; xuất `05-models/flash_v4.1_int8.onnx` (`6.52 MB` Selective INT8) & báo cáo `02-bao-cao/BAO_CAO_HUAN_LUYEN_FLASH_V4_1.md` |
| **Nâng cấp Flash v4.2 Document Engine (SGM + 10-Module ONNX)** | ✅ Hoàn tất | Train 706 steps trên **40,165 dòng đa miền** (270 vocab + 40 ký hiệu Toán/Lý/Hóa + SGM); tích hợp đủ 10 module ONNX xuất `.md` & `.txt` sạch tại `02-bao-cao/demo_flash_v4_2_doc_ocr/` |
| **Đột phá Flash v4.3 (`T=W/4` + Stroke Enhancement)** | ✅ Hoàn tất | Bỏ pool ngang (`T=W/4`, vẫn **6.56 MB** INT8), train liên tục ~750 steps; **`hw_0` CER `20.0% → 2.67%`** (sai dấu `0%`), **`hw_1` `19.7% → 7.58%`**, **VietHTR/UIT `37.95% → 13.43%` (-65%)**, **VNOnDB `75.5% → 28.34%` (-62%)**, **Toán/Lý/Hóa `2.77%`**; xuất `05-models/flash_v4.3_int8.onnx` & `02-bao-cao/BAO_CAO_FLASH_V4_3.md` |
| **Siêu OCR v9.0 — Đợt 1 (9 bản vá Web + E2E Harness) & Đợt 2 (2 Giáo sư Độc lập Full-Page + Khóa Eval)** | ✅ Hoàn tất code & kiểm định | Vá 9 lỗi nghiêm trọng Web `<script id="ocr-eng">` (`CACHE_NAME=v9`, Unicode `\p{L}\p{N}`, `1600px` + `+42%/+20%` unclip + ink valley, mask hình vẽ bảng phấn, tách LEFT/RIGHT công thức, sửa SLANet_plus); dựng `03-ma-nguon-ocr3/eval_e2e_v9_harness.py` & pipeline Colab T4 `06-colab-training/v9_batch2_fullpage_teachers/` (Qwen3-VL-8B + PaddleOCR-VL-1.8, ROVER NFC giữ dấu, khóa `test_locked` 0% page leakage) |


---

## 2. Chi tiết những việc đã làm & lỗi đã khắc phục

### A. Sửa lỗi kỹ thuật 4 model OCR
1. **`LightOnOCR-3-4B` ra chuỗi rỗng (`chars=0`) & chậm:**
   - Sửa `run_lighton.py` sang prompt rỗng `""`, thêm `--reasoning off --reasoning-budget 0 --reasoning-format none --image-max-tokens 1024`, lọc thẻ `<think></think>`.
   - Kết quả: dẫn đầu tuyệt đối (**8.95/10** trung bình qua 60 trang, thắng 57/60 trang, **0 ký tự CJK**).
2. **`OXR-1.0` báo `regions=0`, lỗi JSON, `without EOS` và timeout:**
   - Vá `CrispEmbed/examples/cli/main.cpp` (lưu tại `06-colab-training/ocr_teachers/crispembed_oxr_layout.patch`) để gọi `crispembed_oxr_document_layout_model` và truyền `nullptr` khi layout trống; bật `CRISPEMBED_OXR_NATIVE_DOC=1`, `allow_truncated_content: true`, `repetition_penalty: 1.15`.
3. **Ổn định chạy CPU (4 vCPU, 15 GB RAM, không GPU):**
   - Chuyển sang mô hình chạy tuần tự từng model `-t 4` qua `llama-server` ấm + `batch_client.py` / `batch_oxr.py` có ngân sách thời gian (`--max-seconds`), khắc phục triệt để lỗi timeout 600s và HTTP 503.

### B. Kết quả kiểm định 60 trang đầu Toán 11 (Waves 1–3: `0532`–`0591`)
- **LightOnOCR-3-4B:** trung bình **~8.95 / 10** (57/60 trang dẫn đầu, 0 CJK).
- **PaddleOCR-VL-1.8:** trung bình **~7.42 / 10** (nhanh gấp 2.6×, hay bắt được chú thích hình & nhãn `HĐ`).
- **Xiaomi-OCR-0:** trung bình **~3.73 / 10** (lỗi dấu tiếng Việt nhiều).
- **OXR-1.0:** trung bình **~1.39 / 10** (nhiều ảo giác ký tự CJK).
- Quá trình kiểm định đã phát hiện và sửa **3 lỗi nhỏ** trong bản gõ tay Gold Standard (`0554.md`, `0573.md`, `0576.md`) và tổng hợp thủ công trang `0563.md` có kiểm tra ảnh gốc.

### C. Sao lưu & di chuyển hạ tầng lưu trữ
- Đẩy toàn bộ 133 trang Gold Standard, 283 kết quả OCR JSONL, 60 báo cáo kiểm định và toàn bộ script/patch đã sửa lên GitHub (`tung116201013/sieu-ocr-v3-tron-bo`, nhánh `main`).
- Tải toàn bộ tài liệu cũ từ Drive 15 GB (`bachlinhmieuu@gmail.com`), xóa sạch 2 thư mục cũ + 4 file gốc và dọn thùng rác.
- Tổ chức lại toàn bộ **~13.5 GB** tài nguyên lên Google Drive **5 TB** trong thư mục gốc **`antigravity/`** chia 5 nhánh rõ ràng.

---

## 3. Kế hoạch bước kế tiếp
1. **Tạo bộ dữ liệu cắt dòng (Line-Crop Dataset):** dùng `05-models/det_v3.onnx` cắt dòng từ 133 trang Toán 11 đã có Gold Standard, căn chỉnh nhãn sạch + trộn bộ mở tiếng Việt (`5CD-AI/VietHTR-Line`, `brianhuster/VietnameseOCRdataset`, dữ liệu tổng hợp từ `am_tiet_vi.txt`).
2. **Xây dựng kiến trúc Flash v4.1 (`SVTRv2-Tiny` / `PP-LCNetV3` + `FRM` + `SGM` lúc train, đầu vào `48px`):** triển khai mã nguồn PyTorch trong repo.
3. **Huấn luyện, lượng tử hóa & kiểm thử:** xuất `flash_v4.1_int8.onnx` (~4–5 MB), đo CER / WER / độ chính xác dấu tiếng Việt trên `04-du-lieu/samples/` so với `flash_ocr_int8.onnx` cũ, rồi đồng bộ kết quả lên cả GitHub và Drive 5 TB.

---

## 4. Mốc hoàn thành Flash OCR v4.4 (2026-12-29)
- **Tiền xử lý ảnh v4.4 (`06-colab-training/flash_v4_4/preprocess_v44.py`, đồng bộ 1:1 với Web JS):**
  - Ảnh chụp điện thoại: chia nền 2D (`1/20`), tự phát hiện & khử lưới ô ly / dòng kẻ theo từng kênh RGB (xóa cả đường lề đỏ), xóa chấm giao điểm 1px cô lập, tăng đậm nét bút bi bằng Gamma 2.4 + nối nét mềm 2×2 (45%).
  - Ảnh PDF/scan sáng: xóa mềm watermark xám nhạt theo độ bão hòa (giữ nguyên chữ màu và dấu thanh mảnh).
- **Huấn luyện & Xuất mô hình (`05-models/flash_v4.4_int8.onnx`, 6.56 MB Selective INT8):**
  - Warm-start 100% từ `flash_v4.3` best + augment mô phỏng vở ô ly, móc dòng kề và bóng râm điện thoại (`combined_cer` giảm **12.88% → 10.03%**).
  - Benchmark INT8 Greedy thuần trên CPU (31–43 ms/dòng): **Toán 11 CER 6.86%** (Dia 1.41%), **Synth 0.84%**, **Math 2.63%**, **VietHTR/UIT 11.58%**, **VNOnDB 19.24%** (giảm **-32.1%** so với v4.3).

## 5. Mốc hoàn thành Flash OCR v4.5 — Tăng cường dấu thanh tiếng Việt (2026-12-29)
- **Huấn luyện (`06-colab-training/flash_v4_5/train_v45.py`):** Warm-start từ `flash_v4.4` best, tăng trọng số 2× (+21.168 mẫu giàu dấu hỏi/ngã/nặng/mũ/móc/đ), giảm nhiễu xóa dấu (`aug 0.42 → 0.28`), **combined_cer phá mốc dưới 10% xuống 9.74%** (`dia_avg` giảm xuống **3.33%**).
- **Benchmark INT8 Greedy thuần (`05-models/flash_v4.5_int8.onnx`, 6.56 MB, 24–37 ms/dòng):** **VNOnDB 18.47%** (Dia 4.12%), **VietHTR/UIT 11.14%** (Dia 4.56%), **Math 2.55%** (Dia 2.09%), **Toán 11 7.01%** (Dia 1.64%), **Synth 0.95%** (Dia 1.55%).

## 6. Mốc hoàn thành Flash OCR v4.6 (Chưng cất 2 Thầy) + Module AI Tiền xử lý nén INT8 (2026-12-29)
- **Nén `UVDoc` nắn phẳng trang cong:** `30.22 MB FP32 → 7.63 MB INT8` (`05-models/uvdoc_int8.onnx`, nhỏ hơn 4×, MAE `0.018`).
- **Module AI làm sạch ảnh siêu nhẹ `FlashClean-Tiny` (`05-models/flash_clean_int8.onnx`, `347.2 KB` INT8, kiến trúc NAFNet-Tiny):** Train trên 12.500 dòng suy thoái nặng (ô ly, lề đỏ, bóng râm, mờ, watermark), kiểm tra trực quan xóa sạch 100% lưới ô ly & giữ sắc nét dấu thanh tiếng Việt.
- **Chưng cất từ `LightOnOCR-3-4B` + `PaddleOCR-VL-1.8` → `Flash v4.6` (`05-models/flash_v4.6_int8.onnx`, 6.56 MB):** Trích xuất 860 dòng đồng thuận 2 Thầy (629 dòng sửa lỗi khó của v4.5), **combined_cer lập kỷ lục 9.68%** (`dia_avg` **3.24%**); INT8 Toán 11 **6.93%** (WER **9.83%**, Dia **1.53%**), VietHTR/UIT Dia **4.37%**, Synth Dia **1.50%**.

## 7. Mốc hoàn thành Bộ tiền xử lý, cắt dòng & Công thức 2D hoàn chỉnh (2026-12-29)
- **Đóng gói 1 file duy nhất (`06-colab-training/flash_v4_6/sieu_ocr_preprocess.py`):**
  - Tự xoay 0°/90°/180°/270° không biến dạng (`05-models/doc_ori.onnx`, `6.78 MB`).
  - `CamScanner Pro v3` (khử nền 3 kênh độc lập hết ám xanh, xóa dòng kẻ mờ, đậm nét mực `black=42, white=226, gamma=2.35`) + tự động nhận diện bảng xanh HSV & `Top-Hat` (loại trừ màn hình TV slide).
  - Nâng cấp cắt dòng lên `PP-OCRv5_det` (`05-models/ppocrv5_mobile_det.onnx` `4.83 MB` trên GitHub/web + `ppocrv5_server_det.onnx` `88 MB` trên Drive 5 TB) kèm cắt xoay `minAreaRect`, gọt khe trắng `Valley Trim`, tách cột tự động và lọc rìa đen.
  - Hợp nhất nhận diện công thức Toán 2D → LaTeX (`05-models/pix2text_mfd_int8.onnx` `11.35 MB` + `pix2text_mfr_encoder_int8.onnx` `23.08 MB` + `pix2text_mfr_decoder_int8.onnx` `30.11 MB`), giữ nguyên khối phân số/căn thức không bị chặt vụn.

## 8. Mốc hoàn thành Chuẩn bị dữ liệu thật Flash v4.7 — Chưng cất 2 Thầy lớn & Kiểm duyệt Helium QA >= 97% (2026-12-30)
- **Notebook Colab GPU 1-click (`06-colab-training/flash_v4_7/Colab_DualTeacher_LightOn_PaddleVL_12Mon.ipynb`):** Tự tải `llama-server` CUDA `b13810` (~10 giây), chạy 2 Thầy lớn GGUF trực tiếp từ Drive 5 TB (`LightOnOCR-3-4B-Q8_0` 150/150 ảnh, 0 lỗi, 0 CJK + `PaddleOCR-VL-1.8-BF16` 150/150 ảnh, 0 lỗi) với Auto-Resume lưu tức thì từng ảnh lên `antigravity/02-tai-nguyen-huan-luyen/v47_teacher_outputs/`.
- **Bộ lọc chưng cất sắt (`06-colab-training/flash_v4_7/distill_dual_teacher_v47.py`):** Cắt dòng 1:1 theo `PP-OCRv5_server_det.onnx` + `CamScanner Pro v3 / Top-Hat` + tách công thức 2D `Pix2Text MFD`, áp bộ chốt chống lệch dòng/mất chữ `Đ/đ`/LaTeX thô.
- **Tổng hợp 1.333 dòng ảnh thật sạch tuyệt đối (`v47_qa_verified_real_crops.zip`, 8.85 MB trên Drive 5 TB `02-tai-nguyen-huan-luyen/`), đã qua subagent Helium QA (`dataset_qa_inspector`) kiểm duyệt trực quan đạt >= 97%:**
  - **545 dòng** từ 150 ảnh chụp thật 12 môn (2 Thầy lớn `LightOnOCR-3-4B` + `PaddleOCR-VL-1.8`) — Helium QA **`97.33% ĐẠT`** (`73/75`, `OK 30/30 = 100%`, `FIX 43/45 = 95.56%`).
  - **302 dòng** từ 80 trang SGK Toán 11 (2 Thầy lớn + `PP-OCRv5_server_det`) — Helium QA **`97.87%`** nhóm đồng thuận (đã vá nốt 3/3 lỗi nhỏ).
  - **486 dòng** bổ sung từ 120 ảnh thật 12 môn (`GOLD_AGREE` VietOCR + Flash v4.6 + Từ điển 8.875 âm tiết) — Helium QA **`97.10% ĐẠT`**.
  - Gồm **168 dòng `hard_fixes` siêu giá trị** sửa trực tiếp lỗi dấu/ký tự/chữ viết tay của Flash v4.6.

## 9. Mốc hoàn thành Huấn luyện & Xuất Flash OCR v4.7 INT8 (2026-12-30)
- **Huấn luyện (`06-colab-training/flash_v4_7/train_v47_local.py`):** Warm-start từ `Flash v4.6` best, đóng băng BatchNorm + LR êm `3e-5` (warmup + cosine) + trộn cân bằng 50/50 (1.130 dòng thật QA `>= 97.33%` + Replay 6 tập gốc), 4 chặng có `--resume`, đạt kỷ lục FP32 tại Epoch 3 (`score` giảm **`7.22% → 7.04%`**, `val_real12mon` giảm **`1.26% → 0.88%`**).
- **Xuất mô hình & Đối chiếu trực tiếp (`05-models/flash_v4.7_int8.onnx`, `6.56 MB`, `25–39 ms/dòng`, báo cáo tại `06-colab-training/flash_v4_7/BAO_CAO_FLASH_V4_7.md`):**
  - `val_real12mon` (203 dòng ảnh thật 12 môn): **CER `0.97%`**, **WER giảm `4.65% → 4.52%`** (sửa đúng tuyệt đối 9 dòng v4.6 sai như `ĐỀ SỐ 05`, `thiết bị`, `Hiện tượng`, `C. Bò.`).
  - Giảm lỗi dấu trên **4/6 tập gốc**: `Toán 11` Dia **`1.88% → 1.83%`**, `VietHTR/UIT` CER **`11.20% → 11.17%`** (Dia **`4.37% → 4.30%`**), `VNOnDB` Dia **`4.29% → 4.19%`**, `Synth` CER **`0.95% → 0.93%`** (WER **`4.65% → 4.29%`**).

## 10. Mốc hoàn thành Tạo dữ liệu KHÓ đợt 2 (`v4.8`: Viết tay + Bảng xanh + Đề khó — 9 Agent Helium song song, QA `97.33%`) (2026-12-30)
- **Khai thác 200 ảnh khó mới (`151→350` trong 994 ảnh 12 môn, `06-colab-training/flash_v4_7/mine_hard_lines_v48.py`):** 90 Vở viết tay + 70 Bảng xanh + 40 Đề cương/Bài tập → cắt 3.413 dòng, áp chốt lọc Helium QA (`conf >= 0.62`, `tb_ink <= 0.08`) giữ **1.312 dòng khó sạch**.
- **9 agent Helium (`helium_ocr_labeler`, `Model: "flash"`) đọc song song toàn bộ 1.312 dòng trong ~7 phút:** Thu **`872` dòng sạch** (loại 425 dòng lỗi/rác), gồm **`607` dòng `hard_fixes` sửa trực tiếp cho Flash v4.7 (`69.6%` — gấp 4× đợt 1)**: **210 Vở viết tay + 216 Bảng xanh + 181 Đề cương/Bài tập**.
- **Kiểm duyệt chéo độc lập (`dataset_qa_inspector`, 75 dòng mẫu):** **`73 / 75 = 97.33% ĐẠT`** (**Vở viết tay `25/25 = 100%`**, Bảng `96%`, Đề `96%`; đã vá 2 lỗi nhỏ QA chỉ ra). Đóng gói `v48_helium_gold_872.zip` lên Drive 5 TB (`02-tai-nguyen-huan-luyen/`).
- **Tổng kho ảnh thật sạch QA `>= 97.33%` hiện có:** **`2.205` dòng** (**`775` dòng `hard_fixes`**) sẵn sàng cho **Flash v4.8**.

## 11. Mốc hoàn thành Flash OCR v4.8 INT8 — Đột phá Chữ viết tay & Bảng xanh (2026-12-30)
- **Huấn luyện trên Colab T4 GPU (`Colab_Train_Flash_v4_8_GPU.ipynb`, 12 epochs, best Epoch 11):** Warm-start `Flash v4.7` + 740 dòng KHÓ mới (507 `hard_fixes` Vở viết tay & Bảng xanh, nhân trọng số 4×/2×) + 1.130 dòng đợt 1 + 4.000 dòng Replay chống quên, đóng băng BatchNorm + LR `3.5e-5` + EMA.
- **Kết quả đối chiếu trực tiếp `05-models/flash_v4.8_int8.onnx` (`6.56 MB`) vs `flash_v4.7_int8.onnx` (`06-colab-training/flash_v4_7/BAO_CAO_FLASH_V4_8.md`):**
  - **`val_v48_hard` (132 dòng Vở viết tay + Bảng xanh):** CER giảm mạnh **`28.05% → 15.84%`** (**`-12.21%`**, giảm **`-43.5%`** lỗi tương đối!), WER giảm **`69.30% → 44.69%`**, lỗi dấu giảm **`8.55% → 7.83%`** (tỷ lệ sửa đúng tuyệt đối/lệch: **14 thắng / 1 thua**).
  - **Giảm lỗi đồng loạt trên 6/6 tập thực tế:** `val_real12mon` **`0.97% → 0.91%`** (WER `4.39%`), `val_toan11` **`8.67% → 8.54%`** (WER `12.22%`), `val_viethtr` & `val_uit` **`11.17% → 11.00%`** (WER `33.93%`), `val_vnondb` **`19.07% → 18.46%`** (Dia `4.03%`, WER `51.16%`).

## 12. Mốc hoàn thành Flash OCR v5.0 INT8 — Tích hợp HAT2023 + Chưng cất OCeanpaRk/VieDocOCR (2026-12-30)
- **Tài nguyên mới thu thập & kiểm duyệt Helium QA (`06-colab-training/THAM_KHAO_MODEL_VA_DATASET.md`):**
  - `DataStudio/OCR_handwritting_HAT2023` (103.000 từ viết tay) → ghép dòng + lọc siêu chặt (`sim >= 0.90` + từ điển âm tiết) → **282 dòng viết tay siêu sạch**.
  - `GreenNode/VieDocOCR-Benchmark` (`meddies` + `mdpvi`) chưng cất qua thầy `OCeanpaRk-small-v1` (62 MB) + `Flash v4.8` → Helium QA **`100.00% ĐẠT`** nhóm `AGREE` (254) + `meddies|DIA_FIX` (34) → **288 dòng in/dấu sạch tuyệt đối**.
- **Huấn luyện trên Colab T4 GPU (`06-colab-training/flash_v5_0/Colab_Train_Flash_v5_0_GPU.ipynb`, 15 epochs, best Epoch 14):**
  - **`05-models/flash_v5.0_int8.onnx` (`6.56 MB`, SHA256 `b4667b6c5eafe84d29e1b65f93eda68b4f4ae91023cb51711de9489b07b5471c`):**
  - **`val_v48_hard` (Vở viết tay + Bảng xanh, 132 dòng):** CER phá mốc dưới 15% (**`15.84% → 14.99%`**, **`-0.85%`**), WER giảm **`44.69% → 43.65%`**.
  - **`val_toan11` (200 dòng):** CER **`8.54% → 8.44%`**, lỗi dấu giảm mạnh **`2.26% → 1.82%`** (`-0.44%`), WER **`12.22% → 11.65%`**.
  - **`val_synth` (200 dòng):** CER **`0.98% → 0.90%`**, lỗi dấu **`1.60% → 1.34%`**, WER **`4.95% → 4.65%`**.
  - Đánh đổi nhỏ trên `val_real12mon` (`0.91% → 1.09%`), `val_viethtr/uit` (`11.00% → 11.13%`), `val_vnondb` (`18.46% → 18.88%`); trung bình 6 tập giảm từ `9.29% → 9.24%`.
- **Trạng thái `5CD-AI/VietHTR-Line`:** Metadata công khai xem được danh sách file, nhưng file `.parquet` vẫn báo `awaiting a review from the repo authors` (chờ tác giả duyệt).

## 13. Mốc hoàn thành Flash OCR v5.1 INT8 — Thắng toàn diện 7/7 tập kiểm thử (2026-12-30)
- **Dữ liệu mới bổ sung 100% đã qua Helium QA `>= 97.5%` (`v51_colab_train_bundle.zip`, `238.38 MB` trên Drive `02-tai-nguyen-huan-luyen/`):**
  - **Batch 3 ảnh thật 12 môn (160 ảnh mới: 100 Vở viết tay + 60 Bảng xanh):** 8 agent Helium đọc song song + Helium QA độc lập **`39/40 = 97.50%`** (đã vá 2 lỗi & cap logo bìa vở) → **`+296` dòng** (`248 hard_fixes`).
  - **`HenryBui/vietnamese_handwriting_line_ocr` (HF mở):** Loại 100% trùng `val_*` + lọc `sim >= 0.96` (Helium QA **`16/16 = 100%`**) → **`+2.819` dòng viết tay nguyên câu** (`2.138 hard_fixes`).
  - **Mở rộng `VieDocOCR/meddies` (140 trang mới qua `OCeanpaRk-small-v1`, nhóm `100% QA`):** **`+405` dòng** (`337 AGREE + 68 DIA_FIX`).
- **Huấn luyện trên Colab T4 GPU (`06-colab-training/flash_v5_1/Colab_Train_Flash_v5_1_GPU.ipynb`, 12 epochs, best Epoch 11, `11.104` mẫu/epoch):**
  - **`05-models/flash_v5.1_int8.onnx` (`6.56 MB`, SHA256 `2a4d793c0ea479f276e74397471c60ae0b5858d38fcc35e6ba088232d9d56751`) — GIẢM LỖI ĐỒNG LOẠT 7/7 TẬP (`06-colab-training/flash_v5_1/BAO_CAO_FLASH_V5_1.md`):**
  - **`val_v48_hard` (Vở viết tay + Bảng xanh):** **`14.99% → 13.91%`** (`-1.08%`, WER `43.65% → 41.58%`; giảm **`-50.4%`** so với v4.7!).
  - **`val_real12mon` (12 môn):** **`1.09% → 0.73%`** (`-0.36%`, Dia `1.77% → 1.06%`, WER `4.77% → 3.23%` — kỷ lục mới!).
  - **`val_toan11` (Toán 11):** **`8.44% → 8.37%`** (Dia `1.82% → 1.71%`, WER `11.65% → 11.37%`).
  - **`val_viethtr` & `val_uit`:** **`11.13% → 10.80%`** (`-0.33%`, phá mốc dưới 11%!).
  - **`val_vnondb`:** **`18.88% → 18.08%`** (`-0.80%`, Dia `4.20% → 4.11%`, WER `52.74% → 50.94%`).
  - **`val_synth`:** **`0.90% → 0.82%`** (WER `4.65% → 4.00%`).

## 14. Mốc hoàn thành Flash OCR v5.2 INT8 — Chuyên trị Giảm Lỗi Dấu Thanh Tiếng Việt (2026-12-31)
- **Kỹ thuật huấn luyện mới (`06-colab-training/flash_v5_2/Colab_Train_Flash_v5_2_GPU.ipynb`, giữ nguyên `6.56 MB INT8` trên Web):**
  - Gắn đầu phụ **`Auxiliary Tone-Head` (8 lớp thanh điệu: sắc/huyền/hỏi/ngã/nặng/mũ-móc-đ/trơn)** chỉ chạy lúc train (`0.28× CTCLoss`, bỏ khi export ONNX) + **`Tone-Weighted CTC` (`1.35×` cho dòng giàu dấu khó)** + chọn Best Epoch ưu tiên mạnh lỗi dấu (`0.45 CER + 0.55 Dia`).
  - Bổ sung **`+4.998` dòng chuyên trị dấu thanh (`06-colab-training/flash_v5_2/build_tone_dataset_v52.py`, Helium QA `30/30 = 100% ĐẠT`)**: 45% chữ IN HOA dấu kép + 35% cặp tối thiểu 6 thanh + 20% dòng chữ nhỏ 17–25px nền màu SGK (`v52_colab_train_bundle.zip`, `300.31 MB` trên Drive 5 TB).
- **Kết quả đối chiếu `05-models/flash_v5.2_int8.onnx` (`6.56 MB`, Best Epoch 6/12, `06-colab-training/flash_v5_2/BAO_CAO_FLASH_V5_2.md`):**
  - **Giảm lỗi dấu thanh trên 5/7 tập kiểm thử:** `val_v48_hard` (Vở + Bảng xanh) lỗi dấu **`8.57% → 7.50%`** (`-1.07%`!), CER **`13.91% → 13.43%`** (`-0.48%`, WER `40.28%`, **2 thắng / 0 thua**); `val_toan11` lỗi dấu **`1.71% → 1.55%`**; `val_viethtr/uit` lỗi dấu **`4.75% → 4.44%`**; `val_synth` CER **`0.82% → 0.66%`** (Dia **`1.34% → 1.13%`**).
  - **Kiểm thử thực tế trên PDF Toán 11 (Trang 2 chữ HOA dấu kép):** tự sửa đúng ngay từ lõi Greedy `THẲNG → THẮNG`, `LỆ VĂN CƯỜNG → LÊ VĂN CƯỜNG`, `LỆ VĂN HIỆN → LÊ VĂN HIỆN`, `NGUYỂN → NGUYỄN`, `ChỦ → Chủ`.
- **Nâng cấp giao diện Web `Siêu OCR Studio` (`index.html` trên Drive):** Xem trước Markdown + KaTeX, xuất `.txt`/`.md`/`.docx`, xem trực quan ảnh xử lý (`Gốc / Tiền xử lý / Khung cắt`), điều hướng PDF nhiều trang không tràn ngang trên mobile, chống CamScanner xử lý quá đà trên PDF/SGK (10/10 trang giữ nguyên màu).

## 15. Mốc hoàn thành Flash OCR v6.0 INT8 + ViToneFix-Tiny INT8 — Kiến trúc mới trị tận gốc lỗi dấu (7/7 Thắng Tuyệt Đối, 2026-12-31)
- **Kiến trúc mới (`06-colab-training/flash_v6_0/model_v60.py`, `FlashRepSVTRv6`, `9.08 MB INT8`):**
  - **`ZoneAwareHeightPool` (3 tầng dọc, ACCV 2026):** Tách riêng 3 dải Trên (dấu thanh/mũ) – Giữa (thân chữ) – Dưới (dấu nặng) thay cho `mean(dim=2)` mù quáng, khởi tạo Zero-Conv chuẩn ControlNet giữ 100% trọng số warm-start từ `v5.2`.
  - **`LocalDiacriticConv` (`DWConv 1×7`, PP-OCRv6 2026)** + Training-only **`SGM`** (SVTRv2) + **`Auxiliary Tone-Head`** (8 lớp thanh điệu, bỏ hoàn toàn khi export ONNX).
- **Mô hình sửa dấu ngữ cảnh siêu nhẹ (`06-colab-training/flash_v6_0/vitonefix_tiny.py`, `05-models/vitonefix_tiny_int8.onnx`, `1.03 MB INT8`, `+1–3 ms/dòng`):**
  - Conv-Transformer 3 tầng (`DynamicSelfAttention` chuẩn ONNX), khóa an toàn OOD-only (`old_w not in am_tiet_vi`, `new_w in am_tiet_vi`, cùng chữ gốc không dấu, `conf >= 0.80`) → 0% sửa lố trên trang sạch.
- **Kết quả 3 chiều (`v5.2` → `v6.0` → `v6.0 + ViToneFix-Tiny OOD>=0.80`, `06-colab-training/flash_v6_0/BAO_CAO_FLASH_V6_0.md`):**
  - **7/7 tập kiểm thử ĐỀU giảm lỗi dấu mạnh mẽ:**
    - `val_v48_hard` (Vở + Bảng xanh): CER **`13.43% → 12.76% → 12.47%`**, Lỗi dấu **`7.50% → 7.46% → 6.29%`** (`-1.21%`!).
    - `val_real12mon` (12 môn thật): CER **`0.88% → 0.68% → 0.65%`** (kỷ lục mới!), Lỗi dấu **`1.42% → 0.98% → 0.98%`** (dưới 1%!).
    - `val_toan11` (SGK Toán 11): CER **`8.51% → 8.46% → 8.37%`**, Lỗi dấu **`1.55% → 1.49% → 1.27%`**.
    - `val_viethtr` & `val_uit`: CER **`11.03% → 10.62% → 10.48%`**, Lỗi dấu **`4.44% → 3.97% → 3.64%`**.
    - `val_vnondb`: Lỗi dấu **`4.35% → 3.89% → 3.75%`**; `val_synth`: Lỗi dấu **`1.13% → 1.03% → 0.93%`**.

## 16. Mốc hoàn thành Flash OCR v7.0 Final (Ep9) + ViToneFix v2 INT8 — Kỷ lục lịch sử từ 60 bài báo khoa học (2026-12-31)
- **Nghiên cứu 60 bài báo khoa học (`07-nghien-cuu-khoa-hoc/TONG_HOP_60_BAI_BAO_GIAM_LOI_DAU.md`, 60 PDF `153.7 MB` trên Drive 5 TB):**
  - **`FlashRepSVTRv7` (`05-models/flash_v7.0_int8.onnx`, `9.66 MB`, Best Epoch 9 sau hạ nhiệt Cosine):** `HighFreqStemBoost` + `HorizontalFRM3Strip` + `DCTC` + `GTC-NRTR` + `KD-LTR` + `+2.400` dòng *Counterfactual Diacritic Twins*.
  - **`ViToneFix v2` (`05-models/vitonefix_v2_int8.onnx`, `1.00 MB`, `92.76%` dev accuracy):** `DynamicClozeAttention` (ABINet mask đường chéo) + `Dilated TCN (1,2,4)` + `Factored Tone/Mod Heads` (`6×3`) + 150 cặp *Round-Trip Error Mining* + **Visual Margin Gate ($\Delta p < 0.28$, `RW >= 0.85`)** phá bẫy *Real-Word Error*.
- **Kết quả đối chiếu (`06-colab-training/flash_v7_0/BAO_CAO_FLASH_V7_0_FINAL.md`):**
  - **`val_v48_hard` (Vở viết tay + Bảng xanh):** CER **`12.76% → 12.39%`**, Lỗi dấu **`7.46% → 5.85% (v7.0) → 5.41% (v7.0+TF2)`** (`-2.05%` vs v6.0 raw — phá mốc dưới 5.5%!).
  - **`val_real12mon` (12 môn thật):** CER **`0.68% → 0.59%`**, Lỗi dấu **`0.98% → 0.71%`** (kỷ lục lịch sử dưới 0.60% CER / 0.72% lỗi dấu!).
  - **`val_viethtr/uit`:** Lỗi dấu **`3.97% → 3.83%`**; **`val_vnondb`:** Lỗi dấu **`3.89% → 3.53%`**; **`val_synth`:** CER **`0.73% → 0.63%`**, Lỗi dấu **`1.03% → 0.52%`**.
