# Kế Hoạch Khắc Phục & Nâng Cấp Tổng Thể Siêu OCR (Tổng Hợp Từ 2 Báo Cáo Claude Opus 5.5)

> **Ngày lập:** 01/01/2027  
> **Nguồn căn cứ:**
> 1. Báo cáo kiểm định độc lập #1 (`opus_auditor` — chẩn đoán lỗi gốc rễ trên ảnh test thật & phản biện chiến lược v8/v9).
> 2. Báo cáo kiểm định toàn dự án #2 ([KIEM_DINH_TOAN_DU_AN_OPUS55.md](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/07-nghien-cuu-khoa-hoc/KIEM_DINH_TOAN_DU_AN_OPUS55.md) — rà soát code `index_v80_complete.html`, `model_v70.py`, pipeline train & repo).
>
> **Nguyên tắc xuyên suốt:** *Sửa lỗi miễn phí trên Web trước → Dựng thước đo định lượng trên trang thật → Làm sạch dữ liệu & nhãn ở cấp TRANG → Sửa bug hàm loss rồi mới train lại → Chỉ giữ model nào thắng rõ ràng trên tập dev tách biệt.*

---

## Tóm Tắt Những Việc CẦN DỪNG NGAY (Tránh Lãng Phí GPU & Hạn Mức)
- **Dừng** chạy `run_3teachers_consensus.py` bản cũ (vì đang gán nhãn lại **crop cũ đã mất dấu**, lại dùng 2 thầy cùng họ Paddle `SenOCR-Vi` + `PaddleOCR-VL-1.8` và so khớp `SequenceMatcher` bỏ qua chữ hoa/dấu).
- **Dừng** huấn luyện/gắn `StyleRouter v2` và `v8 specialists` bản cũ (vì học đường tắt theo nguồn dữ liệu: bảng xanh nhuộm màu từ HAT2023, công thức vẽ font Hershey, nhãn miền bị trộn `henrybui_v51`/`real_v47`).
- **Dừng** train `ViDet-v9` từ đầu (yếu hơn `PP-OCRv5_mobile_det` `4.7 MB` và lãng phí GPU).
- **Tạm tắt** `ViCorrect-Nano` trên Web cho đến khi sửa regex Unicode và huấn luyện lại trên lỗi thật + margin CTC thật.

---

## Giai Đoạn 1: Sửa Toàn Bộ Bug Thực Tế Trên Web & Dựng Thước Đo Định Lượng (0 Giờ GPU — Ưu Tiên Cao Nhất)

> **Quy tắc an toàn song song (`AGENTS.md` Luật 4):** Tải bản mới nhất `index.html` từ Google Drive (`1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y`), **chỉ sửa `<script id="ocr-eng">`**, chạy `node --check`, test harness trước khi cập nhật lại Drive.

### 1.1. Vá 9 bug cụ thể trong `<script id="ocr-eng">`
| # | Hạng mục sửa | Vị trí & cách sửa cụ thể | Tác động thực tế |
|---|---|---|---|
| **1** | **Tạm tắt / sửa `ViCorrect-Nano`** | Sửa regex tách từ ASCII `\w` thành Unicode **`/([^\p{L}\p{N}]+|[^\s\p{L}\p{N}])/gu`** (không xé `"Việt"` thành `["Vi","ệ","t"]`). Tạm đặt cờ `ENABLE_VICORRECT = false` cho đến khi train lại trên lỗi thật + truyền `vis_feats` (margin CTC thật). | Hết nguy cơ sửa nhầm từ đúng (`"Vi" → "Vì"`), giảm 7 MB tải mặc định. |
| **2** | **Gắn cờ loại trang vào canvas** | Trong `prepareCleanCanvasForFlash`, gán trực tiếp `workCv._flashIsPhoto = !!fpre.isPhoto; workCv._flashIsBlackboard = !!fpre.isBlackboard;`. Bỏ định tuyến theo từng dòng bằng `StyleRouter` cũ; dùng **heuristic cấp trang** (nền tối/bảng xanh → **đảo màu + CLAHE cấp trang** trước khi dò dòng). | Hết hẳn lỗi bảng xanh bị đọc như chữ in; chỉ bật `FlashClean v2` khi A/B đo thắng CER. |
| **3** | **Sửa `runDocLayout`** | Đổi điều kiện lọc sớm `if (sc < 0.35) continue` thành **`if (sc < 0.28) continue`** để ngưỡng `inline/display formula = 0.30` hoạt động thật. | Bắt được thêm các phân số nhỏ `A. 1/2`, `B. -√3/2`. |
| **4** | **Sửa cắt box chữ chạm công thức** | Khi cắt cạnh khung chữ chạm khung công thức: (a) cập nhật cả `ang = 0, rcx, rrw` (tránh box xoay vẫn đọc vùng cũ gây lặp chữ); (b) **tách làm 2 box trái/phải** nếu công thức inline nằm giữa dòng (tránh mất chữ bên phải); (c) đổi `isDisplayFormula` sang ngưỡng **tương đối** (`h >= medLineH * 1.45` thay vì `h >= 34px` cứng). | Hết lặp chữ, hết mất nửa sau câu có công thức, hết ngắt dòng `$$` sai trên ảnh nét. |
| **5** | **Sửa `extractDbBoxes` & `prepareDetInput`** | (a) Tăng cạnh dài đầu vào detector lên **`1280–1600px`** (tránh mờ chữ nhỏ trên bảng xanh); (b) nâng `unclip_ratio` (`2.0–2.3`), giữ đệm bất đối xứng (**trên `+40%`, dưới `+15%`**); (c) bỏ giới hạn queue `262144` (dùng mảng động hoặc tăng theo ảnh); (d) khi 2 dòng chồng dọc, cắt tại **"thung lũng mực"** (hàng ngang ít mực nhất) thay vì `midY`; (e) siết `mergeDiacriticBoxes` để không gộp nhầm số ngắn (`"5"`, `"ở"`) của dòng kề. | Giải quyết trực tiếp gốc rễ **cắt mất đỉnh dấu (`ĐƯỜNG → SIƠ ĐIỒNG`)** và dính chồng dòng. |
| **6** | **Loại bỏ rác nhãn hình vẽ** | Dùng vùng `image` / `figure` / `chart` từ `PP-DocLayout-S` để lọc bỏ các ký tự đơn lẻ trong sơ đồ hình học (`A, B, D, Q, K, E, P`). | Hết hàng chục dòng rác trên ảnh hình học không gian / bảng xanh. |
| **7** | **Sửa `recognizeTableMarkdown` (`SLANet_plus`)** | Chuẩn hóa tọa độ theo đúng tỷ lệ `W`/`H` gốc (không nhân chung `488/sc` cho cả 2 trục) và pad `0` sau normalize đúng chuẩn Paddle. | Bảng không vuông hết bị lệch hàng/cột. |
| **8** | **Tắt `docOri` trên trang PDF sạch** | Chỉ chạy `docOri` khi `isPhoto === true` (không ép vuông 224 làm xoay nhầm trang PDF). | Tránh lỗi xoay ngang trang PDF chuẩn. |
| **9** | **Version hóa Cache + Chuẩn bị WebGPU** | Đổi `CACHE_NAME` gắn version (`sieu-ocr-v9`), dùng URL commit/version thay `@main`, bổ sung SHA-256 cho `pp_doclayout_s.onnx`, `slanet_plus.onnx`, `flash_v7.0_int8.onnx`, và thêm fallback `executionProviders: ['webgpu', 'wasm']` + gộp batch dòng. | Hết kẹt cache cũ, tăng tốc suy luận trên máy có WebGPU. |

### 1.2. Dựng bộ Benchmark Định Lượng Trang Thật (`End-to-End Harness`)
- Viết script **Node.js + `onnxruntime-node`** chạy **đúng mã JS Web** trên **60–100 trang thật** tách thành 4 miền rõ ràng:
  1. SGK / PDF in sạch (Toán 11 Gold + các môn)
  2. Đề thi 2 cột
  3. Vở viết tay (Toán/Văn/Hóa)
  4. Bảng xanh phấn trắng
- **Chỉ số cổng bắt buộc (Gate Metrics):** `Page CER`, `Diacritic Error Rate (DER)`, `Reading Order Edit Distance`, `Formula Exact/CDM` và `Bootstrap 95% CI` theo từng miền.

> **Cổng qua Giai đoạn 1:** Mọi bản sửa JS phải được đo trước/sau trên bộ 60–100 trang này — **chỉ chốt lên Drive những thay đổi giảm CER/DER thực sự.**

---

## Giai Đoạn 2: Làm Sạch Tập Dữ Liệu & Tạo Nhãn Vàng Cấp TRANG Bằng 2 Thầy Độc Lập (Colab T4)

1. **Khóa chặt tập dữ liệu chia theo TRANG/ẢNH (chống rò rỉ):**
   - Xóa `val_uit` trùng với `val_viethtr` (thực tế chỉ còn 6 tập riêng biệt).
   - Tách rõ **`dev`** (dùng chọn best epoch/threshold) và **`test_locked`** (chỉ chạy 1 lần báo cáo cuối).
   - Kiểm tra lại `train/val_v48_hard` và `real_v47` đảm bảo không có dòng cùng 1 trang ảnh nằm ở cả train và val.
2. **Thay pipeline 3 thầy cũ bằng 2 THẦY ĐỘC LẬP Ở CẤP TRANG (không dùng lại crop cũ):**
   - **Thầy A:** **`Qwen/Qwen3-VL-8B-Instruct`** (bản 4-bit trên T4 — xuất tọa độ `<box>` + text, cực mạnh chữ viết tay & bảng xanh).
   - **Thầy B:** **`PaddlePaddle/PaddleOCR-VL-1.8`** (0.9B FP16 — họ hoàn toàn độc lập, SOTA tài liệu & công thức LaTeX).
   - **Quy trình chuẩn:**
     1. Chạy 2 thầy trên **vài nghìn ẢNH NGUYÊN TRANG THẬT** (SGK, đề 2 cột, vở viết tay, bảng xanh).
     2. Cắt lại dòng bằng **chính detector đã sửa ở Giai đoạn 1** → nhãn khớp 100% với phân phối crop thực tế trên Web!
     3. Khớp text thầy với crop theo `IoU`.
     4. Bỏ phiếu đồng thuận **phân biệt dấu + hoa/thường trên chuẩn Unicode NFC** (bằng **ROVER / character-level voting**); lưu **từng lô (chunk)** ra Google Drive để mất mạng không mất dữ liệu. Chỉ đưa mẫu 2 thầy bất đồng cho người/Helium QA duyệt.
     5. Dùng luôn các box chuẩn đó để sinh nhãn **polygon bao trọn dấu tiếng Việt** cho bước fine-tune `ppocrv5_mobile_det`.

---

## Giai Đoạn 3: Sửa Lỗi Huấn Luyện & Nâng Cấp Mô Hình Cốt Lõi (Colab T4 — Tận Dụng 85% VRAM An Toàn)

1. **Sửa lỗi nghiêm trọng hàm `DCTC` trong [`model_v70.py`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v7_0/model_v70.py) (L236–238):**
   - Đổi `argmin(grad / p)` sang đúng công thức toán **`argmax(gamma)` với `gamma = p - grad`** (tránh gán nhầm frame blank thành ký tự).
   - Fine-tune **`Flash v7.1`** (warm-start từ `v7.0 best`, LR nhỏ chuẩn như v7, giữ RepSVTR + Selective INT8 sau khi reparameterize).
2. **Thống nhất Recognizer — bỏ Router đa model giòn gãy:**
   - Giữ **1 recognizer thống nhất** học trên toàn bộ miền dữ liệu sạch ở Giai đoạn 2 (đặc biệt thêm bảng xanh đã đảo màu + CLAHE cấp trang).
   - Về mặt kiến trúc dài hạn: thử nghiệm **1 nhánh giải mã Attention/AR nhẹ (`PARSeq-Tiny` / `SVTRv2-Attention`, `~10–18 MB` INT8)** song song với `Flash v7.1` (CTC). **Chỉ nâng cấp lên Attention/AR nếu thắng `Flash v7.1` >= 0.5 pt CER trên `test_locked`.**
3. **Fine-tune thẳng `PP-OCRv5_mobile_det` (`4.7 MB`) thay vì train `ViDet` từ đầu:**
   - Dùng nhãn polygon bao trọn dấu từ Giai đoạn 2 → dứt điểm lỗi cắt mất dấu ngay từ tầng xác suất của detector.
4. **Gộp `ViToneFix v2` + `ViCorrect-Nano` thành 1 Corrector duy nhất có ràng buộc:**
   - Chạy `Flash v7.1` qua tập train thật → thu **lỗi OCR thật + margin CTC thật (`p1 - p2`, `alt2`)** → train 1 model sửa lỗi duy nhất (`~2–4 MB` INT8).
   - **Khóa chống ảo giác:** Chỉ sửa ký tự có độ tin cậy thấp, trong danh sách top-k của decoder, kèm từ điển tiếng Việt + bảo vệ ký hiệu Toán/LaTeX.

---

## Giai Đoạn 4: Nâng Cấp Công Thức Inline, Chế Độ WebGPU Chất Lượng Cao & Dọn Repo

1. **Nâng cấp Layout + Công thức Inline 2D:**
   - Tích hợp model layout có lớp `inline_formula` (chưng cất/nén từ `PP-DocLayoutV3/V4` hoặc dùng bản nén chạy tải lười trên WebGPU).
   - Đưa thẳng vùng layout vào **`XY-Cut++`** để thứ tự đọc tài liệu 2 cột đạt chuẩn gần tuyệt đối.
   - Đánh giá model công thức nhẹ thay thế `Pix2Text MFR` (`52 MB`): **`PP-FormulaNet-S` (Apache-2.0)** / **`UniMERNet-tiny`**.
2. **Tùy chọn chế độ "Chất lượng cao (WebGPU)"** cho điện thoại/laptop mạnh: chạy trực tiếp `PaddleOCR-VL Q4` trên WebGPU cho các trang cực khó (tùy chọn tải lười, không ảnh hưởng người dùng máy yếu).
3. **Dọn dẹp repo & đồng bộ tài liệu:**
   - Chuyển 16 bản Flash cũ (`v4.1 → v6.0`, ~100 MB) và `vudang_encoder_fp16.onnx` (`55 MB`, vượt luật `> 50 MB` Git) sang Google Drive 5 TB (`MUC_LUC_BO_CUC_FILE.md`).
   - Cập nhật lại `TIEN_DO_VA_DA_LAM.md` và `MO_TA_DU_AN.md` cho khớp 100% thực tế.

---

## Thứ Tự Bắt Đầu Ngay (Đề Xuất Thực Chiến)
| Đợt | Công việc | Thời gian / Tài nguyên | Kết quả kiểm chứng được |
|---|---|---|---|
| **Đợt 1 (Ngay lập tức)** | Giai đoạn 1.1 (vá 9 bug JS trên Web) + Giai đoạn 1.2 (Harness Node+ORT) | 1 buổi, **0 giờ GPU** | Bảng CER/DER trước–sau trên 4 miền; hết cắt mất dấu & rác hình vẽ |
| **Đợt 2** | Giai đoạn 2 (2 thầy độc lập `Qwen3-VL-8B` + `PaddleOCR-VL-1.8` cấp trang + khóa eval) | 1 phiên Colab T4 (Auto-OOM + RAM Guard 85%) | Vài nghìn dòng nhãn vàng sạch >99% + polygon bảo toàn dấu |
| **Đợt 3** | Giai đoạn 3 (Sửa bug `DCTC` → `Flash v7.1`, fine-tune `mobile_det`, gộp 1 corrector lỗi thật) | 1–2 phiên Colab T4 | Giảm sâu CER/DER trên mọi miền, đặc biệt bảng xanh & viết tay |
| **Đợt 4** | Giai đoạn 4 (Layout `inline_formula`, tùy chọn WebGPU Q4, dọn repo `05-models/`) | 1 buổi + 1 phiên Colab | Web gọn, nhanh, chuẩn bố cục Toán/Bảng/2 cột |
