# Kiểm Định Toàn Bộ Dự Án Siêu OCR (Claude Opus 5.5 — Độc Lập, Có Xác Minh Node/PyTorch)

> **Ngày kiểm định:** 01/01/2027 | **Chế độ:** Chỉ đọc, kiểm chứng trực tiếp bằng `node` & `torch`.

## 1. Sức Khỏe Kiến Trúc
- **Nên GIỮ:** Lõi `Flash v7.0` (RepSVTR + ZoneAware + Zero-Conv warm-start), `ViToneFix v2` (khóa an toàn từ điển + margin + Top-2), bộ Gold Toán 11 (133 trang), quy trình Helium QA, unclip bất đối xứng, ghim SHA-256, tải lười Formula/Table.
- **Nợ kỹ thuật:**
  - Có **3 module đã lên web nhưng KHÔNG BAO GIỜ chạy** (xem mục 2.1).
  - `05-models/` nặng 321 MB trong git (16 bản cũ v4.1→v6.0 ~100 MB, `vudang_encoder_fp16.onnx` 55 MB > 50 MB).
  - Tài liệu `TIEN_DO_VA_DA_LAM.md` & `MO_TA_DU_AN.md` lệch thực tế; `ViToneFix 1MB` và `ViCorrect 7MB` chạy nối tiếp trùng vai.
  - `ensureFlash` tải ngay ~35 MB cho mọi trang, chỉ chạy WASM (`numThreads=1` nếu không bật `crossOriginIsolated`).

## 2. Các Bug Thực Tế Trong `index_v80_complete.html`
1. **[NGHIÊM TRỌNG] `_flashIsPhoto` / `_flashIsBlackboard` không được gán ở đâu cả** (chỉ đọc ở L33762, L33774) → `FlashClean v2` & `HTR-v8` **không bao giờ chạy**, `StyleRouter` chạy mỗi dòng rồi bỏ kết quả.
2. **[NGHIÊM TRỌNG] `ViCorrect-Nano` tách từ sai trên JS (L33122):** Trong JS, `\w` chỉ khớp ASCII kể cả khi có cờ `u` → `"Việt"` bị tách thành `["Vi","ệ","t"]` (khác Python `['Việt']`). Mảnh `"Vi"/"hi"` có thể bị `safeDia` sửa nhầm. `vis_feats` trên web đang là giả (suy từ từ điển, không phải margin CTC thật).
3. **`runDocLayout` (L33093):** `if (sc < 0.35) continue` chạy trước ngưỡng công thức `0.30` (L33101) → bản vá `0.30` **vô hiệu**.
4. **Cắt box chữ chạm công thức (L34455-59):** Chỉ sửa `x/w`, không sửa `ang/rcx/rrw` (box xoay vẫn lặp chữ); công thức inline giữa dòng làm mất chữ bên phải; `isDisplayFormula = h >= 34px` là ngưỡng tuyệt đối (ảnh nét biến mọi phân số inline thành `$$`).
5. **`recognizeTableMarkdown` (L33217, L33245-46):** Nhân `488/sc` cho cả `x` và `y` thay vì chuẩn hóa theo `W/H` gốc → bảng không vuông bị lệch hàng; pad đen trước normalize khác Paddle.
6. **`extractDbBoxes`:** Queue giới hạn `262144` làm cụt khối lớn; cắt chồng lấn ở `midY` dễ xén dấu dòng dưới (nên cắt theo thung lũng mực); `mergeDiacriticBoxes` có thể nhập từ ngắn của dòng kề.
7. **`pickSpecialistRec`:** Resize nearest từ 1536 xuống 192 (khác `INTER_AREA` lúc train).
8. **Cache:** `CACHE_NAME` cố định + URL `@main` không gắn version; SHA chưa phủ router/v8/vicorrect/layout/slanet.
9. **`docOri`:** Chạy cả trang PDF ép vuông 224 → rủi ro xoay nhầm.

## 3. Lỗi Dữ Liệu & Huấn Luyện
- **[NGHIÊM TRỌNG] DCTC sai công thức (`model_v70.py` L236-238):** Đang dùng `argmin(grad/p)` thay vì `argmax(p - grad)` (đã test torch: 4 frame blank bị gán nhãn ký tự → nguyên nhân có thể khiến v7 thua v6 trên `viethtr`).
- **Rò rỉ tập eval:** `val_uit` trùng y hệt `val_viethtr`; v8 chọn best epoch ngay trên tập test (`val_real12mon/toan11/v48_hard/...`).
- **`ViCorrect`:** Train phụ thuộc `vis_feats` giả (đường tắt) + không đồng nhất tokenizer JS/Python.
- **`v8 specialists`:** Warm-start từ `v6` thay vì `v7`; nhãn miền bị trộn (`henrybui_v51` & `v51_batch3` bị xếp vào Printed; `real_v47` & `replay` bị xếp vào HTR); LR cao gấp 4–6× v7; không reparam khi export.
- **`FlashClean v2`:** Ép ảnh dòng về 128×256 méo tỉ lệ; GT chỉ là ảnh gốc tăng sáng p90; chọn theo PSNR synth thay vì CER.
- **`ViDet-v9`:** Resize vuông 512; nở dấu không kiểm tra dòng kề; chạy lại thầy mỗi epoch phí GPU.
- **`3 thầy`:** `SequenceMatcher` không phân biệt chữ hoa/thường ngưỡng 0.90 → lệch dấu vẫn tính đồng thuận; chỉ ghi file ở cuối.
- **`Router v2`:** Lớp `FORMULA` 100% font Hershey synth → học đường tắt theo nguồn.

## 4. Kế Hoạch Cải Thiện Vượt Bậc (Ưu Tiên 1 → 4)
1. **Ưu tiên 1 (Làm ngay, 0 giờ GPU):**
   - Tạm tắt `ViCorrect-Nano` (hoặc sửa regex `\p{L}\p{N}` + truyền margin CTC thật).
   - Gắn cờ `isPhoto`/`isBlackboard` vào canvas; sửa bug `runDocLayout` (`0.30`), cắt box xoay, `isDisplayFormula` tương đối, `SLANet_plus` W/H, cắt dòng theo thung lũng mực, gắn version cho URL CDN/cache.
   - Dựng **harness đo end-to-end (Node + ORT)** chạy đúng JS web trên 30–50 trang Gold Toán 11 + vở + bảng xanh.
2. **Ưu tiên 2 (Dữ liệu & Eval sạch):** Chia theo ảnh/trang; khóa tập test; bỏ `val_uit` trùng; gán lại nhãn miền sạch.
3. **Ưu tiên 3 (Train lại chuẩn trên T4):** Sửa công thức **DCTC** (`argmax γ`) → fine-tune `Flash v7.1` từ `v7 best` LR nhỏ; train lại `ViCorrect` từ **lỗi thật của Flash + margin thật**; 3 thầy đồng thuận **phải giữ dấu + chữ hoa/thường + lưu từng batch**.
4. **Ưu tiên 4 (Kiến trúc dài hạn):** Gộp ToneFix + ViCorrect thành 1 corrector; fine-tune thẳng `PP-OCRv5_mobile_det` thay vì ViDet từ đầu; dọn repo chuyển model cũ/>50MB sang Drive.
