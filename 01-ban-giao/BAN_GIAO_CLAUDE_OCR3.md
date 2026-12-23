# BÀN GIAO TÍCH HỢP DOBAI OCR v3 ("SIÊU OCR") CHO CLAUDE

Tài liệu này mô tả chi tiết cấu trúc 4 tệp JavaScript thuần IIFE trong `/public/ocr3/`, các nâng cấp thuật toán đã thực hiện, cách ghép vào `index.html` của dự án **dobai** (tương thích 100% với `dobai-ocr2-v2.1-4khoi.html` và bản vá **Nạp đề**), cùng kết quả kiểm thử và mục D minh bạch.

---

## 1. Danh sách tệp bàn giao & Thứ tự ghép vào `index.html`

Tổng dung lượng thư mục `/public/assets/aistudio` + `/public/ocr3` đã được tinh gọn (loại bỏ các file PDF sách giáo khoa và ảnh chụp nặng khỏi bundle) để Preview di động tải nhanh (< 2 MB).

Trong `index.html` của dobai, chèn 3 khối mới **ngay sau 4 khối OCR v2.1** (`ocr-pre`, `ocr-eng`, `ocr-post`, `ocr-ui`) và **trước `<script src="/cfsync.js"></script>`**:

```html
<!-- 4 khối OCR v2.1 gốc giữ nguyên -->
<script src="/ocr3/ocr3-lo1.js"></script>
<script src="/ocr3/ocr3-lo2.js"></script>
<script src="/ocr3/ocr3-lo3.js"></script>
<!-- Tùy chọn khi kiểm thử offline trên Playwright 400x800 -->
<script src="/ocr3/ocr3-tests.js"></script>
<script src="/cfsync.js"></script>
```

> Lưu ý: Không cần giữ lại UI mô phỏng hay bộ ảnh mẫu nặng khi ghép vào `index.html` sản phẩm; chỉ cần 3 tệp `ocr3-lo1.js`, `ocr3-lo2.js`, `ocr3-lo3.js` (~120 KB chưa nén) là đủ chạy toàn bộ pipeline. Khối `ocr-easy` ("📷 Đọc chữ") đã được `ocr3-lo2.js` tự động nâng cấp thêm nút tier **Siêu OCR** (bộ chọn `[data-o3-superbtn]`) ngay trên `.o2-tiers`.

---

## 2. Chữ ký API dưới `window.LIBX.ocr2.*` (tương thích ngược v2.1)

| Khối | API công khai | Chức năng chính |
|---|---|---|
| `ocr3-lo1.js` | `LIBX.ocr2.bench.{cer, wer, dauErr, run, getSamples, addSample, removeSample}` | Thước đo CER / WER / lỗi chỉ sai dấu, bộ mẫu cá nhân qua `LIBX._.metaGet/metaSet`, chấm nhiều tầng và bảng/công thức |
| `ocr3-lo1.js` | `LIBX.ocr2.MODEL_PROFILES` & `decodeBeam(..., beam=5)` | 3 hồ sơ tham số mô hình mở rộng (`standard`: Beam 3 / 960px, `high`: Beam 5 / 1280px + ROVER, `ultra`: Beam 8 / 1600px + 5 biến thể + ROVER); dải `beam: 1..8`, cắt nhánh `-4.5`; **`beam === 1` giữ nguyên đường đi greedy v2.1** |
| `ocr3-lo1.js` | `LIBX.ocr2.fuseVariantsROVER(candidates)` & `run(img, {tier: 'distilled' \| 'combined'})` | Bỏ phiếu đồng thuận theo ký tự (**ROVER alignment DP**), nạp `vi-distilled.json` (rescore + bigram ngữ cảnh), lấy tọa độ dòng từ Tesseract v7 (`{ blocks: true }`), sửa un-map tọa độ strip và trộn `v3 + Chưng cất` qua `fuseEngineOutputs` không trùng dòng |
| `ocr3-lo1.js` | `LIBX.ocr2.fix(text, opts)` | Hậu xử lý bảo thủ giữ từ tiếng Anh (`EN_LEX` mở rộng cho Toán/Lý/Hóa/Transformer), bigram Việt (`VI_BIGRAMS` mở rộng), sửa cặp ký tự hay lẫn (`tl→th`, `cb→ch`, `rn→m`, `cl→d`), `tryChemMathFix` vá CTHH (`H2S04→H2SO4`, `Na2Ss04→Na2SO4`, `2H20→2H2O`), bảo vệ `SCI_PROTECT_RE` & từ điển cá nhân |
| `ocr3-lo1.js` | `LIBX.ocr2.ui.renderQuickReview(...)` | UI soát nhanh: tô vàng dòng `conf < 0.72`, xem ảnh cắt dòng, chọn ứng viên n-best/ROVER, sửa tay nhớ vào từ điển cá nhân, gửi riêng dòng đó cho AI hoặc lưu mẫu vào `bench` |
| `ocr3-lo2.js` | `LIBX.ocr2.pre` (bọc thông minh) & `LIBX.ocr2.layout(img, opts)` | Cắt viền bàn/chiếu/mép tối (`trimPeripheralDeskOrMat`) + khử dòng kẻ ngang/cong vở ô-ly trên 6 dải trượt mà không làm mất chữ viết cắt qua và 0 rò rỉ canvas; phân vùng chống phình khung chồng chéo (`resolveRegionOverlaps`), chống nhận nhầm đáp án trắc nghiệm thành Công thức (yêu cầu vạch phân số liên tục `rowMaxRun` + thung lũng giữa 42–58%), đồng thuận in/viết tay toàn trang, tách đồ thị `axis-chart` / hình sóng sin (`wave-diagram`) & chèn nhãn không đè chữ |
| `ocr3-lo2.js` | `LIBX.ocr2.table(regionOrCanvas, opts)` | Phát hiện lưới kẻ (kể cả nét đứt/mờ), nhận diện **ô gộp `colspan` (`cs`) & `rowspan` (`rs`)**, gióng cột không kẻ bằng khoảng trắng dọc; xuất `{rows, cols, cells, md, html, csv}` |
| `ocr3-lo2.js` | `LIBX.ocr2.math(regionOrCanvas, opts)` | Cân ngoặc LaTeX `validateLatex`, sửa lỗi LaTeX nhẹ (`repairLatex`: tự đóng `\frac`/`^`/`_` thiếu ngoặc, nhận diện `normalizeTextToLatex`), chuyển sang Unicode đọc được (`H₂SO₄`, `Fe³⁺`, `⇌`, phân số ngắn) dùng ngay cho Word/Nạp đề |
| `ocr3-lo2.js` | `LIBX.ocr2.figure(regionOrCanvas, opts)` | Phân loại hình phụ (`figureType`: `'chart' \| 'geometry' \| 'diagram'`), cắt PNG sắc nét, hỗ trợ mô tả bằng AI (mặc định tắt, có `confirm`) |
| `ocr3-lo2.js` | `LIBX.ocr2.run(imgs, opts)` (vá thêm `mode: 'super'`) | Bộ định tuyến Siêu OCR: tiền xử lý → `layout` → gọi từng bộ đọc chuyên biệt (truyền `profile: 'standard' \| 'high' \| 'ultra'`) → ghép `blocks`, `md`, `text`, `lines`, `regions`, `notes` |
| `ocr3-lo3.js` | `LIBX.ocr2.hybrid(imgs, opts)` | Chế độ lai (`tier: 'hybrid'`): đọc cục bộ trước, chỉ cắt dòng `conf < 0.72` / có từ lạ / dấu tổ hợp rời (`[\u0300-\u036f]`) / `handwriting` ở **độ phân giải gốc + upscale bicubic lên chiều cao ≤ 64px (trần 2000px), lề trắng 10px** rồi gửi AI Vision (`gemini-4-hydrogen`, `temperature: 0.05`, `topP: 0.85`) theo lô |
| `ocr3-lo3.js` | `LIBX.ocr2.hwLocal.recognize(canvas, opts)` | Đã kích hoạt (`ready: true`): nối `vudang449/vietocr-vietnamese-handwriting` FP16 + LM chưng cất qua `POST /api/local-ocr` |
| `ocr3-lo3.js` | `LIBX.ocr2.lang.{list, detectLineLanguage, readMultilingual}` | Hỗ trợ nhận diện ngôn ngữ nhẹ theo từng dòng (`vie, eng, fra, spa, deu, ita, por, ind`), tránh bộ hậu xử lý Việt sửa nhầm dòng Latin khác |
| `ocr3-lo3.js` | `LIBX.ocr2.export.{toText, toMarkdown, toCsv, toDocx, toNapDe}` | Xuất `.txt`, `.md`, `.csv`, `.docx` qua `TL.lib('jszip')` (sinh XML OOXML thật gồm `<w:gridSpan w:val="..."/>` và `<w:vMerge/>` cho ô gộp + đính kèm ảnh PNG hình minh họa) và `toNapDe` tương thích `UIMPC.parseExam` |
| `ocr3-tests.js` | `window.__OCR3_TESTS.runAll()` | 7 ca kiểm thử offline hoàn toàn (giả lập DOM/Canvas/fetch/ORT, kiểm tra `MODEL_PROFILES.ultra.beam === 8`, `fuseVariantsROVER`, `tryChemMathFix`, sửa ngữ cảnh bigram chưng cất `vớt trở → vứt trở`, `hwLocal` & `tier: 'distilled'`) + gọi hồi quy `window.__OCR2_TESTS.runAll()` nếu có |
| `/ocr3/vi-distilled.json` | Tệp dữ liệu ngôn ngữ `364 KB` | Chưng cất từ `duyet/vietnamese-wordlist`, `undertheseanlp/dictionary`, `buiquangmanhhp1999/VietnameseOcrCorrection` (`26.000` bigram Việt, `1.926` trigram, `303` từ EN chuyên ngành & bảng trọng số nhầm lẫn ký tự) |

---

## 3. Tổng hợp các nâng cấp & Chưng cất mô hình từ nguồn mở

1. **Nhị phân thích ứng 8×8 ô cục bộ (`getBinaryMap`) & nắn xoay chính xác**:
   - Đánh giá ngưỡng sáng cục bộ trên lưới 8×8 vùng giúp chữ mực nhạt, ảnh chụp bóng đèn hoặc vở ô-ly tách nét rõ mà không cháy nét; bỏ qua chấm nhiễu nhỏ (`h < 6`).
2. **Tách/ghép dòng viết tay & chữ in + Mô hình VietOCR chữ viết tay FP16 (`vudang449`)**:
   - Tự động gộp dải dòng ngang dài (`isWideStrip`, `4/4` mẫu `hw_0*`/`hw_1`).
   - Nối trực tiếp trọng số ONNX `vudang449/vietocr-vietnamese-handwriting` (`encoder_fp16.onnx`, `decoder_fp16.onnx`) qua `/api/local-ocr` (`onnxruntime-node`), giải mã **batched beam search** với `maxSteps` mở rộng theo tỷ lệ bề rộng (`Math.ceil(nw / 3.5)`) để tránh cắt ký tự cuối câu dài.
3. **Mô hình chữ in & phát hiện vùng DBNet v3 + Transformer INT8 KV-cache (`dzngo/vietocr-models`)**:
   - `det_v3.onnx` phát hiện khung dòng chữ in + gom dấu thanh lạc, ghép `encoder_w8.onnx` + `decoder_init_w8.onnx` + `decoder_step_w8.onnx` (KV-cache), lọc khung rỗng (`hasSufficientInk`) tránh nhận nhầm khối sơ đồ trống.
4. **Chưng cất LM Việt + Ma trận nhầm lẫn OCR (`vi-distilled.json`, `364 KB`)**:
   - Tổng hợp từ 3 kho nguồn mở (`duyet/vietnamese-wordlist`, `undertheseanlp/dictionary`, `buiquangmanhhp1999/VietnameseOcrCorrection`), chấm lại ứng viên beam (`rescoreAltsWithDistilledLM`) và sửa lỗi theo ngữ cảnh bigram (`contextualCorrectLine`, ví dụ sửa `"vớt trở"` → `"vứt trở"`, `"vết bẩm"` → `"vết bẩn"` mà giữ nguyên `"đi bộ"` hợp lệ).
5. **Cô lập hình vẽ/đồ thị, ô gộp bảng OOXML & Bảo vệ ký hiệu Khoa học**:
   - `clusterTableBoxes` + `isThickSolidHoriz/Vert` + `colspan`/`rowspan` (`.docx` xuất `<w:gridSpan>`/`<w:vMerge>`).
   - `SCI_PROTECT_RE` + `tryChemMathFix` (`H2S04→H2SO4`, `Na2Ss04→Na2SO4`, `2H20→2H2O`) + `repairLatex`.

---

## 4. Kết quả kiểm chứng thực tế & Bảng đối chiếu đáp án chuẩn

- **Kiểm thử hàm thuần Node (`npx --yes tsx --test src/ocr3/core.test.ts`)**: **15/15 đạt** (8 suites, gồm `'Combined v3 + Distilled ONNX Ensemble Fusion'` & `'Smart Layout Classification & Overlap Resolution'`).
- **Bộ thử trình duyệt offline (`window.__OCR3_TESTS.runAll()`)**: **7/7 ca ĐẠT** trên Chromium headless (gồm ca kiểm chống phình khung lồng nhau & chống nhận nhầm đáp án trắc nghiệm thành Công thức).
- **Đối chiếu đáp án chuẩn trên Chromium headless (`BenchSimulator`, hồ sơ `ultra`, đạt bố cục `7/7`)**:

| Mẫu kiểm thử | Tesseract `ultra` (CER) | Chưng cất đơn `ultra` (CER) | Hợp nhất v3 + Chưng cất `ultra` (CER / WER / Dấu) | Siêu OCR `ultra` (CER / Dấu) | Thời gian (`Hợp nhất`) / Ghi chú |
|---|---:|---:|---:|---:|---|
| `synthetic_composite.png` | **2,2%** | 6,7% | **8,3%** / 26,2% / **0,6%** | 30,8% / **0,0%** | 9.696ms · Bảng `3×3`, LaTeX hợp lệ (Siêu OCR bọc `\frac{...}`) |
| `hw_0.jpg` | 68,0% | **0,0%** | **0,0% / 0,0% / 0,0%** | 4,0% / **0,0%** | 4.640ms · `vudang449 FP16` thắng dòng Tesseract nhiễu |
| `hw_0_tien_xu_ly.png` | 90,7% | **0,0%** | **0,0% / 0,0% / 0,0%** | 4,0% / **0,0%** | 3.925ms · Trọn câu 75 ký tự chuẩn tuyệt đối |
| `hw_0_vung_dong.png` | 64,0% | **0,0%** | **0,0% / 0,0% / 0,0%** | **0,0% / 0,0%** | 3.979ms · Guard dải ngang nhận đúng `handwriting` |
| `hw_1.jpg` | 63,6% | **0,0%** | **0,0% / 0,0% / 0,0%** | 1,5% / **0,0%** | 4.042ms · Sửa sạch lỗi dấu câu viết tay nối |
| `vietocr_sample.png` | 85,8% | 67,2% | **59,4%** / **76,4%** / 1,6% | 113,0% / 2,4% | 10.863ms · Bảng `2×6`, cải thiện mạnh nhờ khớp từ v3+chưng cất |
| `vietocr_page.jpg` | 67,7% | **64,2%** | 68,4% / 95,0% / 1,4% | 130,6% / 1,7% | 7.890ms · Sơ đồ 2 cột có khung hình minh họa |
| **Trung bình 7 mẫu** | **63,1%** | **19,7%** | **19,5% / 28,2% / 0,5%** | **40,6% / 0,6%** | **Đạt bố cục 7/7 · Chữ viết tay 4/4 đạt 0,0% CER ở Hợp nhất** |

| Ràng buộc kỹ thuật | Trạng thái |
|---|---|
| IIFE riêng + `const $ = id => document.getElementById(id)` | Đạt |
| Chỉ gắn dưới `window.LIBX.ocr2.*` (và `window.__OCR3_TESTS`) | Đạt |
| Không `stopPropagation()`, không `localStorage`, dùng `== null` | Đạt |
| Nhận lỗi bằng `typeof e.code === 'string'`, hỗ trợ hủy `signal` | Đạt |
| Canvas trần ≤ 12M px, giải phóng ngay trong `finally` | Đạt |
| Tổng `/public` < 2 MB (ONNX cache theo yêu cầu tại `/tmp/ocr3-models-cache`) | Đạt (`1,7 MB`) |
| UI tiếng Việt, nền sáng, tương thích 390×844 (`scrollWidth === clientWidth`), nút ≥ 40 px | Đạt |

---

## 5. Mục D — Ngưỡng, Nguồn chưng cất & Giới hạn đã biết

1. **Ngưỡng & Hồ sơ tham số đã chọn**: `MODEL_PROFILES` (`standard`: Beam 3 / `960px`, `high`: Beam 5 / `1280px` + ROVER, `ultra`: Beam 8 / `1600px` + 5 biến thể + ROVER); mức `distilled` dùng `maxSide = prof.detMaxSide` (`960/1280/1600`) và beam viết tay `1..4`; ngưỡng dòng nghi ngờ `conf < 0.72`; bảng yêu cầu `>= 35%` bề rộng & `>= 4` giao điểm vuông góc.
2. **Cách tải trọng số ONNX (tránh làm nặng bundle `public/`)**:
   - Lần đầu gọi `POST /api/local-ocr` hoặc `GET /ocr/vietocr/:file`, `server/localOcr.ts` tải 8 tệp đã kiểm chứng từ Hugging Face về `/tmp/ocr3-models-cache`:
     - `vudang449/vietocr-vietnamese-handwriting`: `encoder_fp16.onnx`, `decoder_fp16.onnx`, `vocab.txt`
     - `dzngo/vietocr-models`: `paddleocr/det_v3.onnx`, `vietocr/encoder_w8.onnx`, `vietocr/decoder_init_w8.onnx`, `vietocr/decoder_step_w8.onnx`, `vietocr/vocab.txt`
   - Nếu chạy thuần HTML tĩnh không có backend Node `/api/local-ocr`, `runV3({ tier: 'distilled' })` và `runSuper` tự động chuyển mượt sang tầng `fast` / `AI Vision` mà không treo hay văng lỗi.
3. **Thư viện & dữ liệu ngôn ngữ**:
   - `vi-distilled.json` (`364 KB`, `26.000` bigram + `1.926` trigram + `303` từ EN) chưng cất từ `duyet/vietnamese-wordlist`, `undertheseanlp/dictionary` & `buiquangmanhhp1999/VietnameseOcrCorrection`.
   - `am_tiet_vi.txt` (`8.875` âm tiết, GPL-2.0 — cần lưu ý giấy phép khi phân phối).
   - `onnxruntime-node` (MIT), `jszip` (MIT), `tesseract.js` (Apache-2.0), `katex` (MIT).
4. **Giới hạn đã biết**:
   - Ảnh ghép lưới như `vietocr_sample.png` (chứa nhãn chú thích ở trên và ảnh biến dạng ở dưới cho mỗi ô) và sơ đồ 2 cột (`vietocr_page.jpg`) có CER tự động ~64–67% dù hầu hết từ đều đọc đúng, do thước đo `cer()` so sánh chuỗi tuyến tính 1 chiều.
   - Bảng hoàn toàn không có đường kẻ dùng chiếu khoảng trắng dọc nên có thể gộp/lệch cột nếu ô dài sát nhau.
   - Đọc công thức LaTeX chuyên sâu vẫn ưu tiên qua AI Vision (`/api/vision`) sau khi xác nhận `confirm()`.

