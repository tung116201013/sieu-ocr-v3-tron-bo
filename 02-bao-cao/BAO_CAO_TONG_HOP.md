# BÁO CÁO TỔNG HỢP TRỌN BỘ — SIÊU OCR v3

- **Thời điểm đóng gói**: 2026-12-23T10:34:00.305Z
- **Tổng số tệp trong gói**: 33 tệp
- **Tổng dung lượng gốc**: 115.69 MB (121,309,300 bytes)

## 1. Bảng tự rà ràng buộc kỹ thuật

| Hạng mục kiểm | Trạng thái |
| --- | --- |
| IIFE + const $ = id => document.getElementById(id) | Đạt — mọi tệp public/ocr3/*.js là IIFE riêng biệt, không dùng $ toàn cục. |
| Không thêm tên toàn cục (chỉ window.LIBX.ocr2.*) | Đạt — ngoại trừ window.__OCR3_TESTS cho bộ thử. Không đụng TL/PDFX/IMGX/TS/V/S/D/W. |
| Không stopPropagation() & không localStorage | Đạt — ủy quyền sự kiện bằng closest("[data-o3-...]"); lưu mẫu/từ điển qua LIBX._.metaGet/metaSet. |
| Lỗi TL.mkErr kiểm bằng typeof e.code === "string" | Đạt — tuân thủ 7 mã lỗi quy định, hỗ trợ hủy qua signal (checkAbort). |
| Toán tử == null · Giới hạn Canvas ≤ 12M px | Đạt — kiểm soát MAX_CANVAS_PX = 12000000, giải phóng canvas/tensor ngay trong finally. |
| Tối ưu Preview di động (< 2 MB tổng dung lượng public/) | Đạt — public/ giữ gọn 1.7 MB; trọng số ONNX tải theo yêu cầu vào /tmp/ocr3-models-cache và đóng gói đủ khi xuất .zip. |
| Responsive 390px & Nút ≥ 40px | Đạt — kiểm tra trên Chromium 390×844 (scrollWidth === clientWidth), mọi nút/select h-10 ≥ 40px. |

## 2. Mục D — Ngưỡng, nguồn chưng cất & giới hạn đã biết

### 1. Nguồn chưng cất ONNX & Từ điển mở đã tích hợp

Chữ viết tay: vudang449/vietocr-vietnamese-handwriting (Hugging Face encoder_fp16.onnx + decoder_fp16.onnx, batched beam search). Chữ in: dzngo/vietocr-models (PaddleOCR det_v3.onnx + Transformer INT8 KV-cache encoder_w8/decoder_init_w8/decoder_step_w8). Ngôn ngữ: vi-distilled.json từ duyet/vietnamese-wordlist, undertheseanlp/dictionary, buiquangmanhhp1999/VietnameseOcrCorrection & am_tiet_vi.txt (8.875 âm tiết).

### 2. Trạng thái khung cắm hwLocal & Công thức cục bộ

LIBX.ocr2.hwLocal đã kích hoạt (ready: true), gọi POST /api/local-ocr { model: "hw" } bằng onnxruntime-node (đọc trọn hw_0* và hw_1 với 0,0% CER), tự dự phòng mượt về fast/AI khi không có backend Node. Đọc công thức LaTeX chuyên sâu dùng AI Vision hoặc fallback chuẩn hóa cục bộ qua ocr-math.

### 3. Dữ liệu ngôn ngữ & Thư viện npm đã dùng

vi-distilled.json (MIT/Apache-2.0 từ kho nguồn mở), am_tiet_vi.txt (GPL-2.0 — nạp qua /ocr/am_tiet_vi.txt). Thư viện npm: onnxruntime-node (MIT), jszip (MIT), tesseract.js (Apache-2.0), katex (MIT), @google/genai (Apache-2.0), pdfjs-dist (Apache-2.0).

### 4. Kết quả đối chiếu đáp án chuẩn & Giới hạn đã biết

Đạt 17/17 unit tests (src/ocr3/core.test.ts · 8 suites) và 7/7 ca thử offline (ocr3-tests.js, gồm kiểm chống phình khung lồng nhau & đáp án trắc nghiệm giả công thức). Đo trên Chromium hồ sơ ultra: (1) Hợp nhất v3 + Chưng cất đạt 7/7 bố cục, CER TB 19,5% (WER 28,2%, Lỗi dấu TB 0,5% — giảm >3 lần so với Tesseract 63,1%), 4/4 ảnh viết tay hw_0/hw_0_pre/hw_0_vung/hw_1 đạt 0,0% CER / 0,0% WER / 0,0% dấu, composite đạt 8,3% CER và lưới vietocr_sample giảm còn 59,4% CER; (2) Siêu OCR đạt 7/7 bố cục, CER TB 40,6%, Lỗi dấu 0,6%.

## 3. Danh sách đầy đủ tệp trong gói

| Đường dẫn | Nhóm | Dung lượng (bytes) | SHA-256 (16 ký tự đầu) |
| --- | --- | ---: | --- |
| `01-ban-giao/BAN_GIAO_CLAUDE_OCR3.md` | handoff | 14,461 | `11a670015a79d5a3` |
| `01-ban-giao/GIAO_VIEC_HYDROGEN_OCR3.md` | handoff | 20,440 | `8befd2fceeef6df9` |
| `01-ban-giao/TAI_LIEU_PHU.txt` | handoff | 2,612 | `53bfe0db47f96648` |
| `01-ban-giao/dobai-ocr2-v2.1-4khoi.html` | handoff | 113,522 | `d2b36a23153490fa` |
| `03-ma-nguon-ocr3/ocr3-lo1.js` | code | 139,309 | `d7dd70fbea44f7b1` |
| `03-ma-nguon-ocr3/ocr3-lo2.js` | code | 165,029 | `fa74de916edcb2a5` |
| `03-ma-nguon-ocr3/ocr3-lo3.js` | code | 32,224 | `79d8c4ad04cb0b1b` |
| `03-ma-nguon-ocr3/ocr3-tests.js` | code | 25,868 | `0b8b710acb0bbc84` |
| `03-ma-nguon-ocr3/ocr2-tests.js` | code | 19,417 | `d91e226015817c31` |
| `03-ma-nguon-ocr3/core.ts` | code | 90,159 | `4faa3eb8080e5c33` |
| `03-ma-nguon-ocr3/core.test.ts` | code | 29,814 | `51fd1f0d16b813a1` |
| `03-ma-nguon-ocr3/localOcr.ts` | code | 46,552 | `748ed25f2800cb25` |
| `03-ma-nguon-ocr3/server.ts` | code | 23,876 | `297b7eae85536e2d` |
| `03-ma-nguon-ocr3/distill_vi_resources.mjs` | code | 12,551 | `f540346b1d98b44d` |
| `04-du-lieu/vi-distilled.json` | data | 372,708 | `12751dfa4470b02b` |
| `04-du-lieu/am_tiet_vi.txt` | data | 54,434 | `bd925c24d938ceb3` |
| `04-du-lieu/sampleGroundTruth.ts` | data | 12,918 | `facd4eab9fb1aab9` |
| `04-du-lieu/samples/hw_0.jpg` | data | 42,022 | `74823335024d66e7` |
| `04-du-lieu/samples/hw_0_tien_xu_ly.png` | data | 256,244 | `61f515cd4dfaed61` |
| `04-du-lieu/samples/hw_0_vung_dong.png` | data | 255,069 | `5fc763e0e85045b5` |
| `04-du-lieu/samples/hw_1.jpg` | data | 38,532 | `bcccf2bcd960c1de` |
| `04-du-lieu/samples/vietocr_page.jpg` | data | 182,829 | `7c806f6c4fd5079c` |
| `04-du-lieu/samples/vietocr_sample.png` | data | 185,140 | `9c2cf7a09a588f1b` |
| `05-models/vudang_encoder_fp16.onnx` | models | 56,840,986 | `76d0f32db0b8e2e9` |
| `05-models/vudang_decoder_fp16.onnx` | models | 20,200,927 | `9074104e8bf7f78d` |
| `05-models/vudang_vocab.txt` | models | 701 | `17f72cc46a4c2ac4` |
| `05-models/det_v3.onnx` | models | 2,429,873 | `ee40e80071ba3a32` |
| `05-models/encoder_w8.onnx` | models | 28,748,960 | `30f214dfc30b7b6b` |
| `05-models/decoder_init_w8.onnx` | models | 830,387 | `589b29b5abedc38e` |
| `05-models/decoder_step_w8.onnx` | models | 10,116,665 | `b2f1aac545026b03` |
| `05-models/dz_vocab.txt` | models | 707 | `48795e0b373d0e0e` |
| `05-models/vietocr.json` | models | 645 | `fe24db61590ab08e` |
| `02-bao-cao/bao-cao-tu-ra-va-muc-d.json` | report | 3,719 | `f52f62baa55a51b5` |
