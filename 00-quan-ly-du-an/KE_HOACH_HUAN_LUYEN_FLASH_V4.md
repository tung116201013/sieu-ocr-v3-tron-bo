# Kế Hoạch Huấn Luyện Model Flash v4.1 Trên Máy Ảo Antigravity (CPU)

*Ngày lập: 26/12/2026 — Áp dụng cho phiên làm việc mới trên cùng dự án `tung116201013/sieu-ocr-v3-tron-bo`.*

## 1. Mục tiêu & tiêu chí đầu ra
Nâng cấp `Flash OCR` từ bản cũ `FlashCRNN` (`0.79M` params, `H=32px`, `2.19 MB` INT8 ONNX) lên **Flash v4.1** đạt:
- **Nhanh & nhẹ:** INT8 ONNX **~3–5 MB**, chạy 1 lượt CTC duy nhất (không autoregressive decoder), tương thích trực tiếp pipeline `det_v3.onnx` trong `05-models/unified_models.json`.
- **Chính xác cao tiếng Việt + công thức/ký hiệu phổ thông:** Tăng chiều cao đầu vào từ `32px` → **`48px`** để phân biệt rõ dấu thanh + mũ (`ấ/ẫ/ậ/ắ/ẵ/ặ/ữ/ự`), mở rộng từ điển `flash_vocab.txt` (giữ 230 ký tự cũ + bổ sung ký hiệu toán học phổ biến nếu cần).
- **Đánh giá khách quan:** Đo **CER, WER, tỷ lệ sai dấu tiếng Việt và tốc độ ms/dòng** trên `04-du-lieu/samples/` + tập validation Toán 11, so sánh trực tiếp trước/sau với `05-models/flash_ocr_int8.onnx` cũ.

## 2. Khả thi & chiến lược tối ưu khi train trên máy ảo CPU (4 vCPU, 15 GB RAM, không GPU)
Máy ảo không có GPU nên **không train mạng nặng từ con số 0 trên hàng trăm nghìn ảnh**. Áp dụng chiến lược 3 mũi nhọn để đạt chất lượng cao ngay trên CPU:
1. **Kiến trúc nhẹ tối ưu cho CPU (`PP-LCNetV3` + `SVTR-Neck/FRM` + `CTC`, ~1.8M–3.2M params, tham khảo `07-tham-khao/handwritten-ocr/nnet/lcnetv3.py`, `svtrnet.py` và `Topdu/OpenOCR` SVTRv2):**
   - Dùng Depthwise-Separable Conv + RepVGG/LCNetV3 nên tốc độ train & inference trên CPU nhanh gấp ~3–4× so với Conv thường.
   - Tích hợp thêm nhánh **SGM (Semantic Guidance Module)** chỉ bật lúc train và bỏ khi export ONNX (nếu chi phí CPU cho phép) hoặc label smoothing + CTC focal/blank-regularized loss.
2. **Ưu tiên Transfer Learning (Warm-start) trước khi train từ đầu:**
   - Giai đoạn 0 kiểm tra tải được trọng số pretrained nhẹ (như `OpenOCR` SVTRv2-Tiny / `PaddleOCR` `latin_PP-OCRv3_rec` hoặc `PP-OCRv5_mobile_rec` chuyển đổi sang PyTorch) → fine-tune ngay sẽ giảm thời gian train trên CPU xuống **10×** và độ chính xác cao hơn hẳn.
   - Nếu chuyển đổi trọng số pretrained không tương thích sạch, train trực tiếp kiến trúc `PP-LCNetV3-SVTR-Lite` (~2.0M params) theo lộ trình Curriculum Learning (ảnh sạch → ảnh nhiễu/chụp thực tế).
3. **Train theo chặng có checkpoint + đồng bộ liên tục:**
   - Mỗi lệnh chạy tối đa 450–500 giây (dưới trần 600s), tự lưu `checkpoint_last.pt` và `checkpoint_best.pt` sau mỗi epoch, hỗ trợ `--resume`.
   - Cuối mỗi mốc lớn chạy `python3 00-quan-ly-du-an/sync_all.py` để lưu code/log lên GitHub và model nặng (`--heavy`) lên Drive 5 TB (`03-flash-models`).

## 3. Lộ trình 5 giai đoạn thực thi

### Giai đoạn 1 — Chuẩn bị môi trường & dữ liệu gốc (~5–10 phút)
- Cài `torch` bản **CPU-only** (`--index-url https://download.pytorch.org/whl/cpu`), `onnx`, `onnxruntime`, `opencv-python-headless`, `numpy`, `Pillow`, `datasets` (nếu cần tải HF).
- Tải ảnh gốc từ Drive 5 TB về thư mục làm việc `~/flash_v4_train/data/`:
  - `toan11_134pages_png.zip` (ID: `1jGVhMSS_yIioxreG96dW8mYIqlIoViB6`) — 134 ảnh SGK Toán 11 khớp với 133 trang Gold Standard trong `04-du-lieu/ocr-teachers-toan11-full/gold_standard/`.
  - `pdf-dataset-v4-7pdfs.zip` (ID: `1HTDPiby41PyeM3W2lBohcQcF64rECkn4`) — ảnh 7 bộ PDF SGK/đề ôn.
  - `flash_crnn.pt` (ID: `1itEI-kg-GakzFNCE8QdMh9zk3ZdpojTG`) — tham khảo đối chứng kiến trúc cũ.

### Giai đoạn 2 — Tạo bộ dữ liệu dòng chất lượng cao (Line-Crop + Alignment + Mix)
1. **Cắt dòng từ 133 trang SGK Toán 11:**
   - Chạy `05-models/det_v3.onnx` cắt từng dòng văn bản từ 133 ảnh PNG Toán 11.
   - Căn chỉnh nhãn sạch từng dòng bằng `gold_standard/*.md` kết hợp cross-check bằng teacher `05-models/encoder_w8.onnx` + `decoder_*_w8.onnx` (`dzngo_w8`) và kết quả `lightonocr_3_4b.jsonl` (chỉ giữ dòng có độ khớp cao, loại bỏ dòng công thức 2D vỡ cấu trúc hoặc nhãn lệch).
2. **Bổ sung nguồn dữ liệu mở tiếng Việt (HuggingFace / tổng hợp):**
   - Trộn một phần dữ liệu thực (chữ in + chữ viết tay tiếng Việt) từ `5CD-AI/VietHTR-Line` / `brianhuster/VietnameseOCRdataset` (lấy tập con vừa sức CPU, ví dụ 20k–40k dòng sạch).
   - Sinh thêm dữ liệu tổng hợp đa font tiếng Việt từ `04-du-lieu/am_tiet_vi.txt` + trích câu từ `gold_standard/*.md` (kèm augmentation thực tế: mờ nhẹ, nghiêng, ánh sáng không đều, nhiễu camera, JPEG artifacts) để phủ đủ 100% âm tiết và dấu tiếng Việt.
3. **Chia tập cố định (không rò rỉ dữ liệu):**
   - `train` (~90%) / `val` (~10%, chia theo **trang** đối với Toán 11 để đánh giá trung thực), lưu manifest JSONL trong `~/flash_v4_train/dataset/`.

### Giai đoạn 3 — Đo Baseline & Xây dựng mã nguồn Flash v4.1
- Viết script benchmark chuẩn `06-colab-training/flash_v4/eval_onnx.py`, đo baseline của `05-models/flash_ocr_int8.onnx` cũ trên:
  - Bộ mẫu `04-du-lieu/samples/` + `04-du-lieu/sampleGroundTruth.ts`
  - Tập `val` Toán 11 vừa tạo.
- Triển khai mã nguồn huấn luyện sạch, tái sử dụng được trong `06-colab-training/flash_v4/`:
  - `model.py` (`FlashSVTRv2Lite`: `H=48`, `PP-LCNetV3` stem + `SVTR` local/global mixer + `FRM` + `CTC`, có tùy chọn warm-start pretrained).
  - `dataset.py` (augmentations chuyên cho ảnh chụp tài liệu/SGK + `am_tiet_vi.txt` synthetic on-the-fly).
  - `train.py` (PyTorch CPU `torch.set_num_threads(4)`, AdamW + CosineLR + EMA + auto-checkpoint + `--resume` + `--max-minutes 7`).
  - `export_onnx.py` (export FP32 ONNX + quantize INT8 dynamic/static + verify sai số logits & tốc độ bằng `onnxruntime`).

### Giai đoạn 4 — Huấn luyện theo chặng (Checkpointed Training)
- **Chặng 1 (Smoke test — 1 epoch nhỏ):** Xác nhận loss giảm đều, không NaN, tốc độ giây/step ổn định, export ONNX chạy trơn tru.
- **Chặng 2 (Main training):** Train nhiều chặng liên tiếp (`--resume`), theo dõi `val_cer`, `val_wer`, `val_diacritic_acc` sau mỗi chặng; chỉ lưu `best` khi cải thiện thực sự.
- **Chặng 3 (Fine-tune dữ liệu thực):** Giảm learning rate, tăng tỷ trọng ảnh thực (Toán 11 + chữ chụp/viết tay) để tối ưu độ chính xác thực chiến.

### Giai đoạn 5 — Xuất bản, Benchmark & Đồng bộ 2 chiều
- Xuất `flash_v4.1_fp32.onnx` và `flash_v4.1_int8.onnx` (~3–5 MB) + `flash_v4.1_vocab.txt`.
- Chạy bảng so sánh trực tiếp **Flash v3 cũ vs Flash v4.1 mới** (CER, WER, sai dấu, kích thước MB, tốc độ ms/dòng).
- Nếu Flash v4.1 vượt rõ rệt bản cũ: cập nhật `05-models/` (hoặc lưu bản mới song song để người dùng duyệt trước khi thay thế), ghi báo cáo vào `02-bao-cao/`, cập nhật `00-quan-ly-du-an/TIEN_DO_VA_DA_LAM.md` & `MUC_LUC_BO_CUC_FILE.md`, rồi đồng bộ bằng `sync_all.py` lên cả GitHub lẫn Drive 5 TB.
