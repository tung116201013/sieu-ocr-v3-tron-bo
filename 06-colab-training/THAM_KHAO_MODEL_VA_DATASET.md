# Tài nguyên Huấn luyện & Mã nguồn OCR tiếng Việt tham khảo

Tổng hợp các repo GitHub, model pretrained trên Hugging Face và dataset mở để tham khảo khi nâng cấp Siêu OCR v4 (đặc biệt cho bản **Flash** CRNN/SVTR-Tiny, fine-tune **Standard/Pro** và xuất ONNX).

## 1. Mã nguồn OCR & Xuất ONNX đáng tham khảo

| Repo / Nguồn | Điểm nổi bật | Ứng dụng cho dự án |
| --- | --- | --- |
| [pbcquoc/vietocr](https://github.com/pbcquoc/vietocr) | Framework VietOCR chuẩn cho tiếng Việt (VGG-Transformer & VGG-Seq2Seq) | Nền tảng fine-tune **Standard** và **Pro** |
| [buiquangmanhhp1999/ConvertVietOcr2Onnx](https://github.com/buiquangmanhhp1999/ConvertVietOcr2Onnx) | Script chuyển đổi model VietOCR từ PyTorch sang ONNX | Tham khảo tách encoder/decoder để xuất `.onnx` sau khi fine-tune |
| [trinhtuanvubk/handwritten-ocr](https://github.com/trinhtuanvubk/handwritten-ocr) | Cài đặt **SVTR** cho OCR chữ viết tay tiếng Việt (Kalapa 2023), có KenLM & export ONNX | Tham khảo nâng cấp model **Flash** / **Pro** |
| [KhoaLeDang2375/Recognizing-Vietnamese-handwriting](https://github.com/KhoaLeDang2375/Recognizing-Vietnamese-handwriting) | Hệ thống nhận diện chữ viết tay tiếng Việt dùng cả **CRNN** và **SVTR** | Tham khảo kiến trúc nhẹ thay thế CRNN thuần |
| [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Bộ toolkit OCR siêu nhẹ đa ngôn ngữ (DBNet v3/v4, SVTR, PP-OCR mobile) | Tham khảo detector & quantization (lưu ý: `vi_dict.txt` mặc định thiếu chữ hoa tiếng Việt — xem [Issue #15189](https://github.com/PaddlePaddle/PaddleOCR/issues/15189)) |
| [PT-Perkasa-Pilar-Utama/ppu-paddle-ocr](https://github.com/PT-Perkasa-Pilar-Utama/ppu-paddle-ocr) | SDK PaddleOCR viết bằng TypeScript cực nhẹ, chạy được Node/Bun/mobile | Tham khảo tối ưu suy luận JS/TS |
| [bmd1905/vietnamese-ocr](https://github.com/bmd1905/vietnamese-ocr) | Kết hợp PaddleOCR detection + VietOCR recognition cho tiếng Việt | Tham khảo pipeline hợp nhất detection + recognition |
| [hoaivannguyen/deepdoc_vietocr](https://github.com/hoaivannguyen/deepdoc_vietocr) | Thay thế recognizer của DeepDoc bằng VietOCR ONNX | Tham khảo xử lý layout tài liệu & bảng tiếng Việt |

## 2. Model Pretrained trên Hugging Face

- **[DungHugging/vietocr-handwritten-finetune](https://huggingface.co/DungHugging/vietocr-handwritten-finetune)** — VietOCR fine-tune trên mẫu chữ viết tay tiếng Việt thực tế (line-level OCR).
- **[Nguyenhhh/crnn-vietnamese-ocr](https://huggingface.co/Nguyenhhh/crnn-vietnamese-ocr)** — Model CRNN gọn nhẹ cho tiếng Việt.
- **[tamkhojj/Vietnamese-OCR](https://huggingface.co/tamkhojj/Vietnamese-OCR)** — Checkpoint OCR tiếng Việt khác để đối chiếu.

## 3. Dataset mở để huấn luyện & fine-tune

- **[5CD-AI/Viet-OCR-VQA-flash2](https://huggingface.co/datasets/5CD-AI/Viet-OCR-VQA-flash2)** — Hơn 137.000 ảnh có chứa văn bản tiếng Việt kèm mô tả & QA (`gated=manual`).
- **[daominhwysi/vietnamese-ocr](https://huggingface.co/datasets/daominhwysi/vietnamese-ocr)** — Dataset OCR tiếng Việt trên Hugging Face.
- **[qhnhynmm/ViOCRVQA](https://github.com/qhnhynmm/ViOCRVQA)** — Bộ benchmark & dataset Vietnamese OCR-VQA.

## 4. Kho tài nguyên mới cập nhật (đã kiểm tra trực tiếp HuggingFace API — 2026-12-30)

### A. Công khai 100% — Tải được NGAY (`gated=False`)
- **[ANZ-Innovation/OCeanpaRk-small-v1](https://huggingface.co/ANZ-Innovation/OCeanpaRk-small-v1)** *(Model)* — Fine-tune từ `tieubaoca/pp-ocrv6-medium-rec-vietnamese` trên chính bộ 60.247 dòng chữ viết tay `5CD-AI/VietHTR-Line`. Có thể tải về chấm đối chiếu trực tiếp & chưng cất kiến thức viết tay sang Flash.
- **[tieubaoca/pp-ocrv6-medium-rec-vietnamese](https://huggingface.co/tieubaoca/pp-ocrv6-medium-rec-vietnamese)** *(Model)* — Pretrained PP-OCRv6 tiếng Việt cỡ trung.
- **[DataStudio/OCR_handwritting_HAT2023](https://huggingface.co/datasets/DataStudio/OCR_handwritting_HAT2023)** *(Dataset parquet)* — Dữ liệu chữ viết tay tiếng Việt mức dòng & từ, tải trực tiếp không cần xin quyền.
- **[Leo1903/meddiesOCR](https://huggingface.co/datasets/Leo1903/meddiesOCR)** *(Dataset)* — Bộ văn bản tiếng Việt chữ in A4 & bảng biểu (`meddies-ocr`).
- **[wanderkid/UniMER_Dataset](https://huggingface.co/datasets/wanderkid/UniMER_Dataset)** *(Dataset)* — 1.061.791 công thức Toán → LaTeX (gồm 74.502 công thức viết tay HME100K + 8.834 CROHME + 158K Pix2tex + 820K ArXiv).

### B. Gated (Cần bấm xin quyền trên Hugging Face)
- **[GreenNode/VieDocOCR-Benchmark](https://huggingface.co/datasets/GreenNode/VieDocOCR-Benchmark)** *(Dataset, `gated=auto` — duyệt tự động tức thì)* — 12.700 trang tài liệu tiếng Việt (ViDocParse EMNLP 2026, MDP-VI 160 trang ảnh chụp/digital SGK & đề thi, Meddies đã review 2 lượt, VNOnDB).
- **[5CD-AI/VietHTR-Line](https://huggingface.co/datasets/5CD-AI/VietHTR-Line)** *(Dataset, `gated=manual`)* — 60.247 dòng chữ viết tay tiếng Việt thật (59.247 train / 1.000 test, 1.27 GB).

