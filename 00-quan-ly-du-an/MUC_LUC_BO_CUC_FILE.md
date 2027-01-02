# Mục Lục & Bố Cục File Dự Án

*Đồng bộ giữa GitHub (`tung116201013/sieu-ocr-v3-tron-bo`, nhánh `main`) và Google Drive 5 TB (`antigravity/`).*

---

## 1. Bố cục trên GitHub (`tung116201013/sieu-ocr-v3-tron-bo`)

```text
sieu-ocr-v3-tron-bo/
├── AGENTS.md                           # Luật bắt buộc dự án (tự động nạp mọi phiên Antigravity)
├── README.md                           # Giới thiệu gốc của repo
├── manifest.json                       # Manifest tệp gốc bản v3
│
├── 00-quan-ly-du-an/                   # ★ THƯ MỤC QUẢN LÝ DỰ ÁN (đồng bộ 2 chiều GitHub ↔ Drive)
│   ├── MO_TA_DU_AN.md                  # Miêu tả dự án, mục tiêu & kiến trúc model
│   ├── YEU_CAU_NGUOI_DUNG.md           # Toàn bộ yêu cầu & luật của chủ dự án
│   ├── TIEN_DO_VA_DA_LAM.md            # Tiến độ hiện tại, nhật ký việc đã làm & bước tiếp theo
│   ├── MUC_LUC_BO_CUC_FILE.md          # Mục lục & sơ đồ bố cục file này
│   ├── KE_HOACH_HUAN_LUYEN_FLASH_V4.md # Kế hoạch 5 giai đoạn huấn luyện Flash v4.1 trên VM CPU
│   ├── sync_all.py                     # Script đồng bộ 1 lệnh lên GitHub + Drive 5 TB (tiết kiệm token)
│   └── drive_map.json                  # Sổ ánh xạ Folder/File ID trên Drive để update tại chỗ không cần ls
│
├── 01-ban-giao/                        # Tài liệu bàn giao giữa các phiên (BAN_GIAO_PHIEN_SAU_OCR4*.md)
├── 02-bao-cao/                         # Báo cáo tổng hợp & đánh giá kỹ thuật
├── 03-ma-nguon-ocr3/                   # Mã nguồn ứng dụng / pipeline OCR v3
│
├── 04-du-lieu/                         # Dữ liệu huấn luyện, kiểm thử & nhãn chuẩn
│   ├── am_tiet_vi.txt                  # Danh sách âm tiết tiếng Việt để sinh dữ liệu tổng hợp
│   ├── sampleGroundTruth.ts            # Đáp án chuẩn cho bộ mẫu kiểm thử nhanh
│   ├── samples/                        # Ảnh mẫu benchmark
│   ├── vi-distilled.json               # Dữ liệu chưng cất tiếng Việt
│   ├── pdf-dataset-v4/                 # Metadata dataset 7 PDF
│   ├── toan11-teacher-20pages/         # Kết quả teacher đợt cũ (20 trang)
│   ├── toan11-teacher-p21-70/          # Kết quả teacher đợt cũ (trang 21–70)
│   ├── ocr-teachers-toan11-20/         # Kết quả 4 model đợt cũ (20 trang)
│   └── ocr-teachers-toan11-full/       # ★ BỘ DỮ LIỆU TOÁN 11 MỚI NHẤT (12/2026)
│       ├── gold_standard/              # 133 file đáp án chuẩn Markdown+LaTeX (0532.md–0665.md, trừ 0660)
│       ├── outputs/                    # 4 file JSONL (Paddle 80, Xiaomi 80, LightOn 63, OXR 60)
│       └── audit/                      # 60 file JSON chấm điểm + WAVE1/2/3_REPORT.md + SUMMARY_WAVES_1_3.md
│
├── 05-models/                          # Model ONNX nhẹ hiện có (flash_ocr_int8.onnx, det_v3.onnx, unified_models.json)
│
├── 06-colab-training/                  # Notebook & script huấn luyện + chạy teacher OCR
│   ├── THAM_KHAO_MODEL_VA_DATASET.md   # Tài liệu tham khảo model/dataset
│   ├── train_flash_crnn.ipynb          # Notebook huấn luyện Flash v3 cũ
│   └── ocr_teachers/                   # Script chạy 4 model OCR đã vá lỗi hoàn chỉnh
│       ├── run_lighton.py              # Đã vá prompt rỗng + --reasoning off
│       ├── run_oxr.py                  # Đã vá native OXR document route
│       ├── run_paddle.py / run_xiaomi.py / run_all.py
│       ├── batch_client.py             # Wrapper chạy theo lô + giới hạn thời gian
│       ├── batch_oxr.py                # Wrapper chạy OXR theo lô ổn định
│       ├── compile_report.py           # Script tổng hợp báo cáo audit
│       └── crispembed_oxr_layout.patch # Bản vá C++ cho CrispEmbed/examples/cli/main.cpp
│
├── 07-tham-khao/                       # Mã nguồn tham khảo (handwritten-ocr/nnet: lcnetv3.py, svtrnet.py, export_onnx.py...)
└── 08-unified-model/                   # Cấu hình & manifest cho hệ unified model
```

---

## 2. Bố cục trên Google Drive 5 TB (`antigravity/`)

- **Thư mục gốc:** [`antigravity`](https://drive.google.com/drive/folders/1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ) (ID: `1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ`)

| Thư mục con trên Drive | Folder ID | Nội dung lưu trữ | Dung lượng |
| :--- | :--- | :--- | :--- |
| **`00-quan-ly-du-an/`** | `1TgdfWbF9wsmFnAqRG0gB8WvkKRL2E2cU` | Bản sao đồng bộ của `AGENTS.md` và 4 file quản lý trong `00-quan-ly-du-an/` | < 1 MB |
| **`01-tai-lieu-va-ban-giao/`** | `1FiLQwfPfIl3UBxKT_kjjg1_UcLETnKPu` | `BAN_GIAO_PHIEN_SAU_OCR4_V2.md`, `OCR_KE_HOACH.zip`, `sieu-ocr-v4-session-output.zip`, `sieu-ocr-v3-tron-bo.zip` | ~117 MB |
| **`02-tai-nguyen-huan-luyen/`** | `1xCpmT3pNV_kQ7kgTwSkOnFXWAP9bXseM` | `pdf-dataset-v4-7pdfs.zip`, `toan11_134pages_png.zip`, `v70_colab_train_bundle.zip` (`19IiV3bIfvFssr8gfcZbhZZwwtqqWvvTx`), **`fullpages_v9_batch2_pack.zip`** (`1AEnD3zxhwts5WMW3jINa6iygbc6waPXB`, 1,876 trang đầy đủ duy nhất, 661.7 MB), và 9 file PDF SGK / đề ôn Toán-Lý-Hóa-Anh 11 | ~2.1 GB |
| **`03-flash-models/`** | `1ateuukco0Ehx4h1Pms92H5WQNrNEpCiY` | `flash_crnn.pt`, `flash_ocr_*.onnx`, `flash_v4.{1,2}_{int8,fp32,best}.*`, **`flash_v4.3_int8.onnx` (6.56 MB)**, **`flash_v4.3_fp32.onnx` (17.74 MB)**, **`flash_v4.3_best.pt` (74 MB)** | ~302 MB |
| **`04-binaries-linux-x64/`** | `1B6hkOAYNhraoKulfqq8sREEPUdoMtvj3` | `llama_cpp_bin_linux_x64.tar.gz`, `crispembed_patched_linux_x64.tar.gz` | ~18.3 MB |
| **`05-ocr-teacher-models/`** | `1XTfETVM97HoGjePgoeOm0MUKft9Ddt73` | 4 thư mục model GGUF: `paddleocr-vl-1.8/` (1.73 GB), `xiaomi-ocr-0/` (1.70 GB), `lightonocr-3-4b/` (4.85 GB), `oxr-1.0/` (4.28 GB) | ~12.56 GB |
| **`04-nghien-cuu-khoa-hoc/`** | *(trong `antigravity/`)* | `kho_60_bai_bao_giam_loi_dau_pdf.zip` (trọn bộ 60 file PDF gốc arXiv về giảm lỗi dấu thanh OCR tiếng Việt) | 153.7 MB |
