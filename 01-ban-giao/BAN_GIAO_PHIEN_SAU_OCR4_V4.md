# BÀN GIAO PHIÊN MỚI — SIÊU OCR v4 (CẬP NHẬT 2026-12-24 — V4)

- **Ngày cập nhật:** 2026-12-24
- **GitHub Repo:** `https://github.com/tung116201013/sieu-ocr-v3-tron-bo` (nhánh `main`)
- **Commit trước file này:** `fdb5abd` (`BAN_GIAO_PHIEN_SAU_OCR4_V3.md`)
- **Tài nguyên Google Drive (từ V3):**
  - Thư mục 9 PDF gốc: `1qxGBnrQ-zFwn2kO787oB4CcEw_QCO_R6`
  - Gói 665 trang scan tách từ 7 PDF (`pdf-dataset-v4-7pdfs.zip`, 470 MB): `1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx`
- **Tóm tắt dữ liệu đã có trên GitHub `main`:**
  - SGK Toán 11 (`toan11_tap1_kntt.pdf`): **70 trang đầu** (`04-du-lieu/toan11-teacher-20pages/` + `04-du-lieu/toan11-teacher-p21-70/`), **2.147 dòng ảnh**, **1.606 train** + **176 val**, 8 công thức sửa tay.
  - Script chạy 4 model giáo viên đã lưu sẵn trong repo tại **`06-colab-training/ocr_teachers/`**.

---

## 1. Kết quả cài đặt & đánh giá 4 Model Giáo viên (CPU 4 vCPU, 15 GiB RAM)

| Model | Bản đã chọn | Dung lượng | Peak RAM | Thời gian/trang | CJK lạ | Trạng thái |
|---|---|---|---|---|---|---|
| **`PaddleOCR-VL-1.8`** | `BF16` (`PaddlePaddle/PaddleOCR-VL-1.8-GGUF`) | **1.7 GB** | **2.14 GB** | `78.14s` | `0` | **OK 100%** — tiếng Việt chuẩn dấu nhất (`NGUYỄN ĐỨC TUẦN`) |
| **`Xiaomi-OCR-0`** | `BF16` (`prithivMLmods/Xiaomi-OCR-0-GGUF`) | **1.7 GB** | **2.16 GB** | **`41.93s`** | `0` | **OK 100%** — nhanh nhất, Markdown đẹp (nhưng sai/mất dấu tiếng Việt) |
| **`LightOnOCR-3-4B`** | `Q8_0` + `mmproj-bf16` (`prithivMLmods/LightOnOCR-3-4B-GGUF`) | **4.9 GB** | **5.74 GB** | `124.16s` | `0` | Chạy ổn không lỗi, đã thêm `--reasoning off --reasoning-budget 0` nhưng vẫn `chars=0` (khả năng do chat template GGUF cộng đồng / prompt `"grounding"`; thử `prompt=""` hoặc `llama-mtmd-cli` nếu cần) |
| **`OXR-1.0`** | `f16` + `dfine-layout-f32` (`cstr/OXR-1.0-GGUF`) | **4.3 GB** | *(CLI)* | **`64.35s`** | `0` | **OK 100%** (`mean_conf=0.91`, 617 ký tự; build bằng `--target crispembed-cli` → xuất file `build/crispembed`) |

> **Khuyến nghị tiết kiệm hạn mức:** Ở phiên mới, **chỉ cài `PaddleOCR-VL-1.8` + `Xiaomi-OCR-0`** trước (tổng 3.4 GB, dùng chung `llama.cpp`, không cần test lại). Chỉ cài thêm `LightOnOCR-3-4B` / `OXR-1.0` / `venv_paddle` khi thực sự cần.

---

## 2. Hướng dẫn cài lại TIẾT KIỆM CÔNG & HẠN MỨC NHẤT (Không test thử)

Khi sang máy mới, chỉ cần chạy **1 lệnh gộp** dưới đây (copy các script có sẵn từ repo vào `~/ocr_teachers/` — **KHÔNG cần viết lại code, KHÔNG cần test thử**):

### Bước A — Cài `llama.cpp` + 2 model khuyên dùng (`PaddleOCR-VL-1.8` & `Xiaomi-OCR-0`)
```bash
mkdir -p ~/ocr_teachers/models/paddleocr-vl-1.8 ~/ocr_teachers/models/xiaomi-ocr-0 ~/ocr_teachers/input ~/ocr_teachers/outputs
cp 06-colab-training/ocr_teachers/*.py ~/ocr_teachers/
pip install -q -U huggingface_hub requests pillow

# 1. Build chỉ 2 binary cần thiết của llama.cpp (bỏ qua test/example)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/ocr_teachers/llama.cpp
cmake -S ~/ocr_teachers/llama.cpp -B ~/ocr_teachers/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build ~/ocr_teachers/llama.cpp/build --config Release --target llama-server llama-mtmd-cli -j$(nproc)

# 2. Tải 2 model BF16 nhẹ & ổn nhất (~3.4 GB tổng)
python3 -c "
from huggingface_hub import hf_hub_download
import os
p = os.path.expanduser('~/ocr_teachers/models/paddleocr-vl-1.8')
for f in ['PaddleOCR-VL-1.8-GGUF.gguf', 'PaddleOCR-VL-1.8-GGUF-mmproj.gguf', 'chat_template.jinja']:
    hf_hub_download('PaddlePaddle/PaddleOCR-VL-1.8-GGUF', f, local_dir=p)
x = os.path.expanduser('~/ocr_teachers/models/xiaomi-ocr-0')
for f in ['Xiaomi-OCR-0.BF16.gguf', 'Xiaomi-OCR-0.mmproj-bf16.gguf']:
    hf_hub_download('prithivMLmods/Xiaomi-OCR-0-GGUF', f, local_dir=x)
"
```

### Bước B — (Tùy chọn) Cài thêm `LightOnOCR-3-4B` (Q8_0, ~4.9 GB)
```bash
mkdir -p ~/ocr_teachers/models/lightonocr-3-4b
python3 -c "
from huggingface_hub import hf_hub_download
import os
d = os.path.expanduser('~/ocr_teachers/models/lightonocr-3-4b')
for f in ['LightOnOCR-3-4B.Q8_0.gguf', 'LightOnOCR-3-4B.mmproj-bf16.gguf']:
    hf_hub_download('prithivMLmods/LightOnOCR-3-4B-GGUF', f, local_dir=d)
"
```

### Bước C — (Tùy chọn) Cài thêm `OXR-1.0` (~4.3 GB) + `CrispEmbed`
```bash
mkdir -p ~/ocr_teachers/models/oxr-1.0
git clone --depth 1 https://github.com/CrispStrobe/CrispEmbed.git ~/ocr_teachers/CrispEmbed
git -C ~/ocr_teachers/CrispEmbed submodule update --init --recursive
cmake -S ~/ocr_teachers/CrispEmbed -B ~/ocr_teachers/CrispEmbed/build -DCMAKE_BUILD_TYPE=Release
# Build CHỈ target crispembed-cli (sẽ tạo ra file build/crispembed, bỏ qua hàng chục test)
cmake --build ~/ocr_teachers/CrispEmbed/build --target crispembed-cli -j$(nproc)

python3 -c "
from huggingface_hub import hf_hub_download
import os
d = os.path.expanduser('~/ocr_teachers/models/oxr-1.0')
hf_hub_download('cstr/OXR-1.0-GGUF', 'oxr-1.0-f16.gguf', local_dir=d)
hf_hub_download('cstr/OXR-1.0-DFINE-layout-GGUF', 'oxr-1.0-dfine-layout-f32.gguf', local_dir=d)
"
```

### Bước D — (Tùy chọn) Tạo `venv_paddle` cho `PP-DocLayoutV4`
```bash
python3 -m venv ~/ocr_teachers/venv_paddle
~/ocr_teachers/venv_paddle/bin/pip install -q -U pip "paddlepaddle>=3.0.0" "paddleocr>=3.0.0"
```

---

## 3. Lệnh chạy hàng loạt (hỗ trợ `resume` & `flush=True`)

Thả ảnh cần OCR vào `~/ocr_teachers/input/` rồi chạy:
```bash
# Chạy ngầm cả danh sách model trong run_all.py:
nohup python3 ~/ocr_teachers/run_all.py > ~/ocr_teachers/run.log 2>&1 &

# Hoặc chạy riêng từng model cho nhẹ:
nohup python3 ~/ocr_teachers/run_paddle.py > ~/ocr_teachers/paddle.log 2>&1 &
nohup python3 ~/ocr_teachers/run_xiaomi.py > ~/ocr_teachers/xiaomi.log 2>&1 &
```

---

## 4. Prompt ngắn gọn để dán ở phiên mới (tối ưu hạn mức)

```text
Đọc file 01-ban-giao/BAN_GIAO_PHIEN_SAU_OCR4_V4.md trong repo tung116201013/sieu-ocr-v3-tron-bo (nhánh main).
Làm đúng Bước A (copy script từ 06-colab-training/ocr_teachers/, build llama.cpp chỉ target llama-server & llama-mtmd-cli, tải PaddleOCR-VL-1.8 + Xiaomi-OCR-0 BF16).
KHÔNG cần test thử, KHÔNG cần cài LightOnOCR/OXR/venv_paddle. Báo xong khi hoàn tất.
```

---

## 5. Việc cần làm tiếp ở phiên mới (Ưu tiên)
1. Tải gói 665 trang scan `pdf-dataset-v4-7pdfs.zip` (`1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx`) từ Drive.
2. Xử lý nốt **64 trang cuối SGK Toán 11 (tr. 71–134)** bằng `06-colab-training/teacher_label_toan11.py`.
3. Chạy `run_paddle.py` làm giáo viên chính cho các trang scan tiếng Việt khó/công thức, `run_xiaomi.py` hỗ trợ nhanh cho vùng toán/tiếng Anh.
4. (Nếu cần) Sửa `--reasoning-format none` cho `run_lighton.py` và tên target CLI cho `CrispEmbed`.
